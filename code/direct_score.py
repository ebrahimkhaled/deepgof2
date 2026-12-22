"""direct_score.py -- bootstrap-rank p-values of frozen networks on an evaluation pool. The
networks are built with direct_network.py.

Usage: python direct_score.py --data <GOF_DATA> --part 1 --pool V --out <dir> --arm A0=<model dir> [--arm A1=<dir>:last]
       [--arm ENS=<dir1>+<dir2>+...] [--device cuda] [--rows 400000] [--chunk 1000] [--threads 2] [--low]

An arm is one model folder (its best.pt, or last.pt with ':last') or several joined by '+', whose scores are averaged
(seed ensemble) on the observed data set and on every refit alike. For each data set with refits, T = the arm's score
of the observed data set, T*_b = its score of refit b, and p = (1 + #{T*_b >= T - 1e-12}) / (B_ok + 1), with B_ok the
refits that exist. The quantile residual uses the uniforms (dseed, b), b = 0 for the observed data set.
Files are scored in chunks of --chunk file numbers. Per chunk c the script writes <out>/meta/rows_<c>.csv (meta and
rival p-values of every data set) and per arm <out>/<arm>/rows_<c>.csv (T, B_ok, p_net) and <out>/<arm>/reps_<c>.npy
(scores of the observed set and refits 1..B; NaN for a missing refit), each as .part and then renamed. A rerun scores
only the chunks and arms that are missing.
"""
import argparse, csv, json, os, time
import numpy as np
import torch

from data_files import (JMAX, NSLOT, RIV, binary_flags, feats, list_pool, padded, read_set, set_low_priority, slot_map,
                      uniforms)
from direct_network import build, forward, layout_of

META_COLS = (["file", "dseed", "label", "type", "sub", "s", "n", "K", "p", "car1", "car2", "forced", "nbin", "fit_ok",
              "status", "B", "boot_missing", "boot_redraws", "nclamp", "t_data_fit", "t_boot", "t_rivals"]
             + [f"p_{r}" for r in RIV] + [f"t_{r}" for r in RIV])


def split_spec(s):
    """'dir:last' -> (dir, 'last'); 'dir' -> (dir, 'best'); a drive letter's colon is left alone."""
    head, sep, tail = s.rpartition(":")
    return (head, tail) if sep and tail in ("best", "last") else (s, "best")


def load_model(spec, dev):
    folder, which = split_spec(spec)
    with open(os.path.join(folder, "config.json")) as f:
        cfg = json.load(f)
    m = build(cfg)
    m.load_state_dict(torch.load(os.path.join(folder, which + ".pt"), map_location="cpu"))
    return m.eval().to(dev), cfg


def write_csv(path, rows, cols):
    with open(path + ".part", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=cols); w.writeheader(); w.writerows(rows)
    os.replace(path + ".part", path)


def set_arrays(d, pmax):
    """Fixed-width arrays of one data set and the list of its replicates (b = 0 observed, then the good refits)."""
    K, p = d["K"], d["p"]
    Xp, th0, be0 = padded(d["X"], d["psi"], K, pmax)
    bs = [0] + [b + 1 for b in range(d["B"]) if d["boot_ok"][b]]
    th = np.empty((len(bs), JMAX)); be = np.empty((len(bs), pmax)); y = np.empty((len(bs), d["n"]), np.int8)
    for r, b in enumerate(bs):
        if b == 0:
            th[r], be[r], y[r] = th0, be0, d["y"]
        else:
            _, th[r], be[r] = padded(d["X"], d["boot_psi"][b - 1], K, pmax); y[r] = d["boot_y"][b - 1]
    sl = np.full(pmax, -1)
    if pmax <= NSLOT:
        sl[:p] = slot_map(d["meta"]["dseed"], p)
    bf = np.zeros(pmax, bool); bf[:p] = binary_flags(d["X"])
    return dict(X=Xp, th=th, be=be, y=y, b=np.array(bs), K=K, p=p, slots=sl, binf=bf, dseed=int(d["meta"]["dseed"]))


def score_group(sets, n, models, layouts, dev, rows, kset, with_p):
    """Scores of every replicate of the data sets in `sets` (all with this n): {model key: list of arrays}."""
    items = [(s, r) for s in range(len(sets)) for r in range(len(sets[s]["b"]))]
    out = {k: [np.empty(len(st["b"])) for st in sets] for k in models}
    bs = max(1, rows // n)
    tf = tm = 0.0
    for k0 in range(0, len(items), bs):
        it = items[k0:k0 + bs]
        t0 = time.time()
        g = lambda f: np.stack([f(sets[s], r) for s, r in it])
        P = max(sets[s]["p"] for s, _ in it)                       # padding trimmed to the largest p of the slice
        X = torch.from_numpy(g(lambda st, r: st["X"][:, :P])).to(dev)
        y = torch.from_numpy(g(lambda st, r: st["y"][r]).astype(np.int64)).to(dev)
        th = torch.from_numpy(g(lambda st, r: st["th"][r])).to(dev)
        be = torch.from_numpy(g(lambda st, r: st["be"][r][:P])).to(dev)
        u = torch.from_numpy(g(lambda st, r: uniforms(st["dseed"], st["b"][r], n))).to(dev)
        K = torch.tensor([sets[s]["K"] for s, _ in it], device=dev)
        p = torch.tensor([sets[s]["p"] for s, _ in it], device=dev)
        sl = torch.from_numpy(g(lambda st, r: st["slots"][:P])).to(dev)
        bf = torch.from_numpy(g(lambda st, r: st["binf"][:P])).to(dev)
        inp = {lay: feats(X, y, th, be, K, p, u, lay, slots=sl, binf=bf, kset=kset, with_p=with_p) for lay in layouts}
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time(); tf += t1 - t0
        with torch.no_grad():
            for key, (m, cfg) in models.items():
                sc = forward(m, cfg, inp[layout_of(cfg)]).double().cpu().numpy()
                for j, (s, r) in enumerate(it):
                    out[key][s][r] = sc[j]
        tm += time.time() - t1
    return out, tf, tm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("GOF_DATA")); ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--pool", default="V"); ap.add_argument("--out", required=True)
    ap.add_argument("--arm", action="append", required=True, help="NAME=dir[:best|:last][+dir2...]")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--rows", type=int, default=400000)
    ap.add_argument("--chunk", type=int, default=1000); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--low", action="store_true")
    a = ap.parse_args()
    if a.low:
        set_low_priority(a.threads)
    else:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu")
    arms = {}
    for s in a.arm:
        name, _, rest = s.partition("=")
        arms[name] = [":".join(split_spec(x)) for x in rest.split("+")]
    files = list_pool(os.path.join(a.data, f"p{a.part}", a.pool))
    if not files:
        raise SystemExit("no files in the pool")
    chunks = {}
    for f in files:
        chunks.setdefault((int(os.path.basename(f)[1:9]) - 1) // a.chunk, []).append(f)
    os.makedirs(os.path.join(a.out, "meta"), exist_ok=True)
    for name in arms:
        os.makedirs(os.path.join(a.out, name), exist_ok=True)
    with open(os.path.join(a.out, "arms.json"), "w") as f:
        json.dump(arms, f, indent=1)
    pmax = 6 if a.part == 1 else 15
    kset = [3, 4, 5] if a.part == 1 else [2, 3, 4, 5]
    loaded = {}
    tot = dict(sets=0, reps=0, t_read=0.0, t_feat=0.0, t_model=0.0)
    for c in sorted(chunks):
        todo = [nm for nm in arms if not os.path.exists(os.path.join(a.out, nm, f"rows_{c}.csv"))]
        need_meta = not os.path.exists(os.path.join(a.out, "meta", f"rows_{c}.csv"))
        if not todo and not need_meta:
            continue
        keys = sorted({k for nm in todo for k in arms[nm]})
        for k in keys:
            if k not in loaded:
                loaded[k] = load_model(k, dev)
        models = {k: loaded[k] for k in keys}
        with_p = any(cfg.get("with_p") for _, cfg in models.values())
        layouts = sorted({layout_of(cfg) for _, cfg in models.values()})
        t0 = time.time()
        meta_rows, data = [], []
        for f in chunks[c]:
            d = read_set(f, boot=True); m = d["meta"]
            row = {k: m.get(k, "") for k in META_COLS if k in m}
            row.update(file=d["file"], n=int(m["n"]) if m["n"] == m["n"] else "", K=d["K"], status=d["status"], B=d["B"])
            meta_rows.append(row)
            if d["status"] == 0 and d["B"] > 0:
                data.append((d["file"], d["n"], set_arrays(d, pmax), d["B"]))
        t_read = time.time() - t0
        if need_meta:
            write_csv(os.path.join(a.out, "meta", f"rows_{c}.csv"), meta_rows, META_COLS)
        if not todo:
            continue
        reps = {k: {} for k in keys}
        tf = tm = 0.0
        for n in sorted({x[1] for x in data}):
            grp = sorted([x for x in data if x[1] == n], key=lambda x: x[2]["p"])
            sc, f1, m1 = score_group([x[2] for x in grp], n, models, layouts, dev, a.rows, kset, with_p)
            tf += f1; tm += m1
            for k in keys:
                for (fn, _, st, B), v in zip(grp, sc[k]):
                    full = np.full(B + 1, np.nan); full[st["b"]] = v; reps[k][fn] = full
        names = [x[0] for x in data]
        Bmax = max([x[3] for x in data], default=0)
        for nm in todo:
            R = np.full((len(names), Bmax + 1), np.nan)
            rows = []
            for i, fn in enumerate(names):
                v = np.mean([reps[k][fn] for k in arms[nm]], axis=0)
                R[i, :len(v)] = v
                T, Tb = v[0], v[1:][~np.isnan(v[1:])]
                rows.append(dict(file=fn, T=T, B_ok=len(Tb), p_net=(1 + int(np.sum(Tb >= T - 1e-12))) / (len(Tb) + 1)))
            np.save(os.path.join(a.out, nm, f"reps_{c}.part.npy"), R.astype(np.float32))
            os.replace(os.path.join(a.out, nm, f"reps_{c}.part.npy"), os.path.join(a.out, nm, f"reps_{c}.npy"))
            write_csv(os.path.join(a.out, nm, f"rows_{c}.csv"), rows, ["file", "T", "B_ok", "p_net"])
        nrep = sum(len(x[2]["b"]) for x in data)
        tot["sets"] += len(data); tot["reps"] += nrep; tot["t_read"] += t_read; tot["t_feat"] += tf; tot["t_model"] += tm
        print(f"chunk {c}: {len(data)} sets, {nrep} replicates, arms {todo}; read {t_read:.1f} s, features {tf:.1f} s, "
              f"models {tm:.1f} s", flush=True)
    tot["device"] = str(dev); tot["models"] = len(loaded); tot["rows"] = a.rows
    with open(os.path.join(a.out, f"timing_{int(time.time())}.json"), "w") as f:
        json.dump(tot, f, indent=1)
    print("done", tot, flush=True)


if __name__ == "__main__":
    main()
