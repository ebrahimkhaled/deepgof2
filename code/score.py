"""score.py -- bootstrap-rank p-values of the networks (network.py) on an evaluation pool.

Usage: python score.py --pool-dir <folder of .bin files> --out <dir> --arm NAME=<dir1>[+<dir2>+...] [--arm ...]
         [--rows 200000] [--chunk 1000] [--every 1] [--readers 4] [--threads 2] [--low] [--draws 0] [--steps 0] [--flip no|y|all]

An arm is one model folder (last.pt) or several joined by '+', whose scores are averaged on the observed data set and on
every refit alike; with lme:<dir1>+<dir2>+... the log of the mean of their exponentials is taken instead, which is again a
log Bayes factor when the networks are (pure = 1). T = score of the observed data set, T*_b = score of refit b, p = (1 + #{T*_b >= T - 1e-12}) / (B_ok + 1).
Networks with cfg["randres"] (the randomised residual of the direct network) use the uniforms (dseed, b) as direct_score.py does.
--every k scores only the files whose number is 1 modulo k (a quick look).
--draws R (networks of kind bfnet without eq): the stored refits are not used; the null scores are those of R outcome
vectors drawn from the fitted model and scored at the same fit (network.py), the same draws for every arm. With
--steps k each draw first takes k steps of Fisher scoring towards its own fit.
--flip y reads the categories of every data set in the reverse order, which turns the sign of a misfit round; --flip all
reverses them in half of the data sets and gives every covariate a random sign (seed: that of the data set). The observed
outcome and its refits are changed alike, and a refit of the changed data is the changed refit, so nothing is fitted again.
Output as direct_score.py: <out>/meta/rows_<c>.csv, <out>/<arm>/rows_<c>.csv (T, B_ok, p_net) and <out>/<arm>/reps_<c>.npy, per
chunk c of --chunk file numbers, written as .part and renamed. A rerun scores only what is missing.
"""
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

from data_files import list_pool, read_set, set_low_priority, uniforms
from direct_score import META_COLS, set_arrays, write_csv
from network import build_m, feats_m, forward_m, needs_eq


def load_m(folder, dev):
    with open(os.path.join(folder, "config.json")) as f:
        cfg = json.load(f)
    if cfg.get("study") != "averaged":                        # a direct network: the randomised quantile residual
        cfg["randres"] = 1
    m = build_m(cfg)
    m.load_state_dict(torch.load(os.path.join(folder, "last.pt"), map_location="cpu"))
    return m.eval().to(dev), cfg


def flip(st, how):
    """The same data sets with the categories in reverse order (how = y), or that for half of them and random signs of the
    covariates (how = all): the model and the kinds of misfit stay, the sign of a misfit changes."""
    K = int(st["K"]); st = dict(st); rng = np.random.default_rng([int(st["dseed"]), 1000007])
    back, sg = rng.random() < 0.5 or how == "y", np.where(rng.random(st["X"].shape[1]) < 0.5, -1.0, 1.0)
    if how == "all":
        st["X"], st["be"] = (st["X"] * sg).astype(st["X"].dtype), st["be"] * sg
    if back:
        th = st["th"].copy(); th[:, :K - 1] = -th[:, :K - 1][:, ::-1]
        st["th"], st["be"], st["y"] = th, -st["be"], K + 1 - st["y"]
    return st


def read_one(job):
    """Meta row and replicate arrays of one file (worker process); the uniforms only when a network needs them."""
    path, need_u, draws, how = job
    d = read_set(path, boot=not draws); m = d["meta"]
    row = {k: m.get(k, "") for k in META_COLS if k in m}
    row.update(file=d["file"], n=int(m["n"]) if m["n"] == m["n"] else "", K=d["K"], status=d["status"], B=d["B"])
    if d["status"] != 0 or (d["B"] == 0 and not draws):
        return row, None
    if draws:
        d["B"] = 0
    st = set_arrays(d, 15); p = st["p"]
    if how != "no":
        st = flip(st, how)
    out = dict(file=d["file"], n=d["n"], K=st["K"], p=p, B=d["B"], X=st["X"][:, :p], y=st["y"], th=st["th"], be=st["be"][:, :p],
               binf=st["binf"][:p], b=st["b"])
    if draws:
        out["B"] = draws; out["ud"] = np.random.default_rng([int(st["dseed"]), 1000003]).random((d["n"], draws))
    if need_u:
        out["u"] = np.stack([uniforms(st["dseed"], int(b), d["n"]) for b in st["b"]])
    return row, out


@torch.no_grad()
def score_draws(sets, models, dev, rows, amp, steps=0):
    """As score_chunk, with the outcomes drawn at the observed fit in place of the refits: one pass per data set."""
    res = {k: {} for k in models}
    lev = {c.get("lev", 0) for _, c in models.values()}; assert len(lev) == 1, "networks with and without lev: score them apart"
    lev = lev.pop()
    for n in sorted({st["n"] for st in sets}):
        grp = sorted([st for st in sets if st["n"] == n], key=lambda s: s["p"]); bs = max(1, rows // n)
        for k0 in range(0, len(grp), bs):
            part = grp[k0:k0 + bs]; P = max(s["p"] for s in part)
            f = lambda a: torch.from_numpy(np.ascontiguousarray(np.stack(a))).to(dev)
            pad = lambda a: np.concatenate([a, np.zeros(a.shape[:-1] + (P - a.shape[-1],), a.dtype)], -1) if a.shape[-1] < P else a
            x = feats_m(X=f([pad(s["X"]) for s in part]), y=f([s["y"][0] for s in part]).long(), theta=f([s["th"][0] for s in part]),
                        beta=f([pad(s["be"][0]) for s in part]), K=torch.tensor([s["K"] for s in part], device=dev),
                        p=torch.tensor([s["p"] for s in part], device=dev), binf=f([pad(s["binf"]) for s in part]),
                        draws=f([s["ud"] for s in part]), steps=steps, lev=lev)
            for key, (m, cfg) in models.items():
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    v = forward_m(m, cfg, x).double().cpu().numpy()
                for s, r in zip(part, v):
                    res[key][s["file"]] = r
    return res


@torch.no_grad()
def score_chunk(sets, models, dev, rows, amp):
    """{model key: {file: scores of the observed set and refits 1..B, NaN for a missing refit}}"""
    res = {k: {st["file"]: np.full(st["B"] + 1, np.nan) for st in sets} for k in models}
    kind = lambda c: (needs_eq(c), bool(c.get("randres")), c.get("lev", 0))
    kinds = {kind(c) for _, c in models.values()}
    for n in sorted({st["n"] for st in sets}):
        grp = sorted([st for st in sets if st["n"] == n], key=lambda s: s["p"])
        items = [(i, r) for i, st in enumerate(grp) for r in range(len(st["b"]))]
        bs = max(1, rows // n)
        for k0 in range(0, len(items), bs):
            it = items[k0:k0 + bs]
            P = max(grp[i]["p"] for i, _ in it)
            lo, hi = it[0][0], it[-1][0]
            cnt = [sum(1 for i, _ in it if i == s) for s in range(lo, hi + 1)]
            pad = lambda a: np.concatenate([a, np.zeros(a.shape[:-1] + (P - a.shape[-1],), a.dtype)], -1) if a.shape[-1] < P else a
            f = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
            rep = torch.repeat_interleave(torch.arange(hi - lo + 1, device=dev), torch.tensor(cnt, device=dev))
            X = f(np.stack([pad(grp[s]["X"]) for s in range(lo, hi + 1)]))[rep]
            bf = f(np.stack([pad(grp[s]["binf"]) for s in range(lo, hi + 1)]))[rep]
            K = torch.tensor([grp[s]["K"] for s in range(lo, hi + 1)], device=dev)[rep]
            p = torch.tensor([grp[s]["p"] for s in range(lo, hi + 1)], device=dev)[rep]
            g = lambda key, pd: f(np.stack([pad(grp[i][key][r]) if pd else grp[i][key][r] for i, r in it]))
            d = dict(X=X, y=g("y", False).long(), theta=g("th", False), beta=g("be", True), K=K, p=p, binf=bf)
            inp = {}
            for eq, rr, lv in kinds:
                inp[(eq, rr, lv)] = feats_m(**d, eq=eq, u=g("u", False) if rr else None, v3=rr, lev=lv)
            for key, (m, cfg) in models.items():
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    s = forward_m(m, cfg, inp[kind(cfg)]).double().cpu().numpy()
                for j, (i, r) in enumerate(it):
                    res[key][grp[i]["file"]][grp[i]["b"][r]] = s[j]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--arm", action="append", required=True); ap.add_argument("--rows", type=int, default=200000)
    ap.add_argument("--chunk", type=int, default=1000); ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--readers", type=int, default=4); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--amp", action="store_true"); ap.add_argument("--low", action="store_true")
    ap.add_argument("--draws", type=int, default=0); ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--flip", choices=["no", "y", "all"], default="no")
    a = ap.parse_args()
    if a.low:
        set_low_priority(a.threads)
    else:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu")
    arms = {s.partition("=")[0]: s.partition("=")[2].removeprefix("lme:").split("+") for s in a.arm}
    soft = {s.partition("=")[0] for s in a.arm if s.partition("=")[2].startswith("lme:")}
    files = [f for f in list_pool(a.pool_dir) if (int(os.path.basename(f)[1:9]) - 1) % a.every == 0]
    if not files:
        raise SystemExit("no files in the pool")
    chunks = {}
    for f in files:
        chunks.setdefault((int(os.path.basename(f)[1:9]) - 1) // (a.chunk * a.every), []).append(f)
    os.makedirs(os.path.join(a.out, "meta"), exist_ok=True)
    for nm in arms:
        os.makedirs(os.path.join(a.out, nm), exist_ok=True)
    with open(os.path.join(a.out, "arms.json"), "w") as f:
        json.dump({k: ("lme:" if k in soft else "") + "+".join(v) for k, v in arms.items()}, f, indent=1)
    loaded = {}; t0 = time.time(); done = 0
    with ProcessPoolExecutor(a.readers) as ex:
        for c in sorted(chunks):
            todo = [nm for nm in arms if not os.path.exists(os.path.join(a.out, nm, f"rows_{c}.csv"))]
            if not todo and os.path.exists(os.path.join(a.out, "meta", f"rows_{c}.csv")):
                continue
            keys = sorted({k for nm in todo for k in arms[nm]})
            for k in keys:
                if k not in loaded:
                    loaded[k] = load_m(k, dev)
            need_u = any(cfg.get("randres") for _, cfg in (loaded[k] for k in keys))
            got = list(ex.map(read_one, [(f, need_u, a.draws, a.flip) for f in chunks[c]], chunksize=20))
            write_csv(os.path.join(a.out, "meta", f"rows_{c}.csv"), [r for r, _ in got], META_COLS)
            sets = [s for _, s in got if s is not None]
            nets = {k: loaded[k] for k in keys}
            res = score_draws(sets, nets, dev, a.rows, a.amp, a.steps) if a.draws else score_chunk(sets, nets, dev, a.rows, a.amp)
            Bmax = max([s["B"] for s in sets], default=0)
            for nm in todo:
                R = np.full((len(sets), Bmax + 1), np.nan); rows = []
                for i, s in enumerate(sets):
                    v = np.stack([res[k][s["file"]] for k in arms[nm]])
                    v = np.logaddexp.reduce(v, axis=0) - np.log(len(v)) if nm in soft else v.mean(0)
                    R[i, :len(v)] = v
                    T, Tb = v[0], v[1:][~np.isnan(v[1:])]
                    rows.append(dict(file=s["file"], T=T, B_ok=len(Tb), p_net=(1 + int(np.sum(Tb >= T - 1e-12))) / (len(Tb) + 1)))
                np.save(os.path.join(a.out, nm, f"reps_{c}.part.npy"), R.astype(np.float32))
                os.replace(os.path.join(a.out, nm, f"reps_{c}.part.npy"), os.path.join(a.out, nm, f"reps_{c}.npy"))
                write_csv(os.path.join(a.out, nm, f"rows_{c}.csv"), rows, ["file", "T", "B_ok", "p_net"])
            done += len(sets)
            print(f"chunk {c}: {len(sets)} sets, arms {todo}; {done / (time.time() - t0):.1f} sets/s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
