"""fixed_places_kernels.py -- the frozen networks and a general part without training, with Gaussian kernels, on the same drawn outcomes.
This is the first program of the fixed places; the forms of Section S4 were compared with it. The test itself uses fixed_places.py.

Usage: python fixed_places_kernels.py --pool FOLDER --out DIR --name NAME [--from 1 --to 9720 --every 1] [--block 400] [--rows 6000] [--time 0]
FOLDER holds .bin files (simulate_basic.R) or sets_<k>.pkl (simulate_new_kinds.py). For every block of files one <out>/<name>_<block>.npz with
  meta    one row per data set (file, n, K, p, label, type, sub, more)
  T0      (sets, 200) score of the five networks: log of the mean over the networks of their weighted sum of factors
  W       (sets,) log of the mean over the networks of the sum of their weights, so T0 - W is the log of an average
  G       (sets, families, sizes, 200) float32, log of the average Bayes factor of a family of places; NaN = no such place
The first of the 200 columns is the observed outcome, the others are the 199 draws of score.py (same random numbers).
"""
import argparse, glob, math, os, pickle, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, HERE)
from network import common_parts, feats_m
from score import flip, load_m, read_one

SIZES = (10.0, 20.0, 40.0, 80.0, 160.0)
MODELS, HAND = os.environ.get("GOF_NETWORKS", os.path.join(HERE, "..", "networks", "")), os.environ.get("GOF_HAND", os.path.join(HERE, "..", "networks", "nothing_learned"))
# family: (columns, kernel, length, version); version c = common shift, s = one component for every category
FAM = [("single", "g", l, v) for v in "cs" for l in (.1, .2, .4)] + [("single", "l", .5, "c"), ("single12", "g", .1, "c"), ("single12", "g", .2, "c"), ("single12", "g", .4, "c"),
       ("single12", "g", .1, "s"), ("single12", "g", .2, "s"), ("single12", "g", .4, "s"), ("cos", "", 0, "c")] \
    + [("pair", "g", l, "c") for l in (.25, .5, 1.0)] + [("pair", "g", .5, "s")] + [("joint", "g", l, v) for v in "cs" for l in (.25, .5, 1.0, 2.0)]
NAMES = [f"{a}{'_' + b if b else ''}{l if l else ''}_{v}" for a, b, l, v in FAM]
AT = {k: i for i, k in enumerate(NAMES)}


def pivoted(u, m, kind="g", tol=1e-3):
    """Pivoted Cholesky factor of the kernels of the point sets u (I, n, d), scaled coordinates: L (I, n, m), zeros behind the rank."""
    I, n, _ = u.shape; ar = torch.arange(I, device=u.device)
    L = torch.zeros(I, n, m, dtype=u.dtype, device=u.device); d = torch.ones(I, n, dtype=u.dtype, device=u.device)
    for j in range(m):
        top, i = d.max(1); ok = top > tol
        if not bool(ok.any()):
            return L[:, :, :max(j, 1)]
        e = u - u[ar, i][:, None]
        c = torch.exp(-0.5 * e.square().sum(-1)) if kind == "g" else torch.exp(-e.abs().sum(-1))
        if j:
            c = c - torch.bmm(L[:, :, :j], L[ar, i, :j][..., None])[..., 0]
        c = c / top.clamp(min=tol).sqrt()[:, None] * ok[:, None]
        L[:, :, j] = c; d = (d - c.square()).clamp(min=0.0); d[ar, i] = 0.0
    return L


def factors(U, V, raw):
    """U (B, T, M, R), V (B, T, M, M), raw (B, T) the trace before the projection: (B, T, sizes, R) and whether the place is real."""
    M = V.shape[-1]; t = torch.diagonal(V, dim1=-2, dim2=-1).sum(-1); real = (t > 1e-3 * raw) & (t > 1e-6)
    V = V / t.clamp(min=1e-6)[..., None, None]; U = U / t.clamp(min=1e-6).sqrt()[..., None, None]; I = torch.eye(M, dtype=V.dtype, device=V.device); out = []
    for S in SIZES:
        L = torch.linalg.cholesky_ex(I + S * V)[0]; v = torch.linalg.solve_triangular(L, U, upper=False)
        out.append(0.5 * S * v.square().sum(-2) - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)[..., None])
    return torch.stack(out, 2), real


def common(L, x):
    """Factors of places whose functions L (B, T, n, M) are added to the latent predictor."""
    B, T, n, M = L.shape; a0 = L.permute(0, 2, 1, 3).reshape(B, n, T * M); w = x["w"][..., None]
    raw = (a0.square() * w).sum(1).reshape(B, T, M).sum(-1); a, U, E = common_parts(a0, x)
    per = lambda t: t.reshape(B, -1, T, M).transpose(1, 2).reshape(B * T, -1, M)
    a, E = per(a), per(E); ww = w[:, None].expand(-1, T, -1, -1).reshape(B * T, n, 1)
    V = torch.baddbmm(torch.bmm((a * ww).transpose(1, 2), a), E.transpose(1, 2), E, alpha=-1)
    return factors(U.reshape(B, T, M, -1), V.reshape(B, T, M, M), raw)


def separate(L, x):
    """The same with a component of its own for every category: the function is added to its log probability."""
    B, T, n, M = L.shape; rk = x["rk"]; J, K = rk.shape[1], rk.shape[3]; P = torch.exp(x["lP"].clamp(min=-60.0)); P = torch.where(x["lP"] < -1e20, torch.zeros_like(P), P)
    q = rk * P[:, None]                                                                       # (B, J, n, K): the direction of category l
    Q = torch.einsum("bjnk,btnm->bjntmk", q, L).reshape(B, J * n, T * M * K); raw = Q.square().sum(1).reshape(B, T, M * K).sum(-1)
    D = x["left"].flatten(1, 2)[..., 1:]
    R = torch.baddbmm(Q, D, torch.bmm(x["Li"].transpose(1, 2), torch.bmm(x["Li"], torch.bmm(D.transpose(1, 2), Q))), alpha=-1)
    U = torch.bmm(R.transpose(1, 2), x["rs"]).reshape(B, T, M * K, -1); R = R.reshape(B, J * n, T, M * K).transpose(1, 2).reshape(B * T, J * n, M * K)
    return factors(U, torch.bmm(R.transpose(1, 2), R).reshape(B, T, M * K, M * K), raw)


def pool_mean(f, real, dim=1):
    """log of the mean of exp(f) over the real places of dimension 1; NaN when there is none."""
    f = f.masked_fill(~real[..., None, None], -1e4); c = real.sum(1)
    out = torch.logsumexp(f, 1) - torch.log(c.clamp(min=1).to(f.dtype))[:, None, None]
    return torch.where((c > 0)[:, None, None], out, torch.full_like(out, float("nan")))


def general(X, x, K, p, want=None):
    """All families for a batch of data sets with the same n: (B, families, sizes, R). want: only these families, NaN elsewhere."""
    B, n, P = X.shape; dev = X.device; R = x["rs"].shape[-1]; Xt = X.transpose(1, 2).contiguous(); S = torch.sort(Xt, -1).values
    q = (((torch.searchsorted(S, Xt) + torch.searchsorted(S, Xt, right=True)).double() / n - 1.0) * math.sqrt(3.0)).float().transpose(1, 2)      # (B, n, P)
    distinct = 1 + (S[..., 1:] > S[..., :-1]).sum(-1); cm = x["cmask"] > 0; some = cm & (distinct >= 3); rich = cm & (distinct >= 12)
    out = torch.full((B, len(FAM), len(SIZES), R), float("nan"), device=dev)
    more = bool((K > 2).any()); ks = (K > 2); need = lambda *names: want is None or any(k in want for k in names)

    def put(name, f, real):
        if need(name):
            out[:, AT[name]] = pool_mean(f, real)
    m1 = min(40, n // 3)
    cols = q.transpose(1, 2).reshape(B * P, n, 1)
    for kind, l in (("g", .1), ("g", .2), ("g", .4), ("l", .5)):
        nc, ns = [f"{a}_{kind}{l}_c" for a in ("single", "single12")], [f"{a}_{kind}{l}_s" for a in ("single", "single12")]
        if not need(*nc, *ns):
            continue
        L = pivoted(cols / l, m1, kind); L = L.reshape(B, P, n, -1)
        f, real = common(L, x); put(nc[0], f, real & some); put(nc[1], f, real & rich)
        if kind == "g" and need(*ns):
            if more:
                Ls = L[..., :min(24, L.shape[-1])]; step = 5; fs, rs = [], []
                for a in range(0, P, step):
                    u, v = separate(Ls[:, a:a + step], x); fs.append(u); rs.append(v)
                fs, rs = torch.cat(fs, 1), torch.cat(rs, 1); fs = torch.where(ks[:, None, None, None], fs, f); rs = torch.where(ks[:, None], rs, real)
            else:
                fs, rs = f, real
            put(ns[0], fs, rs & some); put(ns[1], fs, rs & rich)
    if need("cos_c"):                                                          # cosines of the ranks, one direction for each place
        h = 0.5 * math.pi * (q / math.sqrt(3.0) + 1.0); a0 = torch.stack([torch.cos(k * h) for k in range(5, 21)], -1).reshape(B, n, -1); a, U, E = common_parts(a0, x)
        v = (a.square() * x["w"][..., None]).sum(1) - E.square().sum(1); raw = (a0.square() * x["w"][..., None]).sum(1); real = (v > 1e-3 * raw) & rich[:, :, None].expand(-1, -1, 16).reshape(B, -1)
        z = U.square() / v.clamp(min=1e-6)[..., None]; put("cos_c", torch.stack([0.5 * S / (1 + S) * z - 0.5 * math.log1p(S) for S in SIZES], 2), real)
    if P > 1:                                                                  # pairs
        i, j = torch.triu_indices(P, P, 1, device=dev); ok = cm[:, i] & cm[:, j] & ((distinct[:, i] >= 3) | (distinct[:, j] >= 3)); m2 = min(30, n // 3)
        for l in (.25, .5, 1.0):
            if not need(f"pair_g{l}_c", f"pair_g{l}_s"):
                continue
            f, r, fs, rs = [], [], [], []
            for a in range(0, len(i), 15):
                u = torch.stack([q[:, :, i[a:a + 15]], q[:, :, j[a:a + 15]]], -1).transpose(1, 2); T = u.shape[1]
                L = pivoted(u.reshape(B * T, n, 2) / l, m2).reshape(B, T, n, -1); y = common(L, x); f.append(y[0]); r.append(y[1])
                if l == .5 and need("pair_g0.5_s"):
                    if more:
                        for b in range(0, T, 5):
                            y2 = separate(L[:, b:b + 5, :, :20], x); fs.append(torch.where(ks[:, None, None, None], y2[0], y[0][:, b:b + 5])); rs.append(torch.where(ks[:, None], y2[1], y[1][:, b:b + 5]))
                    else:
                        fs.append(y[0]); rs.append(y[1])
            put(f"pair_g{l}_c", torch.cat(f, 1), torch.cat(r, 1) & ok)
            if fs:
                put("pair_g0.5_s", torch.cat(fs, 1), torch.cat(rs, 1) & ok)
    m3 = min(60, n // 3); d = p.float().sqrt()[:, None, None]                  # all columns together
    for l in (.25, .5, 1.0, 2.0):
        if not need(f"joint_g{l}_c", f"joint_g{l}_s"):
            continue
        L = pivoted(q * cm[:, None].float() / (l * d), m3)[:, None]; f, real = common(L, x) if (need(f"joint_g{l}_c") or not bool(ks.all())) else (None, None)
        if f is not None:
            put(f"joint_g{l}_c", f, real)
        if need(f"joint_g{l}_s"):
            if more:
                y = separate(L, x); f, real = (y[0], y[1]) if f is None else (torch.where(ks[:, None, None, None], y[0], f), torch.where(ks[:, None], y[1], real))
            put(f"joint_g{l}_s", f, real)
    return out


def read_pack(path, how="no"):
    """(meta, sets) of a file of compact_files.R: records of layout version 2 without refits, each behind the number of the set. how = y: categories in reverse order (score.flip)."""
    from data_files import HDR, MAGIC, META, VERSION
    from direct_score import set_arrays
    buf = open(path, "rb").read(); off = 0; meta, sets = [], []
    while off < len(buf):
        i = int(np.frombuffer(buf, "<i4", 1, off)[0]); off += 4; h = np.frombuffer(buf, "<i4", HDR, off); off += 4 * HDR; assert h[0] == MAGIC and h[1] == VERSION and h[8] == len(META), "bad record"
        n, K, p, q, _, status, nm, _ = (int(v) for v in h[2:10]); m = dict(zip(META, np.frombuffer(buf, "<f8", nm, off).tolist())); off += 8 * nm; f = f"d{i:08d}.bin"
        if status:
            continue
        d = dict(meta=m, n=n, K=K, p=p, B=0); d["X"] = np.frombuffer(buf, "<f8", n * p, off).reshape(p, n).T.copy(); off += 8 * n * p; d["y"] = np.frombuffer(buf, "i1", n, off).astype(np.int64); off += n; d["psi"] = np.frombuffer(buf, "<f8", q, off).copy(); off += 8 * q
        st = set_arrays(d, 15); st = st if how == "no" else flip(st, how); meta.append(dict(file=f, n=n, K=K, p=p, label=int(m["label"]), type=int(m["type"]), sub=int(m["sub"]), s=float(m["s"]), fp_y=m["fp_y"], fp_x=m["fp_x"]))
        sets.append(dict(file=f, n=n, K=K, p=p, B=199, X=st["X"][:, :p], y=st["y"], th=st["th"], be=st["be"][:, :p], binf=st["binf"][:p], b=st["b"], dseed=int(st["dseed"])))
    return meta, sets


def frozen(nets, x):
    """T0 (B, R) and W (B,) of the five networks."""
    t, w = [], []
    for net, _ in nets:
        st = net.stats(x); z = net.places(st, x); a = net.prior(x["sets"]).float() + (st["wg"] if net.pw else 0.0)
        t.append(torch.logsumexp(z + a[..., None], 1)); w.append(torch.logsumexp(a, 1))
    c = math.log(len(nets)); return torch.logsumexp(torch.stack(t), 0) - c, torch.logsumexp(torch.stack(w), 0) - c


@torch.no_grad()
def run(sets, nets, dev, rows, want=None, hand=None):
    res = [None] * len(sets); tn = tg = 0.0
    for n in sorted({s["n"] for s in sets}):
        grp = sorted([i for i, s in enumerate(sets) if s["n"] == n], key=lambda i: (sets[i]["K"] > 2, sets[i]["p"], sets[i]["K"])); k0 = 0
        while k0 < len(grp):
            p0 = sets[grp[min(k0 + 7, len(grp) - 1)]]["p"]; bs = max(1, int(rows / n / (1 + p0 / 5))); part = [sets[i] for i in grp[k0:k0 + bs]]; P = max(s["p"] for s in part)
            f = lambda a: torch.from_numpy(np.ascontiguousarray(np.stack(a))).to(dev)
            pad = lambda a: np.concatenate([a, np.zeros(a.shape[:-1] + (P - a.shape[-1],), a.dtype)], -1) if a.shape[-1] < P else a
            K = torch.tensor([s["K"] for s in part], device=dev); p = torch.tensor([s["p"] for s in part], device=dev); X = f([pad(s["X"]) for s in part])
            x = feats_m(X=X, y=f([s["y"][0] for s in part]).long(), theta=f([s["th"][0] for s in part]), beta=f([pad(s["be"][0]) for s in part]), K=K, p=p,
                        binf=f([pad(s["binf"]) for s in part]), draws=f([s["ud"] for s in part]))
            t0 = time.time(); T, W = frozen(nets, x); T, W = T.cpu().numpy(), W.cpu().numpy(); H = [v.cpu().numpy() for v in frozen(hand, x)] if hand else None; t1 = time.time(); G = general(X, x, K, p, want).cpu().numpy(); t2 = time.time(); tn += t1 - t0; tg += t2 - t1
            for j, i in enumerate(grp[k0:k0 + bs]):
                res[i] = (T[j], W[j], G[j]) + ((H[0][j], H[1][j]) if hand else ())
            k0 += bs
    return res, tn, tg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pool", required=True); ap.add_argument("--out", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--from", dest="lo", type=int, default=1); ap.add_argument("--to", dest="hi", type=int, default=10 ** 9); ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--block", type=int, default=400); ap.add_argument("--rows", type=int, default=6000); ap.add_argument("--stop", type=int, default=0)
    ap.add_argument("--want", default="", help="only these families, separated by commas")
    ap.add_argument("--hand", action="store_true", help="also the version in which nothing is learned (handmade_network.py, size 3): H0 and HW"); a = ap.parse_args(); want = a.want.split(",") if a.want else None
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(2); os.makedirs(a.out, exist_ok=True)
    nets = [load_m(MODELS + f"s{k}", dev) for k in range(1, 6)]; hand = [load_m(HAND, dev)] if a.hand else None; files = sorted(glob.glob(a.pool + "/*.bin")); made = sorted(glob.glob(a.pool + "/sets_*.pkl")) + sorted(glob.glob(a.pool + "/b*.pack"))
    if files:
        num = lambda f: int(os.path.basename(f)[1:9]); files = [f for f in files if a.lo <= num(f) <= a.hi and (num(f) - a.lo) % a.every == 0]
        blocks = [files[k:k + a.block] for k in range(0, len(files), a.block)]
    else:
        blocks = [[f] for f in made]
    t0 = time.time(); done = 0
    for b, fs in enumerate(blocks):
        o = f"{a.out}/{a.name}_{b:03d}.npz"
        if os.path.exists(o):
            continue
        if files:
            got = [read_one((f, False, 199, "no")) for f in fs]; got = [(m, s) for m, s in got if s is not None]
            meta = [dict(file=s["file"], n=s["n"], K=s["K"], p=s["p"], label=int(m["label"]), type=int(m["type"]), sub=int(m["sub"]), s=float(m["s"])) for m, s in got]; sets = [s for _, s in got]
        else:
            meta, sets = read_pack(fs[0]) if fs[0].endswith(".pack") else pickle.load(open(fs[0], "rb"))
            for s in sets:
                s["ud"] = np.random.default_rng([int(s["dseed"]), 1000003]).random((s["n"], 199))
        res, tn, tg = run(sets, nets, dev, a.rows, want, hand); more = dict(H0=np.stack([r[3] for r in res]).astype(np.float32), HW=np.array([r[4] for r in res], np.float32)) if hand else {}
        with open(o + ".part", "wb") as h:
            np.savez(h, meta=np.array(meta, dtype=object), T0=np.stack([r[0] for r in res]).astype(np.float32), W=np.array([r[1] for r in res], np.float32), G=np.stack([r[2] for r in res]).astype(np.float32), names=np.array(NAMES), **more)
        os.replace(o + ".part", o); done += len(sets); s = time.time() - t0
        print(f"{a.name} block {b + 1}/{len(blocks)}: {done} sets, {done / s:.1f} a second (networks {tn:.0f} s, general {tg:.0f} s, memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)
        if a.stop and b + 1 >= a.stop:
            break
    print("done", flush=True)


if __name__ == "__main__":
    main()
