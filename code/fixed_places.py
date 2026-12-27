"""fixed_places.py -- the fixed places of DeepGOF-2 beside the frozen networks, on the same drawn outcomes.

Usage: python fixed_places.py --pool FOLDER --out FILE.csv [--name NAME] [--from 1 --to N --every k] [--block 400] [--rows 24000] [--hand] [--keep FOLDER]
FOLDER holds .bin files (simulate_basic.R), sets_*.pkl (simulate_new_kinds.py) or b*.pack (compact_files.R). One row for each data set:
  file, n, K, p, label, type, sub, s     p_F  the test: T = log[.8 exp(S0) + .2 exp(G)]      p_N  the networks alone      p_G  the fixed places alone
  p_FL, p_NL  p_F and p_N with the leverage factor (--lev)
  p_H, p_HF  the version in which nothing is learned, alone and with the fixed places (--hand)      T, S0, G  the values of the observed outcome
  share  posterior share of the fixed places      g_one, g_two, g_three, g_four, g_all  log factors of their kinds for the observed outcome
--keep FOLDER stores the kinds for all 200 outcomes (float32). A finished block is not computed again (<out>.parts).

The places. h is the mid-rank of a covariate divided by n, c_0 = 1, c_j(h) = sqrt(2) cos(j pi h). A function is a random combination of products of these
cosines with variances exp{-(pi l)^2 (sum of the j^2) / 2}, the projection on the model is taken out, and the variances are scaled so that their information
has the trace S = 10, 20, 40, 80 (the four factors are averaged).
  one    one column with at least three values, 40, 20 or 10 cosines (l = .03, .06, .12; the three lengths are averaged)        weight .35
  two    two columns, not both with two values, sum of the j^2 at most 32, that is 30 functions (l = .15)                        weight .25
  three, four   the product of the standardised mid-ranks of three or four columns, one direction for each subset                 weight .075 each
  all    all columns, sum of the j^2 at most D, the largest D with at most min(60, n/3) functions (l = .15 and .3 times sqrt(p)) weight .25
For more than two categories a function is added to the linear predictor (common) or to the log probability of every category by itself (separate): 2/3 and 1/3
of the weight for `one` and `two`, separate only for `all`. A kind without a place gives its weight to the others.
"""
import argparse, functools, glob, itertools, math, os, pickle, sys, time
import numpy as np, pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, HERE)
from network import common_parts, feats_m
from score import load_m, read_one
from fixed_places_kernels import HAND, MODELS, frozen, read_pack

SHARE, COMMON, SIZES = 0.2, 2 / 3, (10.0, 20.0, 40.0, 80.0)
KINDS, WEIGHT = ("one", "two", "three", "four", "all"), (.35, .25, .075, .075, .25)
ONE, TWO, ALL = ((.03, 40), (.06, 20), (.12, 10)), (.15, 32), (.15, .30)


@functools.lru_cache(None)
def orders(p, most):
    """All (j_1, ..., j_p) with 1 <= sum of squares <= D, for the largest D that gives at most `most` of them (at least D = 1, cut off by columns never)."""
    best = None
    for D in range(1, 200):
        out = []

        def grow(k, left, now):
            if k == p:
                out.append(now); return
            for j in range(int(math.isqrt(left)) + 1):
                grow(k + 1, left - j * j, now + (j,))
                if len(out) > most + 1:
                    return
        grow(0, D, ()); out = [o for o in out if any(o)]
        if len(out) > most:
            return best if best is not None else out[:0]
        best = out
    return best


def factors(U, V, raw):
    """U (B, T, M, R), V (B, T, M, M), raw (B, T) the trace before the projection: log factor, sizes averaged (B, T, R), and whether the place is real."""
    M = V.shape[-1]; t = torch.diagonal(V, dim1=-2, dim2=-1).sum(-1); real = (t > 1e-3 * raw) & (t > 1e-6)
    V = V / t.clamp(min=1e-6)[..., None, None]; U = U / t.clamp(min=1e-6).sqrt()[..., None, None]; I = torch.eye(M, dtype=V.dtype, device=V.device); out = []
    for S in SIZES:
        L = torch.linalg.cholesky_ex(I + S * V)[0]; v = torch.linalg.solve_triangular(L, U, upper=False)
        out.append(0.5 * S * v.square().sum(-2) - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)[..., None])
    return torch.logsumexp(torch.stack(out), 0) - math.log(len(SIZES)), real


def common(L, x):
    """Factors of places whose functions L (B, T, n, M) are added to the linear predictor."""
    B, T, n, M = L.shape; a0 = L.permute(0, 2, 1, 3).reshape(B, n, T * M); w = x["w"][..., None]
    raw = (a0.square() * w).sum(1).reshape(B, T, M).sum(-1); a, U, E = common_parts(a0, x); per = lambda t: t.reshape(B, -1, T, M).transpose(1, 2).reshape(B * T, -1, M)
    a, E = per(a), per(E); ww = w[:, None].expand(-1, T, -1, -1).reshape(B * T, n, 1); V = torch.baddbmm(torch.bmm((a * ww).transpose(1, 2), a), E.transpose(1, 2), E, alpha=-1)
    return factors(U.reshape(B, T, M, -1), V.reshape(B, T, M, M), raw)


@functools.lru_cache(None)
def contrasts(K, most):
    """Orthonormal contrasts of K categories, (most, most - 1), zero outside the first K rows and K - 1 columns."""
    H = np.zeros((most, most - 1))
    for j in range(1, K):
        H[:j, j - 1] = 1.0; H[j, j - 1] = -j; H[:, j - 1] /= math.sqrt(j * (j + 1))
    return H


def separate(L, x, K):
    """The same with a component of its own for every category: the function is added to its log probability. Adding it to all of them changes nothing,
    so K - 1 orthonormal contrasts carry the same factor as K components."""
    B, T, n, M = L.shape; rk = x["rk"]; J = rk.shape[1]; P = torch.exp(x["lP"].clamp(min=-60.0)); P = torch.where(x["lP"] < -1e20, torch.zeros_like(P), P)
    H = torch.from_numpy(np.stack([contrasts(int(k), J + 1) for k in K.tolist()])).to(L); K = J
    Q = torch.einsum("bjnk,btnm->bjntmk", torch.einsum("bjnl,blk->bjnk", rk * P[:, None], H), L).reshape(B, J * n, T * M * K); raw = Q.square().sum(1).reshape(B, T, M * K).sum(-1); D = x["left"].flatten(1, 2)[..., 1:]
    R = torch.baddbmm(Q, D, torch.bmm(x["Li"].transpose(1, 2), torch.bmm(x["Li"], torch.bmm(D.transpose(1, 2), Q))), alpha=-1)
    U = torch.bmm(R.transpose(1, 2), x["rs"]).reshape(B, T, M * K, -1); R = R.reshape(B, J * n, T, M * K).transpose(1, 2).reshape(B * T, J * n, M * K)
    return factors(U, torch.bmm(R.transpose(1, 2), R).reshape(B, T, M * K, M * K), raw)


def both(L, x, Ks, budget):
    """(common, separate) factors of the places in L, the second equal to the first for two categories; worked on in pieces of the places."""
    f, r, g, s = [], [], [], []; B, T, n, M = L.shape; J = x["rk"].shape[1]; ks = Ks > 2; more = bool(ks.any()); step = max(1, int(budget / (B * n * M * (J * J if more else 1))))
    for a in range(0, T, step):
        u, v = common(L[:, a:a + step], x); f.append(u); r.append(v)
        if more:
            u2, v2 = separate(L[:, a:a + step], x, Ks); u, v = torch.where(ks[:, None, None], u2, u), torch.where(ks[:, None], v2, v)
        g.append(u); s.append(v)
    return torch.cat(f, 1), torch.cat(r, 1), torch.cat(g, 1), torch.cat(s, 1)


def mean_of(f, real):
    """log of the mean of exp(f (B, T, R)) over the real places; NaN when there is none."""
    c = real.sum(1); v = torch.logsumexp(f.masked_fill(~real[..., None], -1e4), 1) - torch.log(c.clamp(min=1).to(f.dtype))[:, None]; return torch.where((c > 0)[:, None], v, torch.full_like(v, float("nan")))


def average(parts, weights):
    """log of the weighted mean of exp over a list of (B, R); a NaN member gives its weight to the others."""
    a = torch.stack(parts, 1); ok = torch.isfinite(a); w = torch.tensor(weights, dtype=a.dtype, device=a.device)[None, :, None] * ok; a = torch.where(ok, a, torch.full_like(a, -1e4)); m = a.amax(1); t = w.sum(1)
    return torch.where(t > 0, torch.log((w * torch.exp(a - m[:, None])).sum(1)) - torch.log(t) + m, torch.full_like(m, float("nan")))


def fixed_places(X, x, K, p, budget=3e7):
    """Log factors of the five kinds (B, 5, R) for a batch of data sets with the same n."""
    B, n, P = X.shape; dev = X.device; R = x["rs"].shape[-1]; Xt = X.transpose(1, 2).contiguous(); S = torch.sort(Xt, -1).values; nan = torch.full((B, R), float("nan"), device=dev)
    h = ((torch.searchsorted(S, Xt) + torch.searchsorted(S, Xt, right=True)).double() / (2 * n)).transpose(1, 2); cm = x["cmask"] > 0; some = cm & ((S[..., 1:] > S[..., :-1]).sum(-1) >= 2)
    top = max(ONE[0][1], 1); C = torch.cat([torch.ones(B, n, P, 1, dtype=h.dtype, device=dev), math.sqrt(2.0) * torch.cos(math.pi * h[..., None] * torch.arange(1, top + 1, device=dev))], -1)      # (B, n, P, 1 + top)
    var = lambda l, s: torch.exp(-(math.pi * l) ** 2 * s / 4.0)                                         # the root of the variance of a function with sum of squares s
    c, s = [], []                                                                                      # one column
    for l, m in ONE:
        j = torch.arange(1, min(m, n // 3) + 1, device=dev); L = (C[..., j] * var(l, j.double() ** 2)).float().transpose(1, 2); f, r, g, q = both(L, x, K, budget); c.append(mean_of(f, r & some)); s.append(mean_of(g, q & some))
    one = average([average(c, (1,) * 3), average(s, (1,) * 3)], (COMMON, 1 - COMMON)); two = nan
    if P > 1:                                                                                          # two columns
        i, k = torch.triu_indices(P, P, 1, device=dev); ok = cm[:, i] & cm[:, k] & (some[:, i] | some[:, k]); jm = torch.tensor([(a, b) for a in range(6) for b in range(6) if 1 <= a * a + b * b <= TWO[1]], device=dev); sq = jm.square().sum(1)
        jm = jm[torch.argsort(sq, stable=True)][:n // 3]; w = var(TWO[0], jm.square().sum(1).double()); c, r, s, q = [], [], [], []
        for a in range(0, len(i), 15):
            L = (C[:, :, i[a:a + 15]][..., jm[:, 0]] * C[:, :, k[a:a + 15]][..., jm[:, 1]] * w).float().transpose(1, 2)
            for v, t in zip((c, r, s, q), both(L, x, K, budget)):
                v.append(t)
        two = average([mean_of(torch.cat(c, 1), torch.cat(r, 1) & ok), mean_of(torch.cat(s, 1), torch.cat(q, 1) & ok)], (COMMON, 1 - COMMON))
    out = [one, two]; u = h - h.mean(1, keepdim=True); sd = u.std(1, keepdim=True); u = (u / torch.where(sd > 1e-9, sd, torch.ones_like(sd))).float()
    for order in (3, 4):                                                                               # products of three and of four columns
        if P < order:
            out.append(nan); continue
        idx = torch.combinations(torch.arange(P, device=dev), order); tot, cnt = torch.full((B, R), -1e30, device=dev), torch.zeros(B, device=dev)
        for a in range(0, len(idx), 300):
            e = idx[a:a + 300]; f = u[:, :, e].prod(-1); ok = cm[:, e].all(-1); b, U, E = common_parts(f, x); w = x["w"][..., None]; v = (b.square() * w).sum(1) - E.square().sum(1); raw = (f.square() * w).sum(1); ok = ok & (v > 1e-3 * raw) & (v > 1e-6)
            z = U.square() / v.clamp(min=1e-6)[..., None]; l = torch.logsumexp(torch.stack([0.5 * S / (1 + S) * z - 0.5 * math.log1p(S) for S in SIZES]), 0) - math.log(len(SIZES))
            tot = torch.logaddexp(tot, torch.logsumexp(l.masked_fill(~ok[..., None], -1e30), 1)); cnt += ok.sum(1)
        out.append(torch.where((cnt > 0)[:, None], tot - torch.log(cnt.clamp(min=1))[:, None], nan))
    al = torch.full((B, R), float("nan"), device=dev)                                                  # all columns together
    for q in p.unique().tolist():
        at = torch.nonzero(p == q)[:, 0]; o = torch.tensor(orders(q, min(60, n // 3)), device=dev); D = C[at][:, :, :q]; f = torch.ones(len(at), n, len(o), dtype=D.dtype, device=dev)
        for k in range(q):
            f = f * D[:, :, k][..., o[:, k]]
        y = {k: (v[at] if torch.is_tensor(v) else v) for k, v in x.items()}; g = []
        for l in ALL:
            _, _, a, b = both((f * var(l * math.sqrt(q), o.square().sum(1).double())).float()[:, None], y, K[at], budget); g.append(mean_of(a, b))
        al[at] = average(g, (1, 1)).to(al.dtype)
    return torch.stack(out + [al], 1)


def add_shrunk(x, z):
    """Puts the observed outcome with the residuals of z (leverage factor, network.feats_m lev = 1) behind the draws of x."""
    r = z["left"][..., :1]; v = (x["l0"] + x["l1"]).transpose(1, 2)[..., None]; x["rs"] = torch.cat([x["rs"], r.flatten(1, 2)], -1); x["ss"] = torch.cat([x["ss"], (v * r).sum(1)], -1)
    x["es"] = torch.cat([x["es"], torch.bmm(x["Li"], torch.bmm(x["left"][..., 1:].flatten(1, 2).transpose(1, 2), r.flatten(1, 2)))], -1)


def uniforms_of(s):
    """The random numbers of the 199 draws, those of score.py; made only when they are needed, because they are larger than the data."""
    return s["ud"] if "ud" in s else np.random.default_rng([int(s["dseed"]), 1000003]).random((s["n"], 199))


@torch.no_grad()
def run(sets, nets, hand, dev, rows, budget, lev=False):
    res = [None] * len(sets); tn = tg = 0.0; sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    for n in sorted({s["n"] for s in sets}):
        grp = sorted([i for i, s in enumerate(sets) if s["n"] == n], key=lambda i: (sets[i]["K"], sets[i]["p"])); k0 = 0
        while k0 < len(grp):
            p0 = sets[grp[min(k0 + 7, len(grp) - 1)]]["p"]; bs = max(1, int(rows / n / (1 + p0 / 5))); bs = min(bs, sum(sets[i]["K"] == sets[grp[k0]]["K"] for i in grp[k0:k0 + bs])); part = [sets[i] for i in grp[k0:k0 + bs]]; P = max(s["p"] for s in part)
            f = lambda a: torch.from_numpy(np.ascontiguousarray(np.stack(a))).to(dev)
            pad = lambda a: np.concatenate([a, np.zeros(a.shape[:-1] + (P - a.shape[-1],), a.dtype)], -1) if a.shape[-1] < P else a
            K = torch.tensor([s["K"] for s in part], device=dev); p = torch.tensor([s["p"] for s in part], device=dev); X = f([pad(s["X"]) for s in part])
            x = feats_m(X=X, y=f([s["y"][0] for s in part]).long(), theta=f([s["th"][0] for s in part]), beta=f([pad(s["be"][0]) for s in part]), K=K, p=p,
                        binf=f([pad(s["binf"]) for s in part]), draws=f([uniforms_of(s) for s in part]))
            if lev:
                add_shrunk(x, feats_m(X=X, y=f([s["y"][0] for s in part]).long(), theta=f([s["th"][0] for s in part]), beta=f([pad(s["be"][0]) for s in part]), K=K, p=p, binf=f([pad(s["binf"]) for s in part]), lev=1))
            sync(); t0 = time.time(); T, W = frozen(nets, x); T = (T.double() - W.double()[:, None]).cpu().numpy(); H = None
            if hand:                                       # {name: [network]}: further versions, scored one by one
                H = {nm: (lambda a, b: (a.double() - b.double()[:, None]).cpu().numpy())(*frozen(q, x)) for nm, q in hand.items()}
            t1 = time.time(); G = fixed_places(X, x, K, p, budget).double().cpu().numpy(); tn += t1 - t0; tg += time.time() - t1
            for j, i in enumerate(grp[k0:k0 + bs]):
                res[i] = (T[j], G[j], None if H is None else {nm: v[j] for nm, v in H.items()})
            k0 += bs
    return res, tn, tg


def pval(T, of=0):
    """p-value of the outcome in column `of` against the draws in columns 1 to 199."""
    return (1 + (T[:, 1:200] >= T[:, of:of + 1] - 1e-9).sum(1)) / 200


def rows_of(meta, res):
    """The rows of the output for some data sets."""
    np.seterr(all="ignore"); S0 = np.stack([r[0] for r in res]); k = np.stack([r[1] for r in res]); w = np.array(WEIGHT)[None, :, None] * np.isfinite(k); a = np.where(np.isfinite(k), k, -1e4); m = a.max(1); G = np.log((w * np.exp(a - m[:, None])).sum(1)) - np.log(w.sum(1)) + m
    none = ~np.isfinite(G[:, 0]); G[none] = -np.inf; mix = lambda S: np.logaddexp(S + np.log(1 - SHARE), G + np.log(SHARE)); F = mix(S0); d = pd.DataFrame(meta)
    d["p_F"], d["p_N"], d["p_G"] = pval(F), pval(S0), np.where(none, np.nan, pval(np.where(none[:, None], 0.0, G)))
    if res[0][2] is not None:
        for nm in res[0][2]:
            H = np.stack([r[2][nm] for r in res]); d[f"p_{nm}"], d[f"p_{nm}F"] = pval(H), pval(mix(H))
    if F.shape[1] > 200:                                               # with the leverage factor
        d["p_FL"], d["p_NL"] = pval(F, 200), pval(S0, 200)
    d["T"], d["S0"], d["G"], d["share"] = F[:, 0], S0[:, 0], G[:, 0], np.exp(G[:, 0] + np.log(SHARE) - F[:, 0])
    for i, nm in enumerate(KINDS):
        d["g_" + nm] = k[:, i, 0]
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pool", required=True); ap.add_argument("--out", required=True); ap.add_argument("--name", default="")
    ap.add_argument("--from", dest="lo", type=int, default=1); ap.add_argument("--to", dest="hi", type=int, default=10 ** 9); ap.add_argument("--every", type=int, default=1); ap.add_argument("--block", type=int, default=400); ap.add_argument("--files", type=int, default=1, help="compact files in a block")
    ap.add_argument("--rows", type=int, default=24000); ap.add_argument("--budget", type=float, default=3e7); ap.add_argument("--hand", action="store_true"); ap.add_argument("--arm", action="append", default=[], help="NAME=FOLDER: a further network, alone (p_NAME) and with the fixed places (p_NAMEF)"); ap.add_argument("--lev", action="store_true", help="also the p-values with the leverage factor on the observed residuals: p_FL, p_NL"); ap.add_argument("--keep", default=""); ap.add_argument("--stop", type=int, default=0)
    ap.add_argument("--odd", action="store_true", help="only the data sets with an odd number (compact files), those of the ablations of the paper"); ap.add_argument("--flip", default="no", choices=["no", "y"], help="y: categories in reverse order (compact files only)"); a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(2)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.72)             # beyond the memory of the card Windows lends that of the PC, which is very slow
    parts = a.out + ".parts"; os.makedirs(parts, exist_ok=True)
    nets = [load_m(MODELS + f"s{k}", dev) for k in range(1, 6)]; hand = {**({"H": [load_m(HAND, dev)]} if a.hand else {}), **{v.partition("=")[0]: [load_m(v.partition("=")[2], dev)] for v in a.arm}} or None; files = sorted(glob.glob(a.pool + "/*.bin"))
    if files:
        num = lambda f: int(os.path.basename(f)[1:9]); files = [f for f in files if a.lo <= num(f) <= a.hi and (num(f) - a.lo) % a.every == 0]; blocks = [files[k:k + a.block] for k in range(0, len(files), a.block)]
    else:
        made = sorted(glob.glob(a.pool + "/sets_*.pkl")) + sorted(glob.glob(a.pool + "/b*.pack")); blocks = [made[k:k + a.files] for k in range(0, len(made), a.files)]
    t0 = time.time(); done = 0
    for b, fs in enumerate(blocks):
        o = f"{parts}/{b:04d}.csv"
        if os.path.exists(o):
            continue
        if files:
            got = [read_one((f, False, 199, "no")) for f in fs]; got = [(m, s) for m, s in got if s is not None]; sets = [s for _, s in got]
            meta = [dict(file=s["file"], n=s["n"], K=s["K"], p=s["p"], label=int(m["label"]), type=int(m["type"]), sub=int(m["sub"]), s=float(m["s"])) for m, s in got]
        elif fs[0].endswith(".pack"):
            got = [read_pack(f, a.flip) for f in fs]; meta, sets = [m for g in got for m in g[0]], [s for g in got for s in g[1]]
            if a.odd:
                k = [i for i, m in enumerate(meta) if int(m["file"][1:9]) % 2 == 1]; meta, sets = [meta[i] for i in k], [sets[i] for i in k]
        else:
            got = [pickle.load(open(f, "rb")) for f in fs]; meta, sets = [m for g in got for m in g[0]], [s for g in got for s in g[1]]
        res, tn, tg = run(sets, nets, hand, dev, a.rows, a.budget, a.lev)
        if a.keep:
            os.makedirs(a.keep, exist_ok=True); np.savez(f"{a.keep}/{a.name}_{b:04d}.npz", file=np.array([m["file"] for m in meta]), S0=np.stack([r[0] for r in res]).astype(np.float32), G=np.stack([r[1] for r in res]).astype(np.float32))
        rows_of(meta, res).to_csv(o + ".tmp", index=False); os.replace(o + ".tmp", o); done += len(sets)
        print(f"{a.name} block {b + 1}/{len(blocks)}: {done} sets, {done / (time.time() - t0):.1f} a second (networks {tn:.0f} s, fixed places {tg:.0f} s, memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)
        if a.stop and b + 1 >= a.stop:
            return
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(parts + "/*.csv"))], ignore_index=True).rename(columns={"pool": "from_pool"}); d.insert(0, "pool", a.name); d.to_csv(a.out, index=False); print(f"{a.name}: done, {len(d)} sets, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
