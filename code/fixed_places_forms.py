"""fixed_places_forms.py -- compares the forms of the general part on the development pools (plan/README.md).

Usage: python fixed_places_forms.py [--dir data/fixed/out] [--pools PL,W2,W3,new1] [--boot 200] [--out FOLDER]
T = log[(1 - e) exp(T0 - W) + e G], G a weighted mean of families of places, each family itself a mean over its places.
Size-adjusted power at 5%: critical value of the p-values of the sets without misfit of the same pool, family (binary, ordinal) and n.
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

SIZES = (10, 20, 40, 80, 160)
S14 = (0, 1, 2, 3)                       # sizes 10 to 80
G3 = ["g0.1", "g0.2", "g0.4"]


def fam(groups, sizes=S14):
    """groups: [(weight, [names])], a group is the plain mean of its names; missing families give their weight back."""
    return dict(groups=groups, sizes=sizes)


def cs(col, ls, c, s, w):
    """A kind of columns in the two versions, common with share c and separate with share s of the weight w."""
    out = []
    if c: out.append((w * c, [f"{col}_{l}_c" for l in ls]))
    if s: out.append((w * s, [f"{col}_{l}_s" for l in ls]))
    return out


PAIR2, PAIR3 = ["g0.25", "g0.5"], ["g0.25", "g0.5", "g1.0"]
FORMS = {
    "A": fam([(.5, ["joint_g0.25_s", "joint_g0.5_s", "joint_g1.0_s"]), (.5, ["single12_g0.1_s", "single12_g0.2_s", "single12_g0.4_s"])]),
    "B": fam(cs("single12", G3, 2 / 3, 1 / 3, .4) + [(.2 * 2 / 3, ["pair_g0.25_c", "pair_g0.5_c"]), (.2 / 3, ["pair_g0.5_s"])] + cs("joint", ["g0.5", "g1.0", "g2.0"], 2 / 3, 1 / 3, .4)),
    "B without pairs": fam(cs("single12", G3, 2 / 3, 1 / 3, .5) + cs("joint", ["g0.5", "g1.0", "g2.0"], 2 / 3, 1 / 3, .5)),
    "C": fam(cs("single", G3, 1 / 2, 1 / 2, 1 / 3) + [(1 / 6, ["pair_g0.25_c", "pair_g0.5_c", "pair_g1.0_c"]), (1 / 6, ["pair_g0.5_s"])] + cs("joint", ["g0.5", "g1.0", "g2.0"], 1 / 2, 1 / 2, 1 / 3)),
    "C Laplace single": fam([(1 / 3, ["single_l0.5_c"]), (1 / 6, ["pair_g0.25_c", "pair_g0.5_c", "pair_g1.0_c"]), (1 / 6, ["pair_g0.5_s"])] + cs("joint", ["g0.5", "g1.0", "g2.0"], 1 / 2, 1 / 2, 1 / 3)),
    "Cosines and joint": fam([(.5, ["cos_c"])] + cs("joint", ["g0.5", "g1.0", "g2.0"], 1 / 2, 1 / 2, .5)),
    "Joint only": fam(cs("joint", ["g0.5", "g1.0", "g2.0"], 1 / 2, 1 / 2, 1.0)),
    "D with products": fam(cs("single", G3, 2 / 3, 1 / 3, .35) + cs("pair", ["g0.5"], 2 / 3, 1 / 3, .25) + [(.075, ["prod3"]), (.075, ["prod4"])] + cs("joint", ["g0.5", "g1.0"], 0, 1, .25)),
    "E with products": fam(cs("single", G3, 2 / 3, 1 / 3, .4) + [(.2, ["pair_g0.25_c", "pair_g0.5_c"]), (.1, ["pair_g0.5_s"]), (.075, ["prod3"]), (.075, ["prod4"])] + cs("joint", ["g0.5", "g1.0"], 0, 1, .15)),
    "B with products": fam([(.85 * w, k) for w, k in cs("single12", G3, 2 / 3, 1 / 3, .4) + [(.2 * 2 / 3, ["pair_g0.25_c", "pair_g0.5_c"]), (.2 / 3, ["pair_g0.5_s"])] + cs("joint", ["g0.5", "g1.0", "g2.0"], 2 / 3, 1 / 3, .4)] + [(.075, ["prod3"]), (.075, ["prod4"])]),
    "Single and joint, simple": fam([(.5, ["single_g0.1_c", "single_g0.2_c", "single_g0.4_c"]), (.5, ["joint_g0.5_s", "joint_g1.0_s", "joint_g2.0_s"])]),
}


def lse(a, w, axis):
    """log of the sum of w exp(a) along an axis, NaN = weight given back to the others."""
    ok = np.isfinite(a); w = np.broadcast_to(w, a.shape) * ok; m = np.where(ok, a, -np.inf).max(axis, keepdims=True); m = np.where(np.isfinite(m), m, 0.0)
    s = (w * np.exp(np.where(ok, a, -1e4) - m)).sum(axis); t = w.sum(axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(t > 0, np.log(s) - np.log(t) + np.squeeze(m, axis), np.nan)


def general(G, names, form):
    """G (sets, families, sizes, 200) -> (sets, 200)."""
    at = {k: i for i, k in enumerate(names)}; parts, w = [], []
    for v, ks in form["groups"]:
        g = G[:, [at[k] for k in ks]][:, :, list(form["sizes"])]; g = g.reshape(len(g), -1, g.shape[-1])
        parts.append(lse(g, np.ones((1, g.shape[1], 1)), 1)); w.append(v)
    P = np.stack(parts, 1); return lse(P, np.array(w)[None, :, None], 1)


def pvals(T):
    return (1 + (T[:, 1:] >= T[:, :1] - 1e-9).sum(1)) / T.shape[1]


def cut(p0):
    s = np.sort(p0); c = s[int(np.ceil(0.05 * len(s))) - 1]; lo, hi = np.searchsorted(s, c, "left"), np.searchsorted(s, c, "right")
    return c, (0.05 * len(s) - lo) / (hi - lo)


def reject(p, c, g):
    return np.where(p < c, 1.0, np.where(p == c, g, 0.0))


def load(d, pool, forms, shares):
    """meta with one column of p-values for every test."""
    M = []
    for f in sorted(glob.glob(f"{d}/{pool}_[0-9][0-9][0-9].npz")):
        q = np.load(f, allow_pickle=True); m = pd.DataFrame(list(q["meta"])); N = q["T0"].astype(float) - q["W"][:, None]; names = list(q["names"]); G = q["G"].astype(float)
        if os.path.exists(f[:-4] + ".prod.npz"):
            z = np.load(f[:-4] + ".prod.npz"); assert list(z["files"]) == list(m.file), "other data sets"; G = np.concatenate([G, z["G3"][:, None], z["G4"][:, None]], 1).astype(float); names += ["prod3", "prod4"]
        m["p_N"] = pvals(q["T0"].astype(float))
        for k, form in forms.items():
            if any(b not in names for _, a in form["groups"] for b in a):
                continue
            g = general(G, names, form); m[f"p_{k}|alone"] = np.where(np.isfinite(g[:, 0]), pvals(g), np.nan)
            for e in shares:
                a = np.stack([N, g], 1); m[f"p_{k}|{e}"] = pvals(lse(a, np.array([1 - e, e])[None, :, None], 1))
        M.append(m)
    if not M:
        return None
    M = pd.concat(M, ignore_index=True); M["pool"] = pool; M["fam"] = np.where(M.K == 2, "bin", "ord"); return M


def adjusted(M, tests, rng=None):
    """Rejections at the size-adjusted 5% level, one column for each test; rng: bootstrap sample of the null sets."""
    R = pd.DataFrame(index=M.index, columns=tests, dtype=float)
    for _, g in M.groupby(["pool", "fam", "n"]):
        nul = g.index[g.label == 0]; one = g.index[g.label == 1]
        if len(nul) < 20 or not len(one):
            continue
        if rng is not None:
            nul = rng.choice(nul, len(nul))
        for t in tests:
            p0 = M.loc[nul, t].values; R.loc[one, t] = reject(M.loc[one, t].values, *cut(p0[np.isfinite(p0)]))
    return R


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="data/fixed/out"); ap.add_argument("--pools", default="PL,W2,W3,new1"); ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--shares", default="0.05,0.1,0.2"); ap.add_argument("--save", default="data/fixed/pvalues.pkl"); a = ap.parse_args(); shares = [float(v) for v in a.shares.split(",")]
    L = [load(a.dir, p, FORMS, shares) for p in a.pools.split(",")]; M = pd.concat([m for m in L if m is not None], ignore_index=True); M.to_pickle(a.save); print("saved", len(M), "sets")


if __name__ == "__main__":
    main()
