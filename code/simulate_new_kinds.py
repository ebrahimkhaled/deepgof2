"""simulate_new_kinds.py -- data sets with misfits outside the list on which DeepGOF-2 was trained, and matching sets without misfit.

Usage: python simulate_new_kinds.py --source FOLDER [FOLDER ...] --out DIR --seed 1 --part k/m [--reps 6] [--kinds all] [--nulls 200]
Every set takes its covariates, n, K and the fitted coefficients (as the true ones) from a stored .bin file of a development pool.
The misfit f is scaled so that the noncentrality of the best test that knows f (f'If after the model is taken out) is lambda, drawn
between 10 and 60, uniform on the log scale. Outcomes are drawn, the model is fitted again (Fisher scoring, step halving); a set
whose fit does not converge, or with a category of fewer than 5 rows, is drawn again up to 20 times and then left out.
Writes sets_<k>.pkl = (meta, sets) for fixed_places_kernels.py.
"""
import argparse, glob, math, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, HERE)
from data_files import JMAX, binary_flags, read_set

KINDS = {1: "wave5", 2: "wave8", 3: "bump", 4: "tenths", 5: "notch", 6: "corner", 7: "ring", 8: "oblique", 9: "checker", 10: "product3", 11: "product4", 12: "wave5cut", 13: "cornercut",
         21: "ridge", 22: "xor", 23: "step2", 24: "corner3", 25: "sawtooth", 26: "bumpcut"}


def parts(th, b, X, K):
    """Fitted category probabilities (n, K), the score basis r_k and the root of the information of the fitted model."""
    J = K - 1; eta = X @ b; G = 1 / (1 + np.exp(-(th[None] - eta[:, None]))); C = np.c_[np.zeros(len(X)), G, np.ones(len(X))]
    P = np.maximum(np.diff(C, axis=1), 1e-300); return P, G, eta


def fit(X, y, K, start=None, it=60):
    """Cumulative logit model by Fisher scoring; X standardised columns, y 1..K. Returns th, b or None."""
    n, p = X.shape; J = K - 1; cum = np.cumsum(np.bincount(y, minlength=K + 1)[1:])[:J] / n
    if (np.bincount(y, minlength=K + 1)[1:] < 5).any():
        return None
    th = np.log(cum / (1 - cum)); b = np.zeros(p)
    if start is not None:
        th, b = start[0].copy(), start[1].copy()

    def ll(th, b):
        if (np.diff(th) <= 0).any():
            return -np.inf
        P, _, _ = parts(th, b, X, K); return np.log(P[np.arange(n), y - 1]).sum()
    old = ll(th, b)
    if not np.isfinite(old):
        th, b = np.log(cum / (1 - cum)), np.zeros(p); old = ll(th, b)
    for _ in range(it):
        P, G, _ = parts(th, b, X, K); d = G * (1 - G); S = np.zeros((n, J)); a = np.arange(n); k = y - 1
        up = k < J; S[a[up], k[up]] += d[a[up], k[up]] / P[a[up], k[up]]; dn = k > 0; S[a[dn], k[dn] - 1] -= d[a[dn], k[dn] - 1] / P[a[dn], k[dn]]
        A = np.zeros((n, J, J)); i = np.arange(J); A[:, i, i] = d ** 2 * (1 / P[:, :J] + 1 / P[:, 1:])
        if J > 1:
            o = -d[:, :-1] * d[:, 1:] / P[:, 1:J]; A[:, i[:-1], i[1:]] = o; A[:, i[1:], i[:-1]] = o
        one = A.sum(2); q = J + p; M = np.zeros((q, q)); M[:J, :J] = A.sum(0); M[:J, J:] = -one.T @ X; M[J:, :J] = M[:J, J:].T; M[J:, J:] = (X * one.sum(1)[:, None]).T @ X
        g = np.r_[S.sum(0), -X.T @ S.sum(1)]
        try:
            step = np.linalg.solve(M + 1e-10 * np.eye(q) * max(1.0, np.trace(M) / q), g)
        except np.linalg.LinAlgError:
            return None
        t = 1.0
        while t > 1e-4:
            new = ll(th + t * step[:J], b + t * step[J:])
            if new >= old - 1e-10:
                break
            t /= 2
        th, b = th + t * step[:J], b + t * step[J:]
        if abs(new - old) < 1e-9 and np.abs(step).max() < 1e-5:
            P = parts(th, b, X, K)[0]
            return (th, b) if np.abs(b).max() < 15 and np.abs(th).max() < 25 else None
        old = new
    return None


def tilt(P, h):
    """Probabilities P_k exp(h_k) / sum, h (n, K)."""
    Q = P * np.exp(h - h.max(1, keepdims=True)); return Q / Q.sum(1, keepdims=True)


def strength(P, G, X, H):
    """Noncentrality of the departure with log probabilities changed by H (n, K): H'IH after the projection on the model."""
    n, K = P.shape; J = K - 1; d = G * (1 - G); W = P[:, :, None] * np.eye(K)[None] - P[:, :, None] * P[:, None, :]              # covariance of the outcome indicators
    # derivative of log P_k with respect to the J linear predictors
    D = np.zeros((n, K, J))
    for j in range(J):
        D[:, j, j] += d[:, j] / P[:, j]; D[:, j + 1, j] -= d[:, j] / P[:, j + 1]
    B = np.concatenate([D, -(D.sum(2)[:, :, None] * X[:, None, :])], 2)                                                             # (n, K, J + p)
    WB = np.einsum("nkl,nlq->nkq", W, B); M = np.einsum("nkq,nkr->qr", B, WB); v = np.einsum("nkq,nk->q", WB, H); hh = np.einsum("nk,nkl,nl->", H, W, H)
    return hh - v @ np.linalg.solve(M + 1e-9 * np.eye(len(M)) * np.trace(M) / len(M), v)


def shape(kind, Z, rich, any3, rng):
    """The function f(x) of the misfit, or None when the covariates do not allow it. Z standardised."""
    n, p = Z.shape; u = lambda j: (np.argsort(np.argsort(Z[:, j] + 1e-9 * rng.random(n))) + 0.5) / n
    if kind in ("wave5", "wave8", "bump", "tenths", "notch", "wave5cut", "ridge", "step2", "sawtooth", "bumpcut"):
        if not rich:
            return None
        j = rng.choice(rich); z = Z[:, j]
        if kind in ("wave5", "wave5cut"): return np.sin(5 * z + rng.uniform(0, 2 * np.pi))
        if kind == "wave8": return np.sin(8 * z + rng.uniform(0, 2 * np.pi))
        if kind in ("bump", "bumpcut"): c = np.quantile(z, rng.uniform(.15, .85)); return np.exp(-0.5 * ((z - c) / rng.uniform(.12, .25)) ** 2)
        if kind == "tenths": return rng.standard_normal(10)[np.minimum((u(j) * 10).astype(int), 9)]
        if kind == "notch": c = rng.uniform(.3, .6); return ((u(j) > c) & (u(j) < c + rng.uniform(.08, .15))).astype(float)
        if kind == "step2": c = np.sort(rng.uniform(.1, .9, 3)); return ((u(j) > c[0]) * 1.0 - (u(j) > c[1]) * 2.0 + (u(j) > c[2]) * 1.0)
        if kind == "sawtooth": return (u(j) * rng.integers(4, 8)) % 1.0
        if kind == "ridge": return np.abs(((z * rng.uniform(1.5, 2.5) + rng.random()) % 1.0) - .5)
    if kind in ("corner", "ring", "oblique", "checker", "cornercut", "xor", "corner3"):
        if len(rich) < (3 if kind == "corner3" else 2):
            return None
        c = rng.choice(rich, 3 if kind == "corner3" else 2, replace=False); a, b = Z[:, c[0]] * rng.choice([-1, 1]), Z[:, c[1]] * rng.choice([-1, 1])
        if kind in ("corner", "cornercut"): q = rng.uniform(.55, .75); return ((a > np.quantile(a, q)) & (b > np.quantile(b, q))).astype(float)
        if kind == "corner3": d = Z[:, c[2]]; return ((a > np.quantile(a, .45)) & (b > np.quantile(b, .45)) & (d > np.quantile(d, .45))).astype(float)
        if kind == "ring": r = np.hypot(a, b); m = np.quantile(r, rng.uniform(.35, .65)); return (np.abs(r - m) < .3).astype(float)
        if kind == "oblique": w = rng.uniform(.25, .75) * np.pi / 2; return np.sin(4 * (np.cos(w) * a + np.sin(w) * b) + rng.uniform(0, 2 * np.pi))
        if kind == "checker": return np.sign(np.sin(2 * a + rng.uniform(0, 2 * np.pi)) * np.sin(2 * b + rng.uniform(0, 2 * np.pi)))
        if kind == "xor": return ((a > np.quantile(a, rng.uniform(.35, .65))) ^ (b > np.quantile(b, rng.uniform(.35, .65)))).astype(float)
    m = 3 if kind == "product3" else 4
    if p < m:
        return None
    c = rng.choice(p, m, replace=False); return np.prod([np.clip(Z[:, k], -2.5, 2.5) for k in c], 0)


def one(src, kind, rng, dseed):
    d = read_set(src, boot=False)
    if d["status"] != 0:
        return None
    X, K, n, p = d["X"], d["K"], d["n"], d["p"]; m, s = X.mean(0), X.std(0, ddof=1)
    if (s <= 0).any():
        return None
    Z = (X - m) / s; J = K - 1; th0, b0 = d["psi"][:J] - m @ d["psi"][J:], d["psi"][J:] * s; dis = [len(np.unique(X[:, j])) for j in range(p)]; rich = [j for j in range(p) if dis[j] >= 12]
    P, G, _ = parts(th0, b0, Z, K); lam = 0.0
    if kind:
        nm = KINDS[kind]
        if nm.endswith("cut") and K < 3:
            return None
        f = shape(nm, Z, rich, None, rng)
        if f is None or f.std() < 1e-9:
            return None
        f = (f - f.mean()) / f.std(); lam = math.exp(rng.uniform(math.log(10), math.log(60)))
        if nm.endswith("cut"):                                                 # shifts of the categories that cancel for the latent predictor
            l = np.arange(K) - (K - 1) / 2; a = l ** 2 - (l ** 2).mean() if K == 3 or rng.random() < .5 else rng.standard_normal(K); a = a - a.mean(); a = a - (a @ l) / (l @ l) * l
            H = f[:, None] * (a / np.abs(a).max())[None]
        else:
            H = None
        if H is None:                                                          # common shift: the effect on log P_k of adding c f to every linear predictor
            dG = G * (1 - G); D = np.zeros((n, K)); D[:, :J] += dG / P[:, :J]; D[:, 1:] -= dG / P[:, 1:]; v = strength(P, G, Z, D * f[:, None])
        else:
            v = strength(P, G, Z, H)
        if not v > 1e-6:
            return None
        c = rng.choice([-1.0, 1.0]) * math.sqrt(lam / v)
        if abs(c) > 6:
            return None
        if H is None:
            e = th0[None] - (Z @ b0)[:, None] + c * f[:, None]; P = np.diff(np.c_[np.zeros(n), 1 / (1 + np.exp(-e)), np.ones(n)], axis=1); P = np.maximum(P, 1e-300)
        else:
            P = tilt(P, c * H)
    C = np.cumsum(P / P.sum(1, keepdims=True), 1)[:, :J]
    for _ in range(20):
        y = 1 + (rng.random(n)[:, None] > C).sum(1); r = fit(Z, y, K, (th0, b0))
        if r is not None:
            break
    else:
        return None
    b = r[1] / s; th = np.full(JMAX, np.inf); th[:J] = r[0] + m @ b
    out = dict(file=f"{dseed}", n=n, K=K, p=p, B=199, X=X, y=y[None].astype(np.int8), th=th[None], be=b[None], binf=binary_flags(X), dseed=dseed)
    return dict(file=f"{dseed}", n=n, K=K, p=p, label=int(kind > 0), type=int(kind), sub=0, s=lam, source=os.path.basename(os.path.dirname(src)) + "/" + os.path.basename(src)), out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--source", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--part", default="0/1"); ap.add_argument("--reps", type=int, default=6); ap.add_argument("--kinds", default="1-13"); ap.add_argument("--nulls", default="0", help="sets without misfit in every cell of source, n and K: one number, or 2:667,3:286,..."); ap.add_argument("--block", type=int, default=400)
    a = ap.parse_args(); k0, m0 = map(int, a.part.split("/")); os.makedirs(a.out, exist_ok=True); lo, hi = map(int, a.kinds.split("-")); t0 = time.time()
    # the sources by n and K, a fixed random order
    cells = {}
    for i, d in enumerate(a.source):
        fs = sorted(glob.glob(d + "/*.bin")); rng = np.random.default_rng([a.seed, i]); take = rng.permutation(len(fs))[:4000]
        for t in take:
            with open(fs[t], "rb") as f:
                h = np.frombuffer(f.read(40), "<i4")
            if h[7] == 0:
                cells.setdefault((i, int(h[2]), int(h[3])), []).append(fs[t])
    jobs = []; nulls = dict((int(v.split(":")[0]), int(v.split(":")[1])) for v in a.nulls.split(",")) if ":" in a.nulls else {k: int(a.nulls) for k in (2, 3, 4, 5)}
    for (i, n, K), fs in sorted(cells.items()):
        if n not in (100, 200, 400, 800):
            continue
        for kind in range(lo, hi + 1):
            jobs += [(i, n, K, kind, r) for r in range(a.reps)]
        jobs += [(i, n, K, 0, r) for r in range(nulls.get(K, 0))]
    np.random.default_rng([a.seed, 77]).shuffle(jobs); jobs = jobs[k0::m0]; meta, sets, b, lost = [], [], 0, 0
    for c, (i, n, K, kind, r) in enumerate(jobs):
        i, n, K, kind, r = map(int, (i, n, K, kind, r)); dseed = (a.seed * 10 ** 9 + i * 10 ** 8 + kind * 10 ** 6 + (n // 100) * 10 ** 5 + K * 10 ** 4 + r) % (2 ** 62); rng = np.random.default_rng([dseed, 5]); fs = cells[(i, n, K)]; got = None
        for _ in range(12):
            got = one(fs[rng.integers(len(fs))], kind, rng, dseed)
            if got is not None:
                break
        if got is None:
            lost += 1; continue
        meta.append(dict(got[0], pool=i)); sets.append(got[1])
        if len(sets) == a.block or c == len(jobs) - 1:
            with open(f"{a.out}/sets_{k0:02d}_{b:03d}.part", "wb") as f:
                pickle.dump((meta, sets), f, protocol=4)
            os.replace(f"{a.out}/sets_{k0:02d}_{b:03d}.part", f"{a.out}/sets_{k0:02d}_{b:03d}.pkl"); b += 1; meta, sets = [], []; print(f"part {k0}: {c + 1}/{len(jobs)} jobs, {lost} not possible, {time.time() - t0:.0f} s", flush=True)
    if sets:
        with open(f"{a.out}/sets_{k0:02d}_{b:03d}.part", "wb") as f:
            pickle.dump((meta, sets), f, protocol=4)
        os.replace(f"{a.out}/sets_{k0:02d}_{b:03d}.part", f"{a.out}/sets_{k0:02d}_{b:03d}.pkl")
    print(f"part {k0} done: {len(jobs)} jobs, {lost} not possible, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
