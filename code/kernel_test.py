"""kernel_test.py -- the kernel test of Lloyd and Ghahramani (2015) in two forms, on the four pools of the evaluation.

With r_i the indicator vector of the observed category minus the fitted probabilities, and k a Gaussian kernel on the standardised covariates with the
median distance between two rows as bandwidth, the squared distance between the data and the expected outcomes of the fitted model is, up to a constant,

    mmdv   sum over all i, j of k(z_i, z_j) r_i'r_j        the authors keep the terms i = j (their equation 3.4)
    mmdu   the same sum over i != j                        the form of the first evaluation, that of Muandet, Jitkrittum and Kuebler (2020)

The p-value is the rank among 199 outcomes drawn from the fitted model; the model is fitted again to each of them. A category that a drawn outcome does
not contain is left out of its fit.

    python kernel_test.py --pool FOLDER --out FILE.csv [--parts 8 --part 0] [--every 1]        FOLDER holds *.pack
    python kernel_test.py --merge FILE.csv --parts 8
    python kernel_test.py --check"""
import argparse
import glob
import os
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numba
import numpy as np
import pandas as pd

import published_score_tests as S

REFITS = 199
COLUMNS = ["file", "i", "n", "K", "p", "p_mmdv", "p_mmdu", "sec"]


@numba.njit(cache=True, fastmath=False)
def loglik(X, y, th, b, e):
    """log-likelihood of the cumulative logit model, categories 0..J; e becomes X b"""
    n, p, J = X.shape[0], X.shape[1], len(th)
    for j in range(1, J):
        if not th[j] > th[j - 1]:
            return -np.inf
    e[:] = 0.0
    for k in range(p):
        for i in range(n):
            e[i] += b[k] * X[i, k]
    total = 0.0
    for i in range(n):
        c = y[i]
        if c < J:
            z = th[c] - e[i]
            total += -np.log1p(np.exp(-z)) if z > 0 else z - np.log1p(np.exp(z))
        if c > 0:
            z = e[i] - th[c - 1]
            total += -np.log1p(np.exp(-z)) if z > 0 else z - np.log1p(np.exp(z))
        if 0 < c < J:
            total += np.log(-np.expm1(th[c - 1] - th[c]))
    return total


@numba.njit(cache=True)
def solve(H, g):
    """H x = g by Cholesky; the flag is False if H is not positive definite"""
    q = len(g)
    for j in range(q):
        for i in range(j, q):
            s = H[i, j]
            for k in range(j):
                s -= H[i, k] * H[j, k]
            if i == j:
                if not s > 1e-14:
                    return g, False
                H[j, j] = np.sqrt(s)
            else:
                H[i, j] = s / H[j, j]
    x = g.copy()
    for i in range(q):
        for k in range(i):
            x[i] -= H[i, k] * x[k]
        x[i] /= H[i, i]
    for i in range(q - 1, -1, -1):
        for k in range(i + 1, q):
            x[i] -= H[k, i] * x[k]
        x[i] /= H[i, i]
    return x, True


@numba.njit(cache=True)
def newton(X, y, th, b):
    """maximum likelihood by Newton's method with step halving, from the start th, b; returns them and X b"""
    n, p, J = X.shape[0], X.shape[1], len(th)
    q = J + p
    e, e2 = np.empty(n), np.empty(n)
    r, v = np.empty(n), np.empty(n)
    old = loglik(X, y, th, b, e)
    for _ in range(60):
        g, H = np.zeros(q), np.zeros((q, q))
        for i in range(n):
            c = y[i]
            wa = wb = 0.0
            Fa, Fb = 1.0, 0.0
            if c < J:
                Fa = 1 / (1 + np.exp(-(th[c] - e[i])))
                wa = Fa * (1 - Fa)
            if c > 0:
                Fb = 1 / (1 + np.exp(-(th[c - 1] - e[i])))
                wb = Fb * (1 - Fb)
            add = 1 / np.expm1(th[c] - th[c - 1]) if 0 < c < J else 0.0
            curve = add * (1 + add)
            if c < J:
                g[c] += 1 - Fa + add
                H[c, c] += wa + curve
            if c > 0:
                g[c - 1] -= Fb + add
                H[c - 1, c - 1] += wb + curve
            if add != 0:
                H[c, c - 1] -= curve
            r[i], v[i] = -(1 - Fa - Fb), wa + wb
            for k in range(p):
                if c < J:
                    H[J + k, c] -= X[i, k] * wa
                if c > 0:
                    H[J + k, c - 1] -= X[i, k] * wb
        for k in range(p):
            s = 0.0
            for i in range(n):
                s += X[i, k] * r[i]
            g[J + k] = s
            for l in range(k + 1):
                s = 0.0
                for i in range(n):
                    s += X[i, k] * X[i, l] * v[i]
                H[J + k, J + l] = s
        step, ok = solve(H, g)
        if not ok:
            break
        h, new = 1.0, -np.inf
        for _ in range(30):
            t2, b2 = th + h * step[:J], b + h * step[J:]
            new = loglik(X, y, t2, b2, e2)
            if new >= old - 1e-12 * abs(old):
                break
            h /= 2
        else:
            break
        th, b, gain, old = t2, b2, new - old, new
        e[:] = e2
        if gain < 1e-10:
            break
    return th, b, e


@numba.njit(cache=True)
def residuals(X, Y, K, th0, b0):
    """indicator of the category minus fitted probabilities after a new fit to every column of Y: (n, columns, K)"""
    n, R = Y.shape
    out = np.zeros((n, R, K))
    for r in range(R):
        seen = np.zeros(K, np.int64)
        for i in range(n):
            seen[Y[i, r]] = 1
        have = np.nonzero(seen)[0]
        if len(have) < 2:
            continue
        label = np.zeros(K, np.int64)
        label[have] = np.arange(len(have))
        y = label[Y[:, r]]
        th, b, e = newton(X, y, th0[have[:-1]].copy(), b0.copy())
        J = len(th)
        for i in range(n):
            low = 0.0
            for j in range(J + 1):
                up = 1 / (1 + np.exp(-(th[j] - e[i]))) if j < J else 1.0
                out[i, r, have[j]] = -(up - low)
                low = up
            out[i, r, Y[i, r]] += 1.0
    return out


def kernel_test(X, y, theta, b, seed, refits=REFITS):
    n, K = len(y), len(theta) + 1
    fit = S.Fit(X, y, theta, b)
    Y = np.column_stack([y, fit.draw(np.random.default_rng([seed, 199]), refits)]).astype(np.int64)
    sd = np.where(X.std(0) > 0, X.std(0), 1.0)
    Z = (X - X.mean(0)) / sd
    r = residuals(np.ascontiguousarray(Z), Y, K, theta - X.mean(0) @ b, b * sd)
    square = np.sum(Z**2, 1)
    D = np.maximum(square[:, None] + square[None] - 2 * Z @ Z.T, 0)
    d = np.sqrt(D[np.triu_indices(n, 1)])
    width = np.median(d) if np.median(d) > 0 else np.median(d[d > 0])
    A = r.reshape(n, -1)
    every = (A * (np.exp(-D / (2 * width**2)) @ A)).reshape(n, -1, K).sum((0, 2))
    own = np.sum(r**2, (0, 2))
    return {"p_mmdv": S.rank_p(every), "p_mmdu": S.rank_p(every - own)}, every, own, r, Y, Z


def run(pool, out, part, parts, every, block=200):
    name, rows, start, count = f"{out}.part{part}", [], time.time(), 0
    done = set(pd.read_csv(name)["i"]) if os.path.exists(name) else set()

    def write():
        pd.DataFrame(rows).reindex(columns=COLUMNS).to_csv(name, mode="a", header=not os.path.exists(name), index=False, float_format="%.6g")
        rows.clear()

    for path in sorted(glob.glob(pool + "/*.pack"))[part::parts]:
        for number, seed, X, y, theta, b in S.records(path):
            count += 1
            if number in done or count % every:
                continue
            t0 = time.time()
            p = kernel_test(X, y, theta, b, seed % 2**32)[0]
            rows.append(dict(file=f"d{number:08d}.bin", i=number, n=len(y), K=len(theta) + 1, p=X.shape[1], sec=time.time() - t0, **p))
            if len(rows) == block:
                write()
    if rows or not os.path.exists(name):
        write()
    print(f"part {part}: finished, {count} data sets, {time.time() - start:.0f} s", flush=True)


def check():
    """refits against a general optimiser, and the statistic against the first program (ml_tests.py) and plain loops"""
    import ml_tests
    import check_score_tests as C
    rng = np.random.default_rng(4)
    for K in (2, 3, 5):
        X, y = C.make(rng, 250, K, 3)
        x0, _ = C.fit(X, y, K)
        theta, b = np.cumsum(np.r_[x0[0], np.exp(x0[1 : K - 1])]), x0[K - 1 :]
        _, every, own, r, Y, Z = kernel_test(X, y, theta, b, 1, 6)
        worst = 0.0
        for c in range(7):
            q, _ = C.fit(Z, Y[:, c], K)
            P = C.probabilities(np.cumsum(np.r_[q[0], np.exp(q[1 : K - 1])]), q[K - 1 :], Z)
            worst = max(worst, np.abs(r[:, c] - (np.eye(K)[Y[:, c]] - P)).max())
        first = ml_tests.mmd_stats(Z, Y.T + 1, np.eye(K)[Y.T] - r.transpose(1, 0, 2)) * 250 * 249
        sigma = ml_tests.mmd_bandwidth(Z)
        loop = sum(np.exp(-np.sum((Z[i] - Z[j]) ** 2) / (2 * sigma**2)) * (r[i, 0] @ r[j, 0]) for i in range(250) for j in range(250))
        print(f"K = {K}: fitted probabilities against the optimiser {worst:.1e}; without i = j against the first program {np.abs(first - (every - own)).max():.1e}; "
              f"with them against loops {abs(loop - every[0]):.1e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool")
    ap.add_argument("--out")
    ap.add_argument("--merge")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--every", type=int, default=1, help="only every m-th data set")
    a = ap.parse_args()
    if a.check:
        check()
    elif a.merge:
        S.merge(a.merge, a.parts)
    else:
        run(a.pool, a.out, a.part, a.parts, a.every)
