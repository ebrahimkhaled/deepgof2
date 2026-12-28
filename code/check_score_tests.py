"""check_score_tests.py -- checks of published_score_tests.py on simulated data (no data set of the paper is used).

1  Likelihood ratio tests of the fitted larger models (squares and cubes of the linear predictor, scale exp(z'gamma), F^alpha), binary and ordinal, 4,000 rows:
   the score tests must give nearly the same p-values.
2  The information matrix functions against numerical second derivatives of the category probabilities.
3  The Pearson statistic and its standard deviation against a plain formula.
4  Every statistic on outcomes drawn from the fit against the plain sum of scores, by loops.

    python check_score_tests.py"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2

import published_score_tests as S


def probabilities(theta, b, X, extra=None, kind=None):
    index = X @ b
    eta = theta[None] - index[:, None]
    if kind == "powers":
        v = (index - CENTER) / WIDTH
        eta = eta - sum(c * v**k for k, c in enumerate(extra, 2))[:, None]
    if kind == "scale":
        eta = eta * np.exp(-(X @ extra))[:, None]
    C = expit(eta)
    if kind == "asym":
        C = np.exp(-np.exp(extra[0]) * np.logaddexp(0, -eta))
    return np.diff(np.column_stack([np.zeros(len(X)), C, np.ones(len(X))]), axis=1)


def loss(par, X, y, K, kind, fixed_index=None):
    J, p = K - 1, X.shape[1]
    theta = np.cumsum(np.r_[par[0], np.exp(par[1:J])])
    b, extra = par[J : J + p], par[J + p :]
    if kind == "powers":                                                       # the powers are those of the fitted predictor of the null model
        eta = theta[None] - (X @ b)[:, None] - sum(c * fixed_index**k for k, c in enumerate(extra, 2))[:, None]
        P = np.diff(np.column_stack([np.zeros(len(X)), expit(eta), np.ones(len(X))]), axis=1)
    else:
        P = probabilities(theta, b, X, extra, kind)
    v = P[np.arange(len(y)), y]
    return 1e10 if (v <= 0).any() else -np.log(v).sum()


def fit(X, y, K, kind=None, extra=0, start=None, fixed_index=None):
    if start is None:
        cum = np.cumsum(np.bincount(y, minlength=K))[:-1] / len(y)
        th = np.log(cum / (1 - cum))
        start = np.r_[th[0], np.log(np.diff(th)), np.zeros(X.shape[1])]
    r = minimize(loss, np.r_[start, np.zeros(extra)], args=(X, y, K, kind, fixed_index), method="BFGS", options=dict(gtol=1e-6, maxiter=1000))
    return r.x, r.fun


def make(rng, n, K, p):
    X = rng.normal(size=(n, p))
    X[:, 0] = rng.gamma(2, size=n) - 2
    if p > 2:
        X[:, 2] = rng.random(n) < 0.4
    b = rng.normal(size=p) * 0.6
    theta = np.sort(rng.normal(size=K - 1)) + np.arange(K - 1) * 0.8
    P = probabilities(theta - theta.mean(), b, X)
    return X, (rng.random(n)[:, None] > np.cumsum(P, 1)[:, :-1]).sum(1)


def main():
    rng = np.random.default_rng(5)
    print("score test and likelihood ratio test, 4,000 rows")
    worst = {}
    for K in (2, 2, 2, 3, 3, 4, 4, 5):
        p = int(rng.integers(2, 5))
        X, y = make(rng, 4000, K, p)
        x0, l0 = fit(X, y, K)
        J = K - 1
        theta, b = np.cumsum(np.r_[x0[0], np.exp(x0[1:J])]), x0[J:]
        got = S.all_tests(X, y, theta, b, 1, 199)
        index = X @ b
        v = (index - index.mean()) / index.std()
        line = [f"K = {K}, p = {p}"]
        for name, kind, extra in (("reset1", "powers", 1), ("reset2", "powers", 2), ("scale", "scale", p), ("asym", "asym", 1)):
            if name == "asym" and K == 2:
                continue
            _, l1 = fit(X, y, K, kind, extra, x0, v)
            lr = chi2.sf(max(0, 2 * (l0 - l1)), extra)
            worst.setdefault(name, []).append(abs(lr - got[f"p_{name}"]))
            line.append(f"{name} {got[f'p_{name}']:.3f} / {lr:.3f}")
        print("  " + "; ".join(line), flush=True)
    print("  largest difference: " + ", ".join(f"{k} {max(v):.3f}" for k, v in worst.items()))

    print("information matrix functions against numerical second derivatives")
    for K in (2, 4):
        X, y = make(rng, 300, K, 3)
        x0, _ = fit(X, y, K)
        J = K - 1
        theta, b = np.cumsum(np.r_[x0[0], np.exp(x0[1:J])]), x0[J:]
        F = S.Fit(X, y, theta, b)
        Z = (X - X.mean(0)) / X.std(0)
        par = np.r_[theta - X.mean(0) @ b, b * X.std(0)]

        def prob(q):
            return np.diff(np.column_stack([np.zeros(300), expit(q[:J][None] - (Z @ q[J:])[:, None]), np.ones(300)]), axis=1)

        h, plain = 1e-3, []
        for a in range(len(par)):
            for c in range(a, len(par)):
                ea, ec = np.eye(len(par))[a] * h, np.eye(len(par))[c] * h
                second = (prob(par + ea + ec) - prob(par + ea - ec) - prob(par - ea + ec) + prob(par - ea - ec)) / (4 * h * h)
                plain.append((second / np.sqrt(F.P)).T.reshape(-1))
        A = F.outside(np.column_stack(plain))
        B = F.outside(F.weighted(S.information_matrix(F)))
        qa, qb = (np.linalg.svd(M, full_matrices=False) for M in (A, B))
        ra, rb = int((qa[1] > 1e-4).sum()), int((qb[1] > 1e-4).sum())
        miss = np.linalg.norm(qb[0][:, :rb] - qa[0][:, :ra] @ (qa[0][:, :ra].T @ qb[0][:, :rb]), 2)
        print(f"  K = {K}: {ra} and {rb} independent functions, distance of the two spaces {miss:.1e}")

    print("Pearson statistic and loops")
    for K in (2, 5):
        X, y = make(rng, 200, K, 3)
        x0, _ = fit(X, y, K)
        J = K - 1
        theta, b = np.cumsum(np.r_[x0[0], np.exp(x0[1:J])]), x0[J:]
        F = S.Fit(X, y, theta, b)
        Y = np.column_stack([y, F.draw(np.random.default_rng(3), 50)])
        P, n = F.P, len(y)
        # plain: statistic sum 1/P(y) - nK, variance sum_i (sum_k 1/P_ik - K^2) minus the part explained by the scores of the model
        U = np.zeros((n, K, J + 3))
        for i in range(n):
            f = F.f[i]
            for k in range(K):
                for j in range(J):
                    U[i, k, j] = ((k == j) * f[j] - (k == j + 1) * f[j]) / P[i, k]
                up, lo = (f[k] if k < J else 0.0), (f[k - 1] if k > 0 else 0.0)
                U[i, k, J:] = -(up - lo) / P[i, k] * F.Z[i]
        info = np.einsum("ika,ikb,ik->ab", U, U, P)
        cross = np.einsum("ika,ik->a", U, np.ones_like(P))
        variance = (1 / P).sum() - n * K * K - cross @ np.linalg.solve(info, cross)
        z = np.array([(1 / P[np.arange(n), c]).sum() - n * K for c in Y.T]) / np.sqrt(variance)
        total = np.array([U[np.arange(n), c].sum(0) for c in Y.T])                 # the drawn outcomes have scores that are not zero at the fit
        z = z - total @ np.linalg.solve(info, cross) / np.sqrt(variance)
        g = 1 / P
        R = (F.root * (g - K)).T.reshape(-1, 1)
        R = R / np.sqrt((R**2).sum())
        R = R - F.basis @ (F.basis.T @ R)
        R = R - F.basis @ (F.basis.T @ R)
        mine = F.scores(R / np.sqrt((R**2).sum()), Y)[0]
        print(f"  K = {K}: largest difference of the standardised Pearson statistic over 51 outcomes {np.abs(mine - z).max():.1e}")
        D = S.scale(F)
        R = F.outside(F.weighted(D))
        slow = np.zeros((R.shape[1], Y.shape[1]))
        for c in range(Y.shape[1]):
            for i in range(n):
                slow[:, c] += R[Y[i, c] * n + i] / np.sqrt(P[i, Y[i, c]])
        print(f"           scores of the scale directions against loops {np.abs(F.scores(R, Y) - slow).max():.1e}")


CENTER, WIDTH = 0.0, 1.0
if __name__ == "__main__":
    main()
