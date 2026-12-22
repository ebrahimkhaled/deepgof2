"""local_power.py -- power against misfits that shrink like n^(-1/2), for sample sizes inside and outside the training range.

Usage: python local_power.py --net DIR [--net DIR ...] --out FILE.csv [--sets 2000] [--ns 50,100,200,400,800,1600,3200] [--workers 8]
Data sets: the design, slopes and cut points of theory_check.py (5 covariates, K = 2 or 4). One misfit is added to the
cumulative logits, with strength c (100 / n)^(1/2) and a random sign:
  quad   the square of the first covariate      inter  the product of the first two covariates
  npo    the slope of the first covariate changes linearly over the cut points (K = 4)
  scale  the scale of the latent variable depends on the third covariate
quad and inter are regressed on the covariates, and the residual is scaled to standard deviation one, as in the generators.
By Theorem 2 the power of the test tends to a limit along such misfits. The yardstick is the score test of the true term (one
degree of freedom), which knows what is missing and has the largest power a test of the term can have.
Writes one row a cell: K, n, kind, sets, share of p <= .05 of the networks together (draws at the fit, without and with the leverage
factor) and of the score test, and the share of data sets whose fit failed.
"""
import argparse, math, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from scipy.stats import chi2

from network import feats_m, forward_m
from score import load_m
from theory_check import design, fit, parts

SIZE = {(2, "quad"): .90, (2, "inter"): .90, (2, "scale"): .85, (4, "quad"): .66, (4, "inter"): .66, (4, "npo"): .50, (4, "scale"): .45}


def term(kind, X, J):
    """(n, J) array of the additive misfit at strength 1, or None for the scale misfit."""
    Z = (X - X.mean(0)) / X.std(0)
    if kind == "npo":
        return Z[:, [0]] * np.linspace(-1, 1, J)[None]
    t = Z[:, 0] ** 2 if kind == "quad" else Z[:, 0] * Z[:, 1]
    A = np.column_stack([np.ones(len(X)), Z]); r = t - A @ np.linalg.lstsq(A, t, rcond=None)[0]
    return np.repeat((r / r.std())[:, None], J, 1)


def score_test(X, y, th, be, J, G):
    """p-value of the efficient score test for one added direction G (n, J) at the fit."""
    n, p = X.shape
    e = np.clip(th[None] - (X @ be)[:, None], -35, 35); F = np.hstack([np.zeros((n, 1)), 1 / (1 + np.exp(-e)), np.ones((n, 1))])
    dF = F[:, 1:-1] * (1 - F[:, 1:-1]); P = np.maximum(np.diff(F, axis=1), 1e-14)
    s = dF * ((y[:, None] == np.arange(J)) / P[:, :-1] - (y[:, None] == np.arange(1, J + 1)) / P[:, 1:])
    W = np.zeros((n, J, J)); k = np.arange(J); W[:, k, k] = dF ** 2 * (1 / P[:, :-1] + 1 / P[:, 1:])
    if J > 1:
        W[:, k[:-1], k[1:]] = W[:, k[1:], k[:-1]] = -dF[:, :-1] * dF[:, 1:] / P[:, 1:-1]
    WG = np.einsum("nij,nj->ni", W, G); C = np.concatenate([WG.sum(0), -X.T @ WG.sum(1)]); I = parts(X, y, th, be, J)[2]
    v = (G * WG).sum() - C @ np.linalg.solve(I, C); u = (G * s).sum()
    return float(chi2.sf(u * u / v, 1))


def make(job):
    """One data set of a cell with its fit and the p-value of the score test; None when the fit failed."""
    K, n, kind, i, seed = job; J = K - 1; rng = np.random.default_rng([seed, K, n, sorted({k for _, k in SIZE}).index(kind), i])
    X = design(rng, n); be0 = rng.choice([-1.0, 1.0], 5) * rng.uniform(0.3, 1.0, 5) / X.std(0)
    while True:
        pr = rng.dirichlet([4.0] * K)
        if pr.min() >= 0.07:
            break
    th0 = np.log(np.cumsum(pr)[:J] / (1 - np.cumsum(pr)[:J])) + X.mean(0) @ be0
    e = th0[None] - (X @ be0)[:, None]; c = SIZE[(K, kind)] * math.sqrt(100 / n) * rng.choice([-1.0, 1.0])
    if kind == "scale":
        z = (X[:, 2] - X[:, 2].mean()) / X[:, 2].std(); e = e / np.exp(c * z)[:, None]
    else:
        e = np.maximum.accumulate(e + c * term(kind, X, J), axis=1)
    y = (rng.random((n, 1)) > 1 / (1 + np.exp(-e))).sum(1); r = fit(X, y, J)
    if r is None:
        return None
    if kind == "scale":                                        # the first-order effect of the scale: the linear predictor times the covariate
        G = -(r[0][None] - (X @ r[1])[:, None]) * z[:, None]
    else:
        G = term(kind, X, J)
    return dict(X=X, y=y, K=K, th=r[0], be=r[1], p1=score_test(X, y, r[0], r[1], J, G))


@torch.no_grad()
def pvalues(nets, batch, dev, draws, seed):
    """p-values of the networks joined by the log of the mean of the exponentials, without and with the leverage factor."""
    f = lambda key, t=torch.float64: torch.tensor(np.stack([b[key] for b in batch]), dtype=t, device=dev)
    X = f("X"); B, n, p = X.shape; J = batch[0]["K"] - 1; g = torch.Generator(device=dev); g.manual_seed(seed); pad = lambda t: torch.nn.functional.pad(t, (0, 4 - J))
    same = dict(X=X, y=f("y", torch.int64) + 1, K=torch.full((B,), J + 1, device=dev), p=torch.full((B,), p, device=dev), binf=torch.tensor([[False] * 4 + [True]], device=dev).expand(B, -1), theta=pad(f("th")), beta=f("be"))
    x1 = feats_m(draws=torch.rand((B, n, draws), generator=g, device=dev), **same); xl = feats_m(lev=1, **same)
    join = lambda x: torch.logsumexp(torch.stack([forward_m(m, c, x).double() for m, c in nets]), 0) - math.log(len(nets))
    S, L = join(x1).cpu().numpy(), join(xl).cpu().numpy().reshape(-1)
    return tuple((1 + (S[:, 1:] >= s[:, None] - 1e-12).sum(1)) / (draws + 1) for s in (S[:, 0], L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", action="append", required=True); ap.add_argument("--out", required=True); ap.add_argument("--sets", type=int, default=2000); ap.add_argument("--draws", type=int, default=199)
    ap.add_argument("--ns", default="50,100,200,400,800,1600,3200"); ap.add_argument("--rows", type=int, default=25600); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--seed", type=int, default=20261217)
    a = ap.parse_args(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); nets = [load_m(d, dev) for d in a.net]; rows = []
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(a.workers) as ex:
        for (K, kind) in SIZE:
            for n in (int(v) for v in a.ns.split(",")):
                D = list(ex.map(make, [(K, n, kind, i, a.seed) for i in range(a.sets)], chunksize=20)); ok = [d for d in D if d is not None]; bs = max(1, a.rows // n); pN, pL = [], []
                for k in range(0, len(ok), bs):
                    q = pvalues(nets, ok[k:k + bs], dev, a.draws, 7000 * n + k); pN.append(q[0]); pL.append(q[1])
                pN, pL, p1 = np.concatenate(pN), np.concatenate(pL), np.array([d["p1"] for d in ok])
                rows.append(dict(K=K, kind=kind, n=n, sets=len(ok), failed=1 - len(ok) / len(D), N=float(np.mean(pN <= .05)), L=float(np.mean(pL <= .05)), term=float(np.mean(p1 <= .05)), size=SIZE[(K, kind)]))
                print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
