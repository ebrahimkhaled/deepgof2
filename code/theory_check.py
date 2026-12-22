"""theory_check.py -- numerical checks of the theory of the averaged factor (Theorem 1 and its proof).

Usage: python theory_check.py --net DIR [--net DIR ...] [--random K] --out DIR [--sets 2000] [--draws 199] [--ns 50,100,...]
Data sets are simulated from a known null model (5 covariates: two normal, gamma, uniform, binary; slopes +-(.3, 1) on the
standardized covariates, all zero in the part 'zero'; K = 2 or 4 categories), fitted by maximum likelihood, and scored twice by
every network: at the fit and at the true parameter.
  A  |U(y; fit) - U(y; truth)|, largest over the blocks of single covariates and pairs: it should fall like (log N / n)^(1/2)
  B  |S(y; fit) - S(y; truth)|, the same for the score
  C  the share of p <= .01, .05, .10 with draws at the fit, without (p..) and with (q..) the leverage factor: the level, for
     trained networks and for --random K networks whose weights are random numbers
Writes CHECK_<part>.csv (one row per network, K, n) into --out.
"""
import argparse, json, math, os
import numpy as np
import pandas as pd
import torch

from network import build_m, feats_m, forward_m
from score import load_m


def design(rng, n):
    x = np.column_stack([rng.standard_normal((n, 2)), rng.gamma(2.0, 1.0, n), rng.random(n), rng.random(n) < 0.4]).astype(float)
    sd = x.std(0)
    return x if (sd > 0).all() else design(rng, n)


def parts(X, y, th, be, J):
    """Category probabilities of the outcome, score and information for (cut points, slopes)."""
    n, p = X.shape
    e = np.clip(th[None] - (X @ be)[:, None], -35, 35)
    G = np.hstack([np.zeros((n, 1)), 1.0 / (1.0 + np.exp(-e)), np.ones((n, 1))])
    dG = G[:, 1:-1] * (1 - G[:, 1:-1])
    P = np.maximum(np.diff(G, axis=1), 1e-14); i = np.arange(n)
    s = dG * ((y[:, None] == np.arange(J)) / P[:, :-1] - (y[:, None] == np.arange(1, J + 1)) / P[:, 1:])
    W = np.zeros((n, J, J)); k = np.arange(J)
    W[:, k, k] = dG ** 2 * (1 / P[:, :-1] + 1 / P[:, 1:])
    if J > 1:
        W[:, k[:-1], k[1:]] = W[:, k[1:], k[:-1]] = -dG[:, :-1] * dG[:, 1:] / P[:, 1:-1]
    g = np.concatenate([s.sum(0), -X.T @ s.sum(1)])
    W1 = W.sum(2); I = np.zeros((J + p, J + p))
    I[:J, :J] = W.sum(0); I[:J, J:] = -W1.T @ X; I[J:, :J] = I[:J, J:].T; I[J:, J:] = X.T @ (X * W1.sum(1)[:, None])
    return np.log(P[i, y]).sum(), g, I


def fit(X, y, J):
    """Maximum likelihood by Fisher scoring with step halving; None when a category is empty or the fit separates."""
    if len(np.unique(y)) < J + 1:
        return None
    m, sd = X.mean(0), X.std(0); Z = (X - m) / sd
    c = np.cumsum(np.bincount(y, minlength=J + 1))[:J] / len(y)
    t = np.concatenate([np.log(c / (1 - c)), np.zeros(X.shape[1])])
    ll, g, I = parts(Z, y, t[:J], t[J:], J)
    for _ in range(60):
        try:
            d = np.linalg.solve(I, g); h = 1.0
        except np.linalg.LinAlgError:                           # the information of a separated data set vanishes
            return None
        while True:
            u = t + h * d
            if (np.diff(u[:J]) > 0).all():
                l2, g2, I2 = parts(Z, y, u[:J], u[J:], J)
                if l2 >= ll - 1e-10:
                    break
            h /= 2
            if h < 1e-8:
                return None
        t, ll, g, I = u, l2, g2, I2
        if np.abs(h * d).max() < 1e-10:
            break
    if np.abs(t).max() > 15 or np.abs(g).max() > 1e-5:
        return None
    be = t[J:] / sd
    return t[:J] + (be * m).sum(), be


@torch.no_grad()
def score(models, batch, dev, draws, seed):
    """{network: (S at the fit with draws, S at the truth, S at the fit with the leverage factor, largest block of U(fit) - U(truth))}"""
    f = lambda key, t=torch.float64: torch.tensor(np.stack([b[key] for b in batch]), dtype=t, device=dev)
    X = f("X"); B, n, p = X.shape; J = batch[0]["K"] - 1
    same = dict(X=X, y=f("y", torch.int64) + 1, K=torch.full((B,), J + 1, device=dev), p=torch.full((B,), p, device=dev),
                binf=torch.tensor([[False] * 4 + [True]], device=dev).expand(B, -1))
    pad = lambda t: torch.nn.functional.pad(t, (0, 4 - J))
    g = torch.Generator(device=dev); g.manual_seed(seed)
    x1 = feats_m(theta=pad(f("th")), beta=f("be"), draws=torch.rand((B, n, draws), generator=g, device=dev), **same)
    x0 = feats_m(theta=pad(f("th0")), beta=f("be0"), **same); xf = feats_m(theta=pad(f("th")), beta=f("be"), **same)
    xl = feats_m(theta=pad(f("th")), beta=f("be"), lev=1, **same)
    out = {}
    for nm, (net, cfg) in models.items():
        a, b = net.stats(xf), net.stats(x0)
        def blocks(st):
            return (st["t1"][..., 0] * torch.exp(0.5 * st["v1"])).reshape(B, -1, net.r1), (st["t2"][..., 0] * torch.exp(0.5 * st["v2"])).reshape(B, -1, net.r2)
        (u1, u2), (w1, w2) = blocks(a), blocks(b)
        dU = torch.maximum((u1 - w1).norm(dim=-1).amax(1), (u2 - w2).norm(dim=-1).amax(1))
        out[nm] = [forward_m(net, cfg, x).double().cpu().numpy() for x in (x1, x0, xl)] + [dU.cpu().numpy()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", action="append", required=True); ap.add_argument("--random", type=int, default=0)
    ap.add_argument("--out", required=True); ap.add_argument("--sets", type=int, default=2000); ap.add_argument("--draws", type=int, default=199)
    ap.add_argument("--ns", default="50,100,200,400,800,1600,3200"); ap.add_argument("--rows", type=int, default=25600)
    ap.add_argument("--zero", action="store_true"); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {os.path.basename(d.rstrip("/")): load_m(d, dev) for d in a.net}
    cfg = next(iter(models.values()))[1]
    for k in range(a.random):
        torch.manual_seed(9000 + k); net = build_m(cfg)
        with torch.no_grad():                                   # every weight a fresh normal number, also those that start at 0
            for v in net.parameters():
                v.normal_(0.0, 1.0 / math.sqrt(max(1, v.shape[-1] if v.dim() > 1 else 1)) if v.dim() > 1 else 0.5)
        models[f"random{k + 1}"] = (net.eval().to(dev), cfg)
    os.makedirs(a.out, exist_ok=True); rows = []
    for K in (2, 4):
        J = K - 1
        for n in (int(v) for v in a.ns.split(",")):
            rng = np.random.default_rng([a.seed, K, n, int(a.zero)]); todo = []; fail = 0
            while len(todo) < a.sets:
                X = design(rng, n); sd = X.std(0)
                be0 = np.zeros(5) if a.zero else rng.choice([-1.0, 1.0], 5) * rng.uniform(0.3, 1.0, 5) / sd
                while True:
                    pr = rng.dirichlet([4.0] * K)
                    if pr.min() >= 0.07:
                        break
                th0 = np.log(np.cumsum(pr)[:J] / (1 - np.cumsum(pr)[:J])) + X.mean(0) @ be0
                G = 1 / (1 + np.exp(-(th0[None] - (X @ be0)[:, None])))
                y = (rng.random((n, 1)) > G).sum(1)
                r = fit(X, y, J)
                if r is None:
                    fail += 1; continue
                todo.append(dict(X=X, y=y, K=K, th0=th0, be0=be0, th=r[0], be=r[1]))
            bs = max(1, a.rows // n); res = {nm: [[], [], [], []] for nm in models}
            for k in range(0, len(todo), bs):
                for nm, v in score(models, todo[k:k + bs], dev, a.draws, 1000 * n + k).items():
                    for q, w in zip(res[nm], v):
                        q.append(w)
            for nm, v in res.items():
                S1, S0, SL, dU = (np.concatenate(w) for w in v)
                pv, pl = ((1 + (S1[:, 1:] >= s.reshape(-1, 1) - 1e-12).sum(1)) / (a.draws + 1) for s in (S1[:, 0], SL))
                rows.append(dict(net=nm, K=K, n=n, sets=len(pv), failed=fail, dU=float(np.median(dU)), dU_scaled=float(np.median(dU) * math.sqrt(n)),
                                 dS=float(np.median(np.abs(S1[:, 0] - S0))), sdS=float(np.std(S1[:, 1:])), **{f"{c}{int(100 * q):02d}": float(np.mean(w <= q)) for c, w in (("p", pv), ("q", pl)) for q in (.01, .05, .10)}))
            print(pd.DataFrame(rows[-len(models):]).round(4).to_string(index=False, header=(K == 2 and n == int(a.ns.split(",")[0]))), flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(a.out, f"CHECK_{'zero' if a.zero else 'slopes'}.csv"), index=False)


if __name__ == "__main__":
    main()
