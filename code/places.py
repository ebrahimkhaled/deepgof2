"""places.py -- does the place with the largest posterior share name the covariate, or the pair, that carries the misfit?

Usage: python places.py --pool-dir DIR --net DIR [--net DIR ...] --out FILE.csv [--every k] [--lev 0] [--rows 60000] [--flip all]
The score is the log of a weighted mean of Bayes factors, so every place has a posterior share. For a data set with a misfit in one
covariate (smooth terms, unequal slopes, unequal scale) the covariates are ranked by the share of their own places, for an
interaction the pairs are ranked by theirs. Next to it stands the usual practice, score tests for one more term at a time:
  smooth       the square of each covariate (binary columns have none and come last)
  interaction  the product of each pair
  npo          a slope of its own at every cut point for each covariate
One row per data set with a misfit: file, n, K, p, type, sub, car1, car2, m = number of candidates, r_net and r_term = rank of the true
one (1 = first), top = its share, and the shares of the kinds of places (s_single, s_joint, s_row, s_pair, s_triple, s_all, s_spread).
The places of a network and their weights are put together here and compared with its score (difference printed at the end).
"""
import argparse, glob, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch

from network import feats_m, forward_m, project, quad_stats
from score import load_m, read_one

ONE = {1, 4, 5}                                                              # smooth, npo, scale: one covariate carries the misfit


def members(net, x):
    """[(kind, log of weight times factor, kinds' own index)] of every place. The weights are those of the training, whose sum differs
    between networks, so a network counts by its sum, as in score.py."""
    st = net.stats(x); cm = x["cmask"]; B = len(cm)
    w = net.prior(x["sets"]).float() + (st["wg"] if net.pw else 0.0)
    out, g = [], 0
    def inner(l, m, key):                                                    # weights of the members inside a group
        v = st[key].float() if key in st else torch.zeros_like(l)
        v = v.masked_fill(m[..., None] == 0, -1e4)
        return v - torch.logsumexp(v, 1, keepdim=True)
    l1 = st["l1"][..., 0]
    out.append(("single", w[:, None, :net.h1] + inner(l1, cm, "w1") + l1)); g = net.h1
    if net.joint:
        out.append(("joint", w[:, g:g + net.h1] + st["lj"][..., 0])); g += net.h1
    if net.h0:
        out.append(("row", w[:, g:g + net.h0] + st["l0"][..., 0])); g += net.h0
    for h, key, mask, nm in ((net.h2, "l2", "pm", "pair"), (net.h3, "l3", "tm", "triple")):
        if h:
            if key in st:
                l = st[key][..., 0]; some = st[mask].sum(1) > 0
                v = w[:, None, g:g + h] + inner(l, st[mask], "w" + key[1]) + l
                out.append((nm, torch.where(some[:, None, None], v, torch.full_like(v, -1e4))))
                if not bool(some.all()):                                    # no pair: the group keeps its weight with factor 1
                    out.append((nm + "0", torch.where(some[:, None], torch.full_like(w[:, g:g + h], -1e4), w[:, g:g + h])))
            else:
                out.append((nm + "0", w[:, g:g + h]))
            g += h
    for h, key, nm in ((net.hq, "lq", "all"), (net.hv, "lv", "spread")):
        if h:
            out.append((nm, w[:, g:g + h] + st[key][..., 0])); g += h
    return out, w.shape[1] == g


@torch.no_grad()
def rank_all(sets, nets, dev, rows, lev):
    res = {}; worst = 0.0
    for n in sorted({s["n"] for s in sets}):
        grp = sorted([s for s in sets if s["n"] == n], key=lambda s: s["p"]); bs = max(1, rows // n)
        for k0 in range(0, len(grp), bs):
            part = grp[k0:k0 + bs]; P = max(s["p"] for s in part); B = len(part)
            f = lambda a: torch.from_numpy(np.ascontiguousarray(np.stack(a))).to(dev)
            pad = lambda a: np.concatenate([a, np.zeros(a.shape[:-1] + (P - a.shape[-1],), a.dtype)], -1) if a.shape[-1] < P else a
            d = dict(X=f([pad(s["X"]) for s in part]), y=f([s["y"][0] for s in part]).long(), theta=f([s["th"][0] for s in part]),
                     beta=f([pad(s["be"][0]) for s in part]), K=torch.tensor([s["K"] for s in part], device=dev),
                     p=torch.tensor([s["p"] for s in part], device=dev), binf=f([pad(s["binf"]) for s in part]))
            x = feats_m(**d, lev=lev); cm = x["cmask"]
            single, pair, tot, kinds = [], [], [], {}
            for net, cfg in nets:
                m, ok = members(net, x); assert ok, "places and weights do not match"
                s = torch.logsumexp(torch.cat([v.flatten(1) for _, v in m], 1), 1)
                worst = max(worst, float((s - forward_m(net, cfg, x)).abs().max()))
                tot.append(s)
                for nm, v in m:
                    kinds.setdefault(nm.rstrip("0"), []).append(torch.logsumexp(v.flatten(1), 1))
                    if nm == "single":
                        single.append(torch.logsumexp(v, 2))
                    if nm == "pair":
                        pair.append(torch.logsumexp(v, 2))
            T = torch.logsumexp(torch.stack(tot), 0)
            sh1 = torch.exp(torch.logsumexp(torch.stack(single), 0) - T[:, None]) * cm
            sh2 = torch.exp(torch.logsumexp(torch.stack(pair), 0) - T[:, None]) if pair else None
            sk = {k: torch.exp(torch.logsumexp(torch.stack(v), 0) - T).cpu().numpy() for k, v in kinds.items()}
            # one more term at a time
            Z = x["dtok"][..., 0].double() * cm[:, None, :]
            with torch.autocast(device_type=dev.type, enabled=False):
                one = torch.ones((B, 1, 2), device=dev, dtype=x["l0"].dtype)
                U, V = quad_stats(Z[..., None].to(x["l0"].dtype), x, one); U = U[:, 0, :, 0]; V = torch.diagonal(V[:, 0], dim1=1, dim2=2)
                t2 = torch.where(V > 1e-6 * n, U.square() / V.clamp(min=1e-12), torch.full_like(U, -1.0))
                J = x["l0"].shape[-1]; tn = torch.full((B, P), -1.0, device=dev, dtype=U.dtype)
                if J > 1:
                    z = Z.to(x["l0"].dtype); I = torch.eye(J, device=dev, dtype=z.dtype); Q = []
                    for k in range(J):
                        q = z[..., None] * I[k] * x["l0"][:, :, k, None, None]
                        if k + 1 < J:
                            q = q + z[..., None] * I[k + 1] * x["l1"][:, :, k, None, None]
                        Q.append(q.reshape(B, n, P * J))
                    Un, Vn, _ = project(torch.cat(Q, 1), x)
                    Un = Un[..., 0].reshape(B, P, J); Vn = Vn.reshape(B, P, J, P, J); i = torch.arange(P, device=dev)
                    Vn = Vn[:, i, :, i, :].permute(1, 0, 2, 3).double() + 1e-5 * n * I.double(); Un = Un.double()   # V has rank K - 2
                    tn = (Un[..., None, :] @ torch.linalg.solve(Vn, Un[..., None]))[..., 0, 0]
            a, b = torch.triu_indices(P, P, 0); sq = (a == b)
            sh1, t2, tn = (v.double().cpu().numpy() for v in (sh1, t2, tn)); sh2 = None if sh2 is None else sh2.double().cpu().numpy()
            pa, pb = torch.triu_indices(P, P, 1).numpy(); a, b, sq = a.numpy(), b.numpy(), sq.numpy()
            for j, s in enumerate(part):
                t, c1, c2, p = int(s["type"]), int(s["car1"]) - 1, int(s["car2"]) - 1, s["p"]
                r = dict(file=s["file"], **{"s_" + k: v[j] for k, v in sk.items()})
                if t in ONE and c1 >= 0:
                    v = sh1[j, :p]; w = {1: t2[j][sq][:p], 4: tn[j, :p]}.get(t)
                    r.update(m=p, top=v[c1], r_net=1 + int((v > v[c1]).sum()), r_term=np.nan if w is None else 1 + int((w > w[c1]).sum()))
                elif t == 2 and c2 >= 0 and sh2 is not None:
                    lo, hi = min(c1, c2), max(c1, c2); real = pb < p; k = int(np.nonzero((pa == lo) & (pb == hi))[0][0]); v = sh2[j]
                    w = t2[j]; kk = int(np.nonzero((a == lo) & (b == hi))[0][0]); cand = (~sq) & (b < p)
                    r.update(m=int(real.sum()), top=v[k], r_net=1 + int((v[real] > v[k]).sum()), r_term=1 + int((w[cand] > w[kk]).sum()))
                res[s["file"]] = r
    return res, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", required=True); ap.add_argument("--net", action="append", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=1); ap.add_argument("--lev", type=int, default=0); ap.add_argument("--rows", type=int, default=60000)
    ap.add_argument("--flip", default="no"); ap.add_argument("--readers", type=int, default=2); ap.add_argument("--chunk", type=int, default=2000)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = [load_m(d, dev) for d in a.net]; files = sorted(glob.glob(os.path.join(a.pool_dir, "*.bin")))[::a.every]
    rows, worst = [], 0.0
    with ProcessPoolExecutor(a.readers) as ex:
        for k in range(0, len(files), a.chunk):
            sets = []; meta = {}
            for row, s in ex.map(read_one, [(f, False, 1, a.flip) for f in files[k:k + a.chunk]], chunksize=16):
                if s is not None and float(row["label"]) == 1:
                    s.update(type=row["type"], car1=row["car1"], car2=row["car2"]); sets.append(s); meta[s["file"]] = row
            r, w = rank_all(sets, nets, dev, a.rows, a.lev); worst = max(worst, w)
            rows += [dict({c: meta[f][c] for c in ("n", "K", "p", "type", "sub", "car1", "car2")}, **v) for f, v in r.items()]
    d = pd.DataFrame(rows); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); d.round(6).to_csv(a.out, index=False)
    d["fam"] = np.where(d.K == 2, "bin", "ord"); q = d[(d.p >= 2) & d.m.notna() & (d.m >= 2)]
    t = q.groupby(["type", "fam"]).agg(sets=("m", "size"), chance=("m", lambda v: np.mean(1 / v)), net=("r_net", lambda v: np.mean(v == 1)), term=("r_term", lambda v: np.mean(v == 1) if v.notna().any() else np.nan),
                                       net2=("r_net", lambda v: np.mean(v <= 2)), term2=("r_term", lambda v: np.mean(v <= 2) if v.notna().any() else np.nan), share=("top", "mean"))
    print(t.round(3).to_string()); print("largest difference between the sum of the places and the score:", f"{worst:.2e}")


if __name__ == "__main__":
    main()
