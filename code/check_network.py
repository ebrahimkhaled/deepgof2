"""check_network.py -- numerical checks of network.py on stored data sets (--pools).
Usage: python check_network.py [--device cpu]
  1  the score equations hold at the fitted parameters (sum_i D_i's_i = 0), so s is the score of the fitted model
  2  I_i equals sum_c pi_c s(c) s(c)' over the K possible outcomes of a row, and L_i L_i'; L_i r_i = s_i
  3  over 199 parametric-bootstrap refits, U has mean 0 and covariance V for random directions (one covariate and pairs)
  4  pair_stats equals joint_stats for the directions a_r(x_j) a_r(x_l); quad_stats and spread_stats likewise
  5  log_bf equals the log ratio of the two normal densities, N(0, V + V V) against N(0, V)
  6  the score does not change when rows or covariates are permuted, covariates are shifted and rescaled, or a batch is
     padded with absent covariates; a squared direction keeps |t| under sign changes and the reversed categories
  7  the gradient of every parameter is finite
  8  the statistics of outcome vectors drawn at the fit (feats_m(..., draws)) equal those of a data set with that outcome
     and the same parameters, and are insensitive to the order in which they are computed
  9  node_lr equals the log mean of the likelihood ratios worked out outcome by outcome; for a binary outcome these are
     the ratios of the logit shifted by f; with many normal points it comes close to log_bf when the directions are small;
     node_pairs equals node_lr for the directions a_r(x_j) a_r(x_l)
"""
import argparse, glob, warnings
import numpy as np
import torch

from data_files import read_set
from direct_score import set_arrays
from network import build_m, feats_m, forward_m, joint_stats, log_bf, mirror, node_lr, node_pairs, pair_stats, quad_stats, spread_stats

warnings.filterwarnings("ignore", message="std")


def batch(d, dev, reps=None, pad=0):
    st = set_arrays(d, 15)
    r = list(range(len(st["b"]) if reps is None else min(reps, len(st["b"]))))
    P = min(15, st["p"] + pad); R = len(r)
    f = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
    return dict(X=f(st["X"][:, :P]).expand(R, -1, -1).clone(), y=f(st["y"][r].astype(np.int64)), theta=f(st["th"][r]),
                beta=f(st["be"][r][:, :P]), K=torch.full((R,), st["K"], device=dev),
                p=torch.full((R,), st["p"], device=dev), binf=f(st["binf"][:P]).expand(R, -1).clone())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu")
    ap.add_argument("--only", default=None, help="check the networks whose name holds this text, and nothing else")
    ap.add_argument("--pools", nargs="*", default=[], help="folders of data sets with 199 refits; the first 40 of each are used"); a = ap.parse_args()
    dev = torch.device(a.device)
    files = [f for q in a.pools for f in sorted(glob.glob(q + "/*.bin"))[:40]]
    if not (files or a.only):
        raise SystemExit("no data sets; name folders of evaluation pools with --pools")
    torch.manual_seed(1)
    w1 = w2 = w3 = w4 = w5 = w6 = w8 = w10 = 0.0; w11 = [0.0] * 4; used = 0; w9 = [0.0, 0.0, 0.0, 0.0]
    mean, sd, mean2, sd2 = [], [], [], []
    for path in ([] if a.only else files):
        d = read_set(path, boot=True)
        if d["status"] != 0 or d["B"] < 150:
            continue
        used += 1
        b = batch(d, dev); R, n, P = b["X"].shape; K = d["K"]; J = K - 1
        x = feats_m(**b, eq=True)
        s = x["s"].double(); Z = x["Z"].double()
        se = torch.cat([s.sum(1), -torch.einsum("bik,bil->bl", s, Z)], 1) / np.sqrt(n)
        w1 = max(w1, float(se.abs().max()))
        E = torch.zeros(R, n, J, J, dtype=torch.double, device=dev)
        Pr = x["drow"][..., 1:6].double()
        for c in range(1, K + 1):
            sc = feats_m(**{**b, "y": torch.full_like(b["y"], c)})["s"].double()
            E += Pr[..., c - 1][..., None, None] * sc[..., None] * sc[..., None, :]
        I = torch.diag_embed(x["a"].double()) + torch.diag_embed(x["b"].double(), 1) + torch.diag_embed(x["b"].double(), -1)
        w2 = max(w2, float(((E - I).abs() / (1e-3 + I.abs().amax((2, 3), keepdim=True))).max()))
        L = torch.diag_embed(x["l0"].double()) + torch.diag_embed(x["l1"][..., :J - 1].double(), -1)
        r = x["left"][..., 0].transpose(1, 2).double()
        w3 = max(w3, float(((L @ L.transpose(2, 3) - I).abs() / (1e-3 + I.abs().amax((2, 3), keepdim=True))).max()),
                 float(((L @ r[..., None])[..., 0] - s).abs().max()))
        # random smooth directions of each covariate, different for every threshold: 3 per covariate
        c1 = torch.randn(1, 1, J, P, 3, device=dev); c2 = torch.randn(1, 1, J, P, 3, device=dev)
        z, r = x["dtok"][..., 0][:, :, None, :, None], x["dtok"][..., 1][:, :, None, :, None]
        g = (torch.sin(1.5 * z + c1) + c2 * r ** 2).reshape(R, n, J, 3 * P)
        U, V, _ = joint_stats(g, x); U = U[..., 0]
        v = torch.diagonal(V, dim1=1, dim2=2)
        t = (U / torch.sqrt(v.clamp(min=1e-6)))[1:][:, v.median(0).values > 0.05]
        mean.append(t.mean(0).cpu()); sd.append(t.std(0).cpu())
        # likelihood ratios of a prior with a few points, for two groups of two directions of the first covariate
        k = min(4, R)
        xk = {key: t[:k] for key, t in x.items()}
        gk = g[:k, :, :, [0, 1, 2, 0]] * 0.4
        Uk, Vk, Rk = joint_stats(gk, xk)
        C = torch.randn(2, 5, 2, device=dev); lw = torch.randn(2, 5, device=dev)
        got, one = (node_lr(Uk.reshape(k, 1, 2, 2, 1), Rk.reshape(k, J * n, 1, 2, 2), C, lw, xk, q)[:, 0, :, 0].double() for q in (True, False))
        l0, l1 = xk["l0"].double(), xk["l1"].double()
        ft = torch.zeros(k, n, J, 4, device=dev, dtype=torch.double); Rd = Rk.double().reshape(k, J, n, 4)
        for tt in range(J - 1, -1, -1):                                          # L'f = R, from the last threshold back
            ft[:, :, tt] = (Rd[:, tt] - (l1[:, :, tt, None] * ft[:, :, tt + 1] if tt + 1 < J else 0.0)) / l0[:, :, tt, None]
        Pk = xk["drow"][..., 1:1 + K].double()
        Sc = torch.stack([feats_m(**{key: (torch.full_like(t[:k], c) if key == "y" else t[:k]) for key, t in b.items()})["s"].double() for c in range(1, K + 1)], 2)
        for h in range(2):
            lr = []
            for m in range(5):
                for sign in (1.0, -1.0):
                    fm = sign * (ft[..., 2 * h:2 * h + 2] * C[h, m].double()).sum(-1)                       # (k, n, J)
                    e = torch.einsum("bikj,bij->bik", Sc, fm)
                    lo = e - torch.log((Pk * torch.exp(e)).sum(-1, keepdim=True))
                    yk = b["y"][:k].long()[..., None] - 1
                    lr.append(lo.gather(-1, yk)[..., 0].sum(1) + torch.log_softmax(lw[h].double(), 0)[m] - np.log(2.0))
                    if K == 2:                                                   # P(Y = 1) = logistic(theta - x'b + f)
                        et = torch.logit(Pk[..., 0]) + fm[..., 0]; y1 = (b["y"][:k] == 1).double()
                        ll = (y1 * torch.nn.functional.logsigmoid(et) + (1 - y1) * torch.nn.functional.logsigmoid(-et)
                              - y1 * torch.log(Pk[..., 0]) - (1 - y1) * torch.log(Pk[..., 1])).sum(1)
                        w9[1] = max(w9[1], float((ll - lo.gather(-1, yk)[..., 0].sum(1)).abs().max()))
            w9[0] = max(w9[0], float((torch.logsumexp(torch.stack(lr), 0) - got[:, h]).abs().max()),
                        float((torch.logsumexp(torch.stack(lr[::2]), 0) + np.log(2.0) - one[:, h]).abs().max()))
        C = torch.randn(1, 4000, 2, device=dev); small = 0.25 / Vk[:, :2, :2].diagonal(dim1=1, dim2=2).amax().sqrt()
        near = node_lr(Uk[:, :2].reshape(k, 1, 1, 2, 1) * small, Rk[..., :2].reshape(k, J * n, 1, 1, 2) * small, C, torch.zeros(1, 4000, device=dev), xk)
        w9[2] = max(w9[2], float((near[:, 0, 0, 0] - log_bf(Uk[:, :2] * small, Vk[:, :2, :2] * small ** 2)[:, 0]).abs().max()))
        if P > 1:
            A = torch.tanh(z[..., 0].transpose(2, 3) + torch.randn(4, device=dev)) + r[..., 0].transpose(2, 3) * torch.randn(4, device=dev)
            U2, V2, pm = pair_stats(A, x, 2); U2 = U2[..., 0]               # 2 groups of 2 factors
            j, l = torch.triu_indices(P, P, 1)
            k = len(j) - 1
            gp = (A[:, :, j[k]] * A[:, :, l[k]])[:, :, None, :].expand(-1, -1, J, -1)
            U1, V1, R1 = joint_stats(gp * 0.15, x)
            C = torch.randn(2, 5, 2, device=dev); lw = torch.randn(2, 5, device=dev)
            u, Uc, Ec, _ = pair_stats(A * 0.15 ** 0.5, x, 2, parts=True)
            for q in (True, False):
                near = node_lr(U1.reshape(R, 1, 2, 2, 1), R1.reshape(R, J * n, 1, 2, 2), C, lw, x, q)[:, 0] - node_pairs(u, Uc, Ec, C, lw, x, q)[:, k]
                w9[3] = max(w9[3], float(near.abs().max()))
            U1, V1, _ = joint_stats(gp, x); U1 = U1[..., 0]
            raw = raw8 = (gp.square() * x["a"][..., None]).sum((1, 2)).amax(1)   # size of g'I g, the scale of rounding
            sc = V1.abs().amax((1, 2)) + 1e-2 * raw
            w4 = max(w4, float(((U1.reshape(R, 2, 2) - U2[:, k]).abs().amax((1, 2)) / sc.sqrt()).max()),
                     float(((torch.stack([V1[:, :2, :2], V1[:, 2:, 2:]], 1) - V2[:, k]).abs().amax((1, 2, 3)) / sc).max()))
            one = torch.ones(R, 4, 2, device=dev)                                # all squares and products at once
            Uq, Vq = quad_stats(A, x, one); Uq = Uq[..., 0]
            j2, l2 = torch.triu_indices(P, P, 0)
            gq = (A[:, :, j2, 1] * A[:, :, l2, 1])[:, :, None, :].expand(-1, -1, J, -1)
            U1, V1, _ = joint_stats(gq, x); U1 = U1[..., 0]
            raw = (gq.square() * x["a"][..., None]).sum((1, 2)).amax(1); sc = V1.abs().amax((1, 2)) + 1e-2 * raw
            w5 = max(w5, float(((U1 - Uq[:, 1]).abs().amax(1) / sc.sqrt()).max()), float(((V1 - Vq[:, 1]).abs().amax((1, 2)) / sc).max()))
            Uq, Vq = spread_stats(A, x, one); Uq = Uq[..., 0]
            F = torch.cumsum(x["drow"][..., 1:6], -1)[..., :J]
            gq = gq * (1.0 - 2.0 * F)[..., None]
            U1, V1, _ = joint_stats(gq, x); U1 = U1[..., 0]
            raw = (gq.square() * x["a"][..., None]).sum((1, 2)).amax(1); sc = V1.abs().amax((1, 2)) + 1e-2 * raw
            w6 = max(w6, float(((U1 - Uq[:, 1]).abs().amax(1) / sc.sqrt()).max()), float(((V1 - Vq[:, 1]).abs().amax((1, 2)) / sc).max()))
            if P > 2:                                                            # products of three covariates
                U3, V3, _ = pair_stats(A, x, 2, of=3); U3 = U3[..., 0]; c3 = torch.combinations(torch.arange(P), 3); k3 = len(c3) // 2
                g3 = A[:, :, c3[k3]].prod(2)[:, :, None, :].expand(-1, -1, J, -1)
                U1, V1, _ = joint_stats(g3, x); U1 = U1[..., 0]
                raw = (g3.square() * x["a"][..., None]).sum((1, 2)).amax(1); sc = V1.abs().amax((1, 2)) + 1e-2 * raw
                w10 = max(w10, float(((U1.reshape(R, 2, 2) - U3[:, k3]).abs().amax((1, 2)) / sc.sqrt()).max()),
                          float(((torch.stack([V1[:, :2, :2], V1[:, 2:, 2:]], 1) - V3[:, k3]).abs().amax((1, 2, 3)) / sc).max()))
            # outcomes drawn at the first fit against data sets that hold them, with the same parameters
            one = {key: t[:1] for key, t in b.items()}; R8 = 6
            yd = b["y"][1:1 + R8].t()[None]                                  # any outcomes will do: those of the refits
            xd, gd, Ad = feats_m(**one, draws=yd), g[:1], A[:1]
            xs = feats_m(**{key: t.expand(R8, *t.shape[1:]) for key, t in one.items() if key != "y"}, y=yd[0].t())
            Ua, Va, _ = joint_stats(gd, xd); Ub, Vb, _ = joint_stats(gd.expand(R8, -1, -1, -1), xs)
            rg = (gd.square() * x["a"][:1][..., None]).sum((1, 2)).amax()           # two-valued covariates alone: V is 0 up to rounding
            w8 = max(w8, float((Ua[0, :, 1:].t() - Ub[..., 0]).abs().max() / (Va.diagonal(dim1=1, dim2=2).max() + 1e-2 * rg).sqrt()))
            Ua, Va, _ = pair_stats(Ad, xd, 2)
            Ub, Vb, _ = joint_stats(gp[:1].expand(R8, -1, -1, -1), xs)
            w8 = max(w8, float((Ua[0, k, ..., 1:].permute(2, 0, 1).flatten(1) - Ub[..., 0]).abs().max() / (Vb.diagonal(dim1=1, dim2=2).max() + 1e-2 * raw8[0]).sqrt()))
            # the leverage factor: h from the definition, the efficient scores of y with it, and the draws as they were
            D = x["left"].flatten(1, 2)[..., 1:].double(); hat = torch.einsum("bij,bjk,bik->bi", D, torch.linalg.inv(D.transpose(1, 2) @ D), D)
            hi = hat.reshape(R, J, n).sum(1)
            w11[0] = max(w11[0], float((hi.sum(1) - D.shape[-1]).abs().max()), float((hi / J).max()) - 1.0)
            f1 = torch.sqrt((1.0 - hi[:1] / J).clamp(min=0.01)).float()
            xl = feats_m(**one, draws=yd, lev=1)
            U0, _, _ = joint_stats(gd, {**xd, "rs": xd["rs"] * torch.cat([f1.repeat(1, J)[..., None], torch.ones(1, J * n, R8, device=dev)], -1)})
            Ul, Vl, _ = joint_stats(gd, xl); unit = (Va.diagonal(dim1=1, dim2=2).max() + 1e-2 * rg).sqrt() if P > 1 else 1.0
            w11[1] = max(w11[1], float((Ul[..., 0] - U0[..., 0]).abs().max() / unit)); w11[2] = max(w11[2], float((Ul[..., 1:] - U0[..., 1:]).abs().max() / unit))
            Up, _, _ = pair_stats(Ad, xl, 2); Uj, _, _ = joint_stats(gp[:1], xl)
            w11[3] = max(w11[3], float((Up[0, k].flatten(0, 1) - Uj[0]).abs().max() / unit))
            v2 = torch.diagonal(V2, dim1=-2, dim2=-1).flatten(1)
            t2 = (U2.flatten(1) / torch.sqrt(v2.clamp(min=1e-6)))[1:][:, v2.median(0).values > 0.05]
            mean2.append(t2.mean(0).cpu()); sd2.append(t2.std(0).cpu())
    q = lambda v: None if a.only else np.round(np.quantile(torch.cat(v).numpy(), [0.01, 0.1, 0.5, 0.9, 0.99]), 3)
    print(f"{used} data sets")
    print(f"1 score equations: largest |sum D's| / sqrt(n) = {w1:.2e}")
    print(f"2 information by enumeration: largest relative difference = {w2:.2e}; as L L', and L r = s: {w3:.2e}")
    print(f"3 t over refits, one covariate: mean quantiles {q(mean)}, sd quantiles {q(sd)}")
    print(f"  t over refits, pairs:         mean quantiles {q(mean2)}, sd quantiles {q(sd2)}")
    print(f"4 pairs against single directions: largest relative difference {w4:.2e}; all squares and products: {w5:.2e}; with 1 - 2 F: {w6:.2e}")
    print(f"8 outcomes drawn at the fit against data sets that hold them: largest difference in standard deviations {w8:.2e}")
    print(f"9 likelihood ratios of a prior with points, against their definition: largest difference {w9[0]:.2e}; binary outcome, against the shifted"
          f" logit: {w9[1]:.2e}; many normal points and small directions, against log_bf: {w9[2]:.2e}; pairs: {w9[3]:.2e}")
    print(f"10 products of three covariates against single directions: largest relative difference {w10:.2e}")
    print(f"11 leverages: they sum to the number of parameters and are at most 1, up to {w11[0]:.2e}; scores of y with the factor, against the definition: "
          f"{w11[1]:.2e}; of the draws, unchanged: {w11[2]:.2e}; pairs against single directions: {w11[3]:.2e}")
    G = torch.randn(50, 5, 9, dtype=torch.double); V = G @ G.transpose(1, 2) / 3; U = torch.randn(50, 5, dtype=torch.double) * 2
    N = lambda S: torch.distributions.MultivariateNormal(torch.zeros(5, dtype=torch.double), S).log_prob(U)
    print(f"5 log Bayes factor against the normal densities: largest difference {float((log_bf(U[..., None], V)[..., 0] - (N(V + V @ V) - N(V))).abs().max()):.2e}")

    mu = torch.randn(5, dtype=torch.double)                            # coefficients with mean mu: U ~ N(V mu, V + V V)
    lr = torch.distributions.MultivariateNormal(V @ mu, V + V @ V).log_prob(U) - N(V)
    lm = torch.distributions.MultivariateNormal(-V @ mu, V + V @ V).log_prob(U) - N(V)
    both = torch.logaddexp(lr, lm) - np.log(2)
    print(f"  with a mean: largest difference {float((log_bf(U[..., None], V, mu)[..., 0] - lr).abs().max()):.2e};"
          f" with the mean or its negative: {float((log_bf(U[..., None], V, mu, True)[..., 0] - both).abs().max()):.2e}")

    for name, cfg in (("bfnet", dict(arch="bfnet")), ("bfnet + means", dict(arch="bfnet", mean=1)),
                      ("bfnet + psi", dict(arch="bfnet", psi=1)), ("bfnet + hq", dict(arch="bfnet", hq=2)), ("pure bfnet + hv", dict(arch="bfnet", psi=1, pw=1, hv=2, pure=1)), ("pure bfnet", dict(arch="bfnet", psi=1, pure=1)),
                      ("pure bfnet + weights of the places, means of both signs, hq", dict(arch="bfnet", psi=1, mean=2, pw=1, hq=2, pure=1)),
                      ("pure bfnet + points", dict(arch="bfnet", psi=1, pure=1, nodes=8)),
                      ("pure bfnet + points, pairs too", dict(arch="bfnet", psi=1, pw=1, pure=1, joint=0, nodes=8, nodes2=4)),
                      ("pure bfnet + own scales, hq, hv", dict(arch="bfnet", psi=1, pw=1, pure=1, hq=2, hv=2, vn=1)),
                      ("pure bfnet + own scales, points", dict(arch="bfnet", psi=1, pw=1, pure=1, joint=0, nodes=8, nodes2=4, vn=1)),
                      ("bfnet + own scales, vanishing correction", dict(arch="bfnet", psi=1, pw=1, cut=1, hv=2, vn=1)),
                      ("pure bfnet + points of one sign", dict(arch="bfnet", psi=1, pw=1, hq=2, pure=1, nodes=8, sym=0)),
                      ("bfnet + points, vanishing correction", dict(arch="bfnet", psi=1, nodes=8, cut=1)),
                      ("pure bfnet + triples", dict(arch="bfnet", psi=1, pw=1, pure=1, hv=2, h3=2, r3=3)),
                      ("pure bfnet + leverage factor", dict(arch="bfnet", psi=1, pw=1, pure=1, hv=2, lev=1)),
                      ("reduced: fixed functions", dict(arch="bfnet", psi=1, pw=1, pure=1, hv=2, layers=0)),
                      ("reduced: no context", dict(arch="bfnet", psi=1, pw=1, pure=1, hv=2, ctx=0)),
                      ("bfnet + eq", dict(arch="bfnet", eq=16)),
                      ("eqnet", dict(arch="eqnet", hidden=32))):
        if a.only and a.only not in name:
            continue
        cfg["kset"] = [2, 3, 4, 5]
        net = build_m(cfg).to(dev)
        if cfg.get("pw"):                                              # these weights are 0 at the start
            for v in (net.w1.weight, net.wg.weight, net.prior.weight):
                v.data.normal_(0.0, 0.3)
        worst = dict(rows=0.0, cols=0.0, scale=0.0, pad=0.0, mirror=0.0, draws=0.0)
        gen = torch.Generator(device=dev); gen.manual_seed(5); bad = []
        for path in files[::7]:
            d = read_set(path, boot=True)
            if d["status"] != 0:
                continue
            b = batch(d, dev, 3); n, P = b["X"].shape[1:]
            f = lambda bb: forward_m(net, cfg, feats_m(**bb, eq=True, lev=cfg.get("lev", 0)))
            with torch.no_grad():
                s0 = f(b)
                pr = torch.randperm(n, device=dev); pc = torch.randperm(P, device=dev)
                up = lambda k, v: worst.__setitem__(k, max(worst[k], float(v)))
                up("rows", (f({**b, "X": b["X"][:, pr], "y": b["y"][:, pr]}) - s0).abs().max())
                up("cols", (f({**b, "X": b["X"][:, :, pc], "beta": b["beta"][:, pc], "binf": b["binf"][:, pc]}) - s0).abs().max())
                k = torch.rand(P, device=dev, dtype=torch.double) * 3 + 0.2; h = torch.randn(P, device=dev, dtype=torch.double)
                be = b["beta"] / k; th = b["theta"] + (be * h).sum(1, keepdim=True)
                up("scale", (f({**b, "X": b["X"] * k + h, "beta": be, "theta": th}) - s0).abs().max())
                up("pad", (f(batch(d, dev, 3, pad=3)) - s0).abs().max())
                def sq(bb):
                    x = feats_m(**bb); U, V, _ = joint_stats((x["Z"] ** 2)[:, :, None, :].expand(-1, -1, x["a"].shape[-1], -1), x); U = U[..., 0]
                    v = torch.diagonal(V, dim1=1, dim2=2)
                    return (U / torch.sqrt(v.clamp(min=1e-6))).abs() * (v > 0.05)
                X, y, th, be = mirror(b["X"], b["y"], b["theta"], b["beta"], b["K"], gen)
                up("mirror", (sq({**b, "X": X, "y": y, "theta": th, "beta": be}) - sq(b)).abs().max())
            net.zero_grad(); torch.nn.functional.softplus(f(b)).sum().backward()
            bad += [nm for nm, v in net.named_parameters() if v.grad is not None and not torch.isfinite(v.grad).all()]
            if cfg["arch"] == "bfnet" and not cfg.get("eq"):                # scores of several outcomes in one pass
                with torch.no_grad():
                    S = forward_m(net, cfg, feats_m(**b, draws=b["y"][[1, 2, 0]].t()[None].expand(3, -1, -1), lev=cfg.get("lev", 0)))
                    up("draws", (S[:, 0] - s0).abs().max())
                    up("draws", max((S[i, 1 + j] - forward_m(net, cfg, feats_m(**{**b, "y": b["y"][[1, 2, 0]]}, draws=b["y"][[1, 2, 0]].t()[None].expand(3, -1, -1), lev=cfg.get("lev", 0)))[i, 1 + j]).abs() for i in range(3) for j in range(3)))
        print(f"6 {name} ({sum(v.numel() for v in net.parameters())} weights), largest change:",
              {k: f"{v:.1e}" for k, v in worst.items()}, "| 7 parameters with a bad gradient:", sorted(set(bad)) or "none")


if __name__ == "__main__":
    main()
