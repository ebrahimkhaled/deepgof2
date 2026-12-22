"""handmade_network.py -- the averaged factor with directions written down by hand, for comparison with the trained networks.

Usage: python handmade_network.py --out DIR [--size 1,2,3]
Writes DIR/hand_<size>/{config.json,last.pt,DONE}, readable like a trained network (network.BFNet with layers = 0). Places:
  one covariate   four cosines of its ranks, sine and cosine of twice its standardised value (same at all cut points);
                  its own value at each cut point (unequal slopes); its value times the linear predictor (unequal scale);
                  the three groups also for all covariates together
  whole row       square and cube of the linear predictor
  pairs           the product of the two standardised values
  spread          all squares and products of the values times 1 - 2 F (slopes that vary between subjects)
All kinds of places have the same weight, and so have the covariates and the pairs within a kind. The coefficients are
N(0, 9 size^2 / n), that is, a direction of unit variance moves its chi-square statistic by about 9 size^2 times the mean
information of a row.
"""
import argparse, json, math, os
import torch

from network import JMAX, build_m

Z, COS1, SIN2, COS2 = 0, 4, 8, 9                       # positions in the twelve covariate inputs (feats_m: dtok)


def hand(size):
    cfg = dict(arch="bfnet", psi=1, pure=1, pw=1, hv=1, hidden=12, layers=0, h1=3, r1=6, h0=1, r0=2, h2=1, r2=1, kset=[2, 3, 4, 5], study="averaged")
    m = build_m(cfg)
    with torch.no_grad():
        for layer in (m.g1, m.g0, m.c1, m.c0, m.a2, m.av):
            layer.weight.zero_(); layer.bias.zero_()
        for q in (m.w1, m.wg, m.w2):
            for t in q.parameters():
                t.zero_()
        g = m.g1.weight.view(18, JMAX, -1); c = m.c1.weight.view(18, 3, -1)
        for i, k in enumerate([COS1, COS1 + 1, COS1 + 2, COS1 + 3, SIN2, COS2]):
            g[i, :, k] = math.sqrt(2.0)                 # unit variance
        for j in range(JMAX):
            g[6 + j, j, Z] = 1.0
        c[12, 0, Z] = 1.0
        m.c0.bias.view(2, 3)[0, 1] = 1.0; m.c0.bias.view(2, 3)[1, 2] = 1.0
        m.a2.weight[0, Z] = 1.0; m.av.weight[0, Z] = 1.0
        m.scale.bias.fill_(math.log(size)); m.sv.fill_(math.log(size))
    return m, cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--size", default="1,2,3"); a = ap.parse_args()
    for v in a.size.split(","):
        m, cfg = hand(float(v)); d = f"{a.out}/hand_{v}"; os.makedirs(d, exist_ok=True)
        torch.save(m.state_dict(), d + "/last.pt"); json.dump(cfg, open(d + "/config.json", "w"), indent=1); open(d + "/DONE", "w").write("by hand\n")
        print(d, sum(t.numel() for t in m.parameters()), "entries")
