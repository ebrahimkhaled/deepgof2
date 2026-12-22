"""quick_power.py -- compare trained networks on the same checkpoint pools (no refits needed): loss, AUC, AUC by outcome
family and misfit type, and the paired standard error of every difference from the first network. For networks of kind
bfnet also the share of p <= .05 from 199 outcomes drawn at the fit (the same draws for every network): level and power by
family and type, size-adjusted as in report.py (a common critical value per family), with paired standard errors.

Usage: python quick_power.py --data <GOF_DATA> --wpool p3/W2,p2/W2 --arm NAME=DIR [--arm ...] [--rows 25600]
Direct networks are read as in score.py. NAME=DIR+DIR+... is the log of the mean of the exponentials of several networks.
Scores are kept in <out>/weval_<pool>.npz when --out is given (fileno = number of the data set in its pool).
"""
import argparse, os
import numpy as np
import torch

from score import load_m
from train import auc, can_draw, inputs_of, load_groups, rank_p, take, turned
from network import forward_m

TYPES = ["null", "smooth", "interaction", "link", "npo", "scale", "mixture"]


class Mean(torch.nn.Module):
    """Log of the mean of the exponentials of several networks with the same inputs."""

    def __init__(self, ms):
        super().__init__(); self.ms = torch.nn.ModuleList(ms)

    def forward(self, x):
        return torch.logsumexp(torch.stack([m(x).float() for m in self.ms]), 0) - float(np.log(len(self.ms)))


def load(spec, dev):
    q = [load_m(d, dev) for d in spec.split("+")]
    return q[0] if len(q) == 1 else (Mean([m for m, _ in q]).eval(), q[0][1])


@torch.no_grad()
def scores(model, cfg, W, dev, rows, flip):
    S = {k: [] for k in ("s", "label", "type", "K", "p", "sub", "n", "cols", "fileno")}
    for n, G in W.items():
        order = np.argsort(G["p_np"], kind="stable"); bs = max(1, rows // n)
        S["p"].append(rank_p(model, cfg, G, n, dev, max(n, rows // 3), steps=cfg.get("steps", 0), flip=flip)[order] if can_draw(cfg) else np.full(len(order), np.nan))
        for k in range(0, len(order), bs):
            idx = order[k:k + bs]; it = torch.from_numpy(idx)
            d, lab = take(G, idx, None, dev)
            if flip:
                d = turned(d, G, idx, n)
            u = G["u0"][it].to(dev) if cfg.get("randres") else None
            S["s"].append(forward_m(model, cfg, inputs_of(d, cfg, u=u)).float().cpu().numpy())
            S["label"].append(lab.cpu().numpy()); S["type"].append(G["type"][it].numpy()); S["K"].append(G["K"][it].numpy())
            S["sub"].append(G["sub"][it].numpy()); S["n"].append(np.full(len(idx), n)); S["cols"].append(G["p_np"][idx]); S["fileno"].append(np.asarray(G["fileno"])[idx])
    return {k: np.concatenate(v) for k, v in S.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("GOF_DATA")); ap.add_argument("--wpool", required=True)
    ap.add_argument("--arm", action="append", required=True); ap.add_argument("--rows", type=int, default=25600)
    ap.add_argument("--out", default=None); ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--flip", type=int, default=1)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(2)
    arms = {s.partition("=")[0]: load(s.partition("=")[2], dev) for s in a.arm}
    rng = np.random.default_rng(1)
    for pool in a.wpool.split(","):
        W = load_groups(os.path.join(a.data, "cache", pool), torch.device("cpu"))
        R = {nm: scores(m, cfg, W, dev, a.rows, a.flip) for nm, (m, cfg) in arms.items()}
        base = next(iter(R.values())); lab, ty, K = base["label"], base["type"], base["K"]; N = len(lab)
        groups = {"all": np.ones(N, bool), "binary": K == 2, "ordinal": K > 2}
        groups.update({TYPES[t]: (ty == t) | (ty == 0) for t in range(1, 7)})
        draws = [rng.integers(0, N, N) for _ in range(a.boot)]
        print(f"{pool}: {N} sets")
        ref = None
        for nm, r in R.items():
            s = r["s"].astype(float)
            loss = float(np.mean(np.logaddexp(0, s) - lab * s))
            A = {g: auc(s[k], lab[k]) for g, k in groups.items()}
            B = {g: np.array([auc(s[i][k[i]], lab[i][k[i]]) for i in draws]) for g, k in groups.items() if g in ("all", "binary", "ordinal")}
            line = f"  {nm:10s} loss {loss:.4f} | " + " ".join(f"{g} {v:.4f}" for g, v in A.items())
            if ref is not None:
                line += " | minus first: " + " ".join(f"{g} {A[g] - ref[0][g]:+.4f} ({(B[g] - ref[1][g]).std():.4f})" for g in B)
            else:
                ref = (A, B)
            print(line, flush=True)
        first = None
        for nm, r in R.items():                              # power from the draws, at the critical value of level .05
            if np.isnan(r["p"]).all():
                continue
            line = f"  {nm:10s} draws |"; H = {}
            for fam, kf in (("binary", K == 2), ("ordinal", K > 2)):
                nul = r["p"][kf & (lab == 0)]; c = np.sort(nul)[int(np.floor(0.05 * len(nul)))]
                H[fam] = (r["p"] < c).astype(float); m = kf & (lab == 1)
                line += f" {fam} level {np.mean(nul <= .05):.3f} power {np.mean(r['p'][m] <= .05):.4f} adjusted {H[fam][m].mean():.4f}"
                if first is not None:
                    q = (H[fam] - first[fam])[m]; line += f" ({q.mean():+.4f}, {q.std() / np.sqrt(len(q)):.4f})"
                line += " [" + " ".join(f"{TYPES[t][:5]} {H[fam][kf & (ty == t)].mean():.3f}" for t in range(1, 7) if (kf & (ty == t)).any()) + "]"
            first = first or H
            print(line, flush=True)
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            np.savez_compressed(os.path.join(a.out, "weval_" + pool.replace("/", "_") + ".npz"), label=lab, type=ty, K=K, sub=base["sub"], n=base["n"], cols=base["cols"], fileno=base["fileno"],
                                **{"s_" + nm: r["s"] for nm, r in R.items()}, **{"p_" + nm: r["p"] for nm, r in R.items()})


if __name__ == "__main__":
    main()
