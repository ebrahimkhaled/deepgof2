"""compare_forms.py -- choose the form of the network from the scores of a screen on the W pools.

Usage: python compare_forms.py --weval DIR [--weval DIR ...] --arm NAME=NETSTRING [--arm ...] [--dear NAME,NAME] --out DIR
DIR holds weval_<pool>.npz of quick_power.py (p-values from draws at the fit, sets with random signs).
Power at the 5% level within a pool and family (binary, ordinal): the share of p below the critical value c plus the part
of the share at c that brings the rejections of the sets without misfit to exactly .05. The mean over the cells decides;
an arm named in --dear (more compute) must beat the best of the others by more than .005.
Writes NET (the string of the winner), PICK (its name) and pick.json, and prints the table.
"""
import argparse, glob, json, os
import numpy as np

TYPES = ["null", "smooth", "interaction", "link", "npo", "scale", "mixture"]


def weights(p, nul, level=0.05):
    """Rejection probability of every p-value for a test whose rejection share among p[nul] is exactly the level."""
    q = np.sort(p[nul]); c = q[int(np.floor(level * len(q)))]
    lo, hi = np.mean(q < c), np.mean(q <= c)
    return np.where(p < c, 1.0, np.where(p == c, (level - lo) / (hi - lo), 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weval", action="append", required=True); ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--dear", default=""); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    nets = dict(s.split("=", 1) for s in a.arm); R = {k: {} for k in nets}; dif = {k: [] for k in nets}; by = {k: {} for k in nets}
    files = {}
    for d in a.weval:
        for f in sorted(glob.glob(os.path.join(d, "weval_*.npz"))):
            files.setdefault(os.path.basename(f)[6:-4], []).append(np.load(f))
    ref = next(iter(nets))
    for pool, zs in files.items():
        lab, K, ty = (zs[0][k] for k in ("label", "K", "type"))
        P = {k: next(z["p_" + k] for z in zs if "p_" + k in z.files) for k in nets}
        for fam, kf in (("binary", K == 2), ("ordinal", K > 2)):
            W = {k: weights(P[k][kf], lab[kf] == 0) for k in nets}; m = lab[kf] == 1
            for k in nets:
                R[k][f"{pool} {fam}"] = (float(W[k][m].mean()), float(np.mean(P[k][kf][~m] <= 0.05)))
                dif[k].append((W[k] - W[ref])[m])
                for t in range(1, 7):
                    h = ty[kf] == t
                    if h.any():
                        by[k].setdefault(f"{fam[:3]} {TYPES[t]}", []).append(float(W[k][h].mean()))
    cells = list(R[ref]); mean = {k: float(np.mean([R[k][c][0] for c in cells])) for k in nets}
    print("power at level .05 (raw share of p <= .05 without misfit); last: mean, difference from", ref, "(SE)")
    for k in nets:
        se = np.sqrt(sum(v.var() / len(v) for v in dif[k])) / len(cells)
        print(f"{k:6s} " + " ".join(f"{R[k][c][0]:.3f} ({R[k][c][1]:.3f})" for c in cells) + f" | {mean[k]:.4f} {mean[k] - mean[ref]:+.4f} ({se:.4f})")
    print("cells:", ", ".join(cells))
    for k in nets:
        print(f"{k:6s} " + " ".join(f"{t} {np.mean(v):.3f}" for t, v in by[k].items()))
    dear = set(a.dear.split(",")) - {""}
    best = max((k for k in nets if k not in dear), key=mean.get)
    for k in sorted(dear & set(nets), key=mean.get, reverse=True):
        if mean[k] > mean[best] + 0.005:
            best = k; break
    print("chosen:", best, nets[best])
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "NET"), "w").write(nets[best]); open(os.path.join(a.out, "PICK"), "w").write(best)
    json.dump(dict(cells=R, mean=mean, pick=best), open(os.path.join(a.out, "pick.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
