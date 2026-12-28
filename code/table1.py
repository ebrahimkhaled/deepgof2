"""table1.py -- Table 1 of the paper from the stored p-values, in a few seconds.

Usage: python table1.py [--reps 400] [--folder ../results/evaluation]

For every pool and model: the size-adjusted power of each test at the 5% level and its type I error rate. The critical value of a
test is the one at which it rejects exactly 5% of the data sets without misfit of the same pool, model and sample size, with ties broken
by chance. Power is averaged with equal weight over the combinations of misfit type and sample size. The last lines give the lead of
DeepGOF-2 over the best published test; --reps adds its standard error from bootstrap samples of the data sets.
"""
import argparse, os
import numpy as np
import pandas as pd

POOLS = ["basic", "broad", "held_out", "textbook"]
PUBLISHED = {"binary": ["projp", "proj", "grp", "gtps", "stukel", "bagoft", "gtks", "giviti", "sz", "szp", "gtli", "gtlir", "mccg", "hl", "lecessie", "spark", "ygn", "imt", "het", "rst", "rstc", "osr"], "ordinal": ["po", "hlord", "brant", "lipsitz", "ygn", "het", "imt", "asy", "rst", "rstc", "osr"]}
OTHERS = ["mmd", "skce", "c2st", "c2stl", "direct"]
NAMES = dict(pretrained="DeepGOF-2", rst="RESET", rstc="RESET, cube", het="Unequal scale", asy="Asymmetry", imt="Information matrix", osr="Osius-Rojek", gtlir="Global, inter., raw", projp="Projection", proj="Projection, raw", grp="GRP", gtps="Global, P-splines", stukel="Stukel", bagoft="BAGofT", gtks="Global, smoothing", giviti="GiViTI", sz="Stute-Zhu, raw",
             szp="Stute-Zhu", gtli="Global, interactions", mccg="McCullagh", hl="Hosmer-Lemeshow", lecessie="Sum of squares", spark="SPARK", po="PO score", hlord="Ordinal HL", brant="Brant", lipsitz="Lipsitz", ygn="Yang et al.",
             mmd="MMD", skce="SKCE", c2st="C2ST", c2stl="C2ST, mean", direct="Direct network")


def power(cells, draw=None):
    """Mean of the size-adjusted power over the cells (p-values without misfit, p-values with one type of misfit); cells of the same
    sample size share the first array. draw: a random generator, for a bootstrap sample."""
    out, null = [], {}
    for n, p0, p1 in cells:
        if n not in null:
            null[n] = draw.integers(0, len(p0), len(p0)) if draw else np.arange(len(p0))
        i1 = draw.integers(0, len(p1), len(p1)) if draw else np.arange(len(p1)); a, b = p0[null[n]], p1[i1]; a, b = np.sort(a[np.isfinite(a)]), b[np.isfinite(b)]
        if len(a) < 20 or len(b) < 2:
            continue
        c = a[int(np.ceil(.05 * len(a))) - 1]; lo, hi = np.searchsorted(a, c, "left"), np.searchsorted(a, c, "right")
        out.append(np.mean(b < c) + (.05 * len(a) - lo) / (hi - lo) * np.mean(b == c))
    return np.mean(out) if out else np.nan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--folder", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "evaluation")); ap.add_argument("--reps", type=int, default=0); a = ap.parse_args()
    D = {p: pd.read_csv(f"{a.folder}/p_values_{p}.csv.gz") for p in POOLS}
    for model, pub in PUBLISHED.items():
        P, L, cells = {}, {}, {}
        for pool, d in D.items():
            d = d[(d.K == 2) == (model == "binary")]; null = d[d.type == 0]
            for t in ["pretrained"] + pub + OTHERS:
                v = "p_" + t; cells[pool, t] = [(n, null.loc[null.n == n, v].to_numpy(float), g[v].to_numpy(float)) for (n, _), g in d[d.type > 0].groupby(["n", "type"]) if len(g) >= 5]
                P[pool, t] = power(cells[pool, t]); L[pool, t] = (null[v].dropna() <= .05).mean()
        print(f"\n{model} models".upper() + "\n" + f"{'':22s}" + "".join(f"{p:>10s}" for p in POOLS) + "   type I error rate")
        order = sorted(pub, key=lambda t: -np.nanmean([P[p, t] for p in POOLS]))
        for t in ["pretrained"] + order + OTHERS:
            r = [L[p, t] for p in POOLS]; print(f"{NAMES[t]:22s}" + "".join(f"{P[p, t]:10.3f}" for p in POOLS) + f"   {min(r):.3f} to {max(r):.3f}")
        best = {p: max(pub, key=lambda t: np.nan_to_num(P[p, t])) for p in POOLS}
        print(f"{'best published test':22s}" + "".join(f"{best[p]:>10s}" for p in POOLS)); print(f"{'lead over it':22s}" + "".join(f"{P[p, 'pretrained'] - P[p, best[p]]:10.3f}" for p in POOLS))
        if a.reps:
            se = []
            for p in POOLS:
                seeds = np.random.default_rng(1).integers(1 << 31, size=a.reps); se.append(np.std([power(cells[p, "pretrained"], np.random.default_rng(s)) - power(cells[p, best[p]], np.random.default_rng(s)) for s in seeds], ddof=1))
            print(f"{'standard error':22s}" + "".join(f"{v:10.3f}" for v in se))


if __name__ == "__main__":
    main()
