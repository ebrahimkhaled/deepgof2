"""Type I error rates of the tests for ordinal models when the smallest response category holds few observations.

Usage: python tables_small_categories.py [p=<folder with p_values_<pool>.csv.gz>] [out=<folder>] [tex=<folder of the paper>]
Reads the counts written by category_counts.R (all ordinal data sets without misfit, made again from their seeds) and the stored p-values
of the evaluation. The score test for proportional odds, computed again with the counts, must agree with the stored one.
Writes results/further/smallest_category.csv (one row for each data set), smallest_category_rates.csv and tables/numbers_bf_small.tex.
"""
import glob, os, sys
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/"); ROWS = "data/added/counts/rows*"; PV = "../results/evaluation"
OPT = dict(a.split("=", 1) for a in sys.argv[1:]); PV = OPT.get("p", PV); OUT = OPT.get("out", BASE + "/results/further"); TEX = OPT.get("tex", BASE + "/paper")
POOLS = dict(p2="basic", p3="broad", p5="held_out", PE="textbook"); TESTS = dict(Po="p_po", Us="p_pretrained", Brant="p_brant", Lipsitz="p_lipsitz", Hlord="p_hlord", Yang="p_ygn"); LIMIT = 10


def rate(x):
    r = x.dropna() <= .05; return r.mean(), np.sqrt(r.mean() * (1 - r.mean()) / len(r)), len(r)


def main():
    parts = []
    for pool, name in POOLS.items():
        c = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{ROWS}/{pool}/c*.csv"))], ignore_index=True); assert c.i.is_unique
        v = pd.read_csv(f"{PV}/p_values_{name}.csv.gz"); v = v[(v.K > 2) & (v.type == 0)].rename(columns={"set": "i"}); m = v.merge(c[["i", "smallest", "counts", "p_po"]].rename(columns={"p_po": "again"}), on="i", how="left"); k = m.smallest.notna()
        assert k.all() and len(m) == len(c) and (m.p_po - m.again).abs().max() < 1e-6, pool                 # the same data sets
        parts.append(m.assign(pool=name))
    m = pd.concat(parts, ignore_index=True); share = (m.smallest / m.n).min(); few = m.smallest < LIMIT
    print(f"{len(m)} data sets, smallest share {share:.2f}, share under 5% in {(m.smallest / m.n < .05).sum()}; under {LIMIT} observations: {few.sum()}")
    one = m.counts[few].apply(lambda s: sum(int(x) < LIMIT for x in s.split("|")) == 1).mean(); print(f"only one such category: {one:.3f}")
    R, M = [], {"SmallSets": f"{few.sum():,}".replace(",", "{,}"), "SmallRestSets": f"{(~few).sum():,}".replace(",", "{,}"), "SmallOne": f"{100 * one:.0f}"}
    for key, g in (("Small", m[few]), ("SmallRest", m[~few])):
        for t, col in TESTS.items():
            r, se, n = rate(g[col]); R.append(dict(group="fewer than 10" if key == "Small" else "10 or more", test=t, sets=n, rate=round(r, 5), se=round(se, 5))); M[key + t], M[key + t + "SE"] = f"{r:.3f}", f"{se:.3f}"
    out = OUT; m[["pool", "i", "n", "K", "smallest", "counts"]].astype({"smallest": int}).to_csv(out + "/smallest_category.csv", index=False, lineterminator="\n")
    pd.DataFrame(R).to_csv(out + "/smallest_category_rates.csv", index=False, lineterminator="\n"); print(pd.DataFrame(R).to_string(index=False))
    with open(TEX + "/tables/numbers_bf_small.tex", "w", encoding="utf-8", newline="\n") as h:
        h.write("% written by code/tables_small_categories.py -- do not edit by hand\n" + "".join(f"\\newcommand{{\\bf{k}}}{{{v}}}\n" for k, v in M.items()))


if __name__ == "__main__":
    main()
