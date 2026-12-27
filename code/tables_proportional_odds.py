"""Type I error rates of four tests of proportional odds by the size of the smallest response category.

Usage: python tables_proportional_odds.py [rows=<folder of proportional_odds_tests.R>] [valid=<folder of proportional_odds_ratio.R>] [p=<folder of the p-values>] [out=<folder>] [tex=<folder of the tables>]
Reads the rows of proportional_odds_tests.R (all ordinal data sets of the evaluation without misfit): the score test with the expected information
(the one of the paper), the same test with the observed information, the likelihood-ratio test against separate slopes and Brant's
test. The rows of proportional_odds_ratio.R add the likelihood-ratio test with no fitted probability below zero. Writes results/further/potests.csv (one row for each data set), potests_rates.csv, tables/bf_potests.tex and
tables/numbers_bf_potests.tex.
"""
import glob, os, sys
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/"); OUT = BASE + "/results/further"; TEX = BASE + "/paper/tables"
ROWS = dict(a.split("=", 1) for a in sys.argv[1:]).get("rows", "data/added/potests"); VALID = dict(a.split("=", 1) for a in sys.argv[1:]).get("valid", "data/added/valid"); PV = "../results/evaluation"
OPT = dict(a.split("=", 1) for a in sys.argv[1:]); PV = OPT.get("p", PV); OUT = OPT.get("out", OUT); TEX = OPT.get("tex", TEX)
NAME = dict(p2="basic", p3="broad", p5="held_out", PE="textbook"); TESTS = ["p_pretrained", "p_score", "p_observed", "p_ratio", "p_valid", "p_brant"]
GROUPS = [("fewer than 10", 0, 9, "Few"), ("10 to 19", 10, 19, "Ten"), ("20 to 49", 20, 49, "Twenty"), ("50 to 99", 50, 99, "Fifty"), ("100 or more", 100, 10**6, "Hundred"), ("all", 0, 10**6, "All")]
SHORT = dict(p_pretrained="Us", p_score="Score", p_observed="Observed", p_ratio="Ratio", p_valid="Valid", p_brant="Brant"); thou = lambda v: f"{v:,}".replace(",", "{,}")


def main():
    d = pd.concat([pd.read_csv(f"{ROWS}/{k}/rows.csv") for k in ("few", "rest0", "rest1", "rest2", "rest3")], ignore_index=True); d["pool"] = d.pool.map(NAME); assert not d.duplicated(["pool", "i"]).any()
    v = pd.concat([pd.read_csv(f"{PV}/p_values_{p}.csv.gz").assign(pool=p) for p in NAME.values()]); v = v[(v.K > 2) & (v.type == 0)].rename(columns={"set": "i"})
    d = d.merge(v[["pool", "i", "p_pretrained", "p_po", "p_brant"]].rename(columns={"p_brant": "stored_brant"}), on=["pool", "i"], how="left")
    assert len(d) == len(v) and (d.p_score - d.p_po).abs().max() < 1e-6                                   # the data sets and the score test of the paper
    off = (d.p_brant - d.stored_brant).abs() > 1e-6; print("Brant's test differs from the stored one in", int(off.sum()), "data sets, where a binary fit does not converge; the stored value is used"); assert off.sum() < 20
    d["p_brant"] = d.stored_brant
    w = pd.concat([pd.read_csv(f"{VALID}/{k}/rows.csv") for k in ("few0", "few1", "rest0", "rest1", "rest2", "rest3")], ignore_index=True); w["pool"] = w.pool.map(NAME)
    d = d.merge(w[["pool", "i", "p_valid", "p_free", "least", "sum"]], on=["pool", "i"], how="left"); d["negative"] = d.least < -1e-8
    assert d.p_valid.notna().all() and (d.p_free - d.p_ratio).abs().max() < 1e-3 and ((d.p_free <= .05) == (d.p_ratio <= .05)).all()                         # the same free maximum as in proportional_odds_tests.R
    print(len(d), "data sets; supremum of the likelihood found in", d.sup_ok.mean().round(5), "; observed information not positive definite in", int(d.p_observed.isna().sum()))
    rows, keep, M = [], [], {"PoNoInfo": thou(int(d.p_observed.isna().sum()))}
    for name, lo, hi, key in GROUPS:
        g = d[(d.smallest >= lo) & (d.smallest <= hi)]; line = [name, thou(len(g))]; M["Po" + key + "Sets"] = line[1]
        for t in TESTS:
            x = g[t].dropna() <= .05; se = np.sqrt(x.mean() * (1 - x.mean()) / len(x)); line.append(f"{x.mean():.3f}"); M["Po" + key + SHORT[t]] = line[-1]; M["Po" + key + SHORT[t] + "SE"] = f"{max(se, .0005):.3f}"
            keep.append(dict(smallest=name, test=t, sets=len(x), rate=round(x.mean(), 5), se=round(se, 5)))
        rows.append(" & ".join(line) + " \\\\"); M["Po" + key + "Negative"] = f"{100 * g.negative.mean():.0f}"; keep.append(dict(smallest=name, test="negative probability in the free fit", sets=len(g), rate=round(g.negative.mean(), 5)))
    rows.insert(-1, "\\midrule"); c = [np.corrcoef(g.p_score.rank(), g.p_brant.rank())[0, 1] for g in (d[(d.n == 100) & d.p_brant.notna()], d[(d.n == 800) & d.p_brant.notna()])]; print("rank correlation of score and Brant at n = 100 and 800:", np.round(c, 3))
    os.makedirs(OUT, exist_ok=True); d[["pool", "i", "n", "K", "p", "smallest", "p_score", "p_observed", "p_ratio", "p_valid", "p_brant", "sup_ok", "edge", "least", "sum"]].sort_values(["pool", "i"]).to_csv(OUT + "/potests.csv", index=False, float_format="%.6g", lineterminator="\n")
    pd.DataFrame(keep).to_csv(OUT + "/potests_rates.csv", index=False, lineterminator="\n")
    with open(TEX + "/bf_potests.tex", "w", encoding="utf-8", newline="\n") as h:
        h.write("\\begin{tabular}{lrcccccc}\n\\toprule\n& & & \\multicolumn{2}{c}{Score test} & \\multicolumn{2}{c}{Likelihood ratio} & \\\\ \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}\nSmallest category & Sets & \\ours{} & Expected & Observed & Free & Restricted & Brant \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    with open(TEX + "/numbers_bf_potests.tex", "w", encoding="utf-8", newline="\n") as h:
        h.write("% written by code/tables_proportional_odds.py -- do not edit by hand\n" + "".join(f"\\newcommand{{\\bf{k}}}{{{v}}}\n" for k, v in M.items()))
    print("\n".join(rows))


if __name__ == "__main__":
    main()
