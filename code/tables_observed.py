"""tables_observed.py -- p-values of all tests for the observed outcomes of the textbook data sets.

Usage: python tables_observed.py --main N [--scores scores] [--tex ../paper]
The pool RS holds 20 repeats of each data set with its real outcome: all rows in a new random order, or 800 random rows of a larger
set. Every p-value in the table is the median over the repeats. The published tests come from the stored sets (Hosmer-Lemeshow, le
Cessie, score test, Brant, Lipsitz, ordinal Hosmer-Lemeshow), from RS_main (projection test with raw residuals, GRP test), from pearson/RS (projection test), from gt/RS (global test), from gt/RS_stukel (stukel.py) and from published2/all/RS.csv (published_tests_added.R).
Writes <tex>/tables/bf_observed.tex, <tex>/tables/numbers_bf_observed.tex and results/further/observed.csv.
"""
import argparse, glob, os
import numpy as np
import pandas as pd

from data_files import list_pool, read_set
from tables_more import macros
from tables_main import table

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = "data"
OUT = {"horse_colic_surgery", "lowbwt", "lowbwt_bwt4"}                      # outside the range of the test, not among the 20 sets
BIN = [("hl", "HL"), ("lecessie", "\\shortstack{Sum\\\\sq.}"), ("mccg", "McCull."), ("stukel", "Stukel"), ("giviti", "GiViTI"), ("projp", "Proj."), ("proj", "Raw"), ("szp", "SZ"), ("sz", "\\shortstack{SZ\\\\raw}"), ("ygn", "Yang"), ("grp", "GRP"), ("bagoft", "BAGofT"), ("spark", "SPARK"), ("gtps", "Splines"), ("gtks", "Smooth."), ("gtli", "Inter.")]
ORD = [("po", "\\shortstack{PO\\\\score}"), ("brant", "Brant"), ("lipsitz", "Lipsitz"), ("hlord", "\\shortstack{Ord.\\\\HL}"), ("ygn", "Yang")]
MORE = [("rst", "RESET"), ("rstc", "Cube"), ("het", "Scale"), ("asy", "Asym."), ("imt", "IM"), ("osr", "OR")]         # added with --more, in a table of their own


HEAD2 = "\\shortstack{Deep\\\\GOF-2}"                                  # the name of the test in two lines, because the table is wide


def p3(x):
    """Three decimals; an even number of repeats can give a median that ends in 5, which is rounded up."""
    if x is None or not np.isfinite(x):
        return "--"
    return "$<$0.001" if x < 0.0005 else f"{np.floor(x * 1000 + 0.5 + 1e-9) / 1000:.3f}"


def rows_of(folder):
    d = pd.concat([pd.read_csv(f) for f in glob.glob(folder + "/rows_*.csv")], ignore_index=True)
    return d.drop_duplicates("file").set_index("file")["p_net"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=BASE + "/results/further"); ap.add_argument("--main", default="N"); ap.add_argument("--scores", default=D + "/final/scores"); ap.add_argument("--tex", default=BASE + "/paper"); ap.add_argument("--more", default="", help="csv of collect_added_tests.py: the added published tests")
    a = ap.parse_args()
    t = pd.read_csv(D + "/res_rs/TASKS_RS.csv").set_index("file")
    meta = [dict(file=os.path.basename(f), **{k[2:]: v for k, v in read_set(f, boot=False)["meta"].items() if k.startswith("p_")}) for f in list_pool(D + "/e/p2/RS")]
    d = t.join(pd.DataFrame(meta).set_index("file"))
    for folder, cols in ((D + "/e/p2/RS_main", ["proj", "grp"]), (D + "/pearson/RS", ["projp"]), (D + "/gt/RS", ["gtps", "gtks", "gtli"])):
        q = pd.concat([pd.read_csv(f) for f in glob.glob(folder + "/*.csv")], ignore_index=True).drop_duplicates("file").set_index("file")
        d = d.join(q[["p_" + c for c in cols]].rename(columns=lambda c: c[2:]))
    q = pd.read_csv(D + "/gt/RS_stukel/all.csv").set_index("file"); d["stukel"] = q["p_stukel"]                                   # stukel.py
    q = pd.read_csv(D + "/published2/all/RS.csv").set_index("file"); d = d.join(q[["p_" + c for c in ("szp", "sz", "spark", "giviti", "mccg", "bagoft")]].rename(columns=lambda c: c[2:]))          # published_tests_added.R
    d = d.join(pd.read_csv(D + "/discrete/all/RS.csv").set_index("file")["p_ygn"].rename("ygn"))                                 # published_test_discrete.R
    for v, folder in (("N", "rs_N/N"), ("L", "rs_L/L"), ("B", "rs_b/B"), ("A", "rs_A/A")):
        if os.path.isdir(f"{a.scores}/{folder}"):
            d["net_" + v] = rows_of(f"{a.scores}/{folder}")
    if a.more:
        q = pd.read_csv(a.more).set_index("file"); d["gtli"] = q["p_gtli"]; d = d.join(q[["p_" + c for c, _ in MORE]].rename(columns=lambda c: c[2:]))
    more = MORE if a.more else []; tests = list(dict.fromkeys(c for c, _ in BIN + ORD + more)); nets = [c for c in d if c.startswith("net_")]
    g = d.groupby(["set", "fam", "K", "p", "N", "n"], sort=False)
    m = g[nets + tests].median().reset_index(); m["repeats"] = g.size().to_numpy(); m["range_main"] = (g["net_" + a.main].max() - g["net_" + a.main].min()).to_numpy()
    os.makedirs(a.out, exist_ok=True); m.to_csv(a.out + "/observed.csv", index=False)
    m = m[~m["set"].isin(OUT)]; main = "net_" + a.main
    name = lambda s: ("\\scalebox{.72}[1]{\\texttt{%s}}" if len(s) > 19 else "\\texttt{%s}") % s.replace("_", "\\_")               # the longest name touched the next column
    body = []
    for fam, tt in (("bin", BIN), ("ord", ORD)):
        if fam == "ord":
            body += ["\\midrule", ["", "", "", HEAD2] + [h for _, h in ORD] + [""] * (len(BIN) - len(ORD)), "\\midrule"]
        for r in m[m.fam == fam].sort_values("set", key=lambda s: s.str.lower()).itertuples():
            body.append([name(r.set), str(r.n), str(r.p), p3(getattr(r, main))] + [p3(getattr(r, c)) for c, _ in tt] + [""] * (len(BIN) - len(tt)))
    table(a.tex + "/tables/bf_observed.tex", ["Data set", "$n$", "$p$", HEAD2] + [h for _, h in BIN], body, "lrrc" + "c" * len(BIN),
          "& " * (len(BIN) + 1) + "\\multicolumn{3}{c}{Global test} \\\\ \\cmidrule(lr){%d-%d}" % (len(BIN) + 2, len(BIN) + 4))                # the last three columns are the global test
    if more:
        rows = []
        for fam, tt in (("bin", "Binary"), ("ord", "Ordinal")):
            rows += (["\\midrule"] if rows else []) + [f"\\multicolumn{{{4 + len(more)}}}{{l}}{{\\emph{{{tt} models}}}} \\\\"] + [[name(r.set), str(r.n), str(r.p), p3(getattr(r, main))] + [p3(getattr(r, c)) for c, _ in more] for r in m[m.fam == fam].sort_values("set", key=lambda s: s.str.lower()).itertuples()]
        table(a.tex + "/tables/bf_observed_more.tex", ["Data set", "$n$", "$p$", "DeepGOF-2"] + [h for _, h in more], rows, "lrrc" + "c" * len(more))
    M, word = {}, ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"] + [str(k) for k in range(11, 21)]
    for fam, mac, tt in (("bin", "Bin", BIN + [t for t in more if t[0] != "asy"]), ("ord", "Ord", ORD + more)):
        q = m[m.fam == fam]; ours = q[main] <= .05; pub = q[[c for c, _ in tt]] <= .05
        M["Obs" + mac + "Sets"] = word[len(q)]; M["Obs" + mac + "Ours"] = word[int(ours.sum())]; M["Obs" + mac + "Any"] = word[int(pub.any(axis=1).sum())]
        M["Obs" + mac + "Both"] = word[int((ours & pub.any(axis=1)).sum())]; M["Obs" + mac + "OnlyOurs"] = word[int((ours & ~pub.any(axis=1)).sum())]; M["Obs" + mac + "All"] = word[int((ours & pub.all(axis=1)).sum())]; M["Obs" + mac + "OnlyPub"] = word[int((~ours & pub.any(axis=1)).sum())]; M["Obs" + mac + "MaxPub"] = word[int(pub.sum().max())]
        print(fam, "rejected by ours:", list(q.loc[ours, "set"]), "| by no published test among them:", list(q.loc[ours & ~pub.any(axis=1), "set"]), "| by a published test only:", list(q.loc[~ours & pub.any(axis=1), "set"]))
        for (c, h) in tt:
            print("   ", h, int((q[c] <= .05).sum()), "rejections, agrees with ours on", int(((q[c] <= .05) == ours).sum()), "of", len(q))
    w = m[m["set"] == "Womenlf_partic"].iloc[0]
    M.update(WomenN=str(int(w.n)), WomenP=str(int(w.p)), WomenPo=p3(w.po), WomenBrant=p3(w.brant), WomenHlord=p3(w.hlord), WomenLipsitz=p3(w.lipsitz), WomenOurs=p3(w[main]), ObsRepeats=str(int(m.repeats.max())))
    M.update({f"Women{k}P": ("$p < 0.001$" if w[c] < 0.0005 else f"$p = {p3(w[c])}$") for k, c in (("Po", "po"), ("Brant", "brant"), ("Hlord", "hlord"), ("Lipsitz", "lipsitz"), ("Ours", main))})
    macros(a, "observed", M)
    print(m.drop(columns=["N", "repeats"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
