"""From a rejection to the type of the misfit, and what the test does when a covariate was left out.

Usage: python tables_misfit_types.py [rows=<folder of misfit_types.R>] [left=<folder of omitted_covariate.R>]
Reads the rows of misfit_types.R (textbook data sets with a misfit that the test rejects: the covariate and the pair that the package
names, and the p-values of one score test for each type of misfit there) and the summary of omitted_covariate.R. The type with the smallest
p-value is the guess. Writes results/further/types.csv (counts), types_rows.csv (one row for each data set), leftout.csv,
tables/bf_kindfound.tex and tables/numbers_bf_types.tex.
"""
import glob, os, shutil, sys
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/"); OUT = BASE + "/results/further"; TEX = BASE + "/paper/tables"
opt = dict(a.split("=", 1) for a in sys.argv[1:]); ROWS = opt.get("rows", "data/added/types"); LEFT = opt.get("left", "data/added/leftout"); OUT = opt.get("out", OUT); TEX = opt.get("tex", TEX)
TERMS = ["curve", "product", "slopes", "scale", "link"]; RIGHT = {1: "curve", 2: "product", 3: "link", 4: "slopes", 5: "scale"}
NAMES = {1: "Smooth", 2: "Interaction", 4: "Non-proportional", 5: "Scale", 3: "Link", 6: "Mixture"}; KEY = {1: "Smooth", 2: "Inter", 3: "Link", 4: "Npo", 5: "Scale", 6: "Mix"}
f2 = lambda v: f"{v:.2f}"; f3 = lambda v: f"{v:.3f}"; thou = lambda v: f"{v:,}".replace(",", "{,}")


def main():
    L = pd.read_csv(ROWS + "/list.csv"); r = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(ROWS + "/rows/c*.csv"))], ignore_index=True)
    assert r.i.is_unique; d = L.merge(r.drop(columns=["n", "K", "p"]), on="i", how="left"); lost = d.named.isna().sum(); print(len(L), "data sets,", lost, "without a result"); d = d[d.named.notna()]
    for k, c in (("s_single", "covariate"), ("s_pair", "pair")):                                             # shares of the evidence at single covariates and at pairs
        d[k] = d.kinds.str.extract(rf"(?:^|\|){c}=([0-9.e-]+)")[0].astype(float)
    lp = d[["lp_" + t for t in TERMS]].to_numpy(float); d["guess"] = np.array(TERMS)[np.argmin(np.where(np.isnan(lp), 9.0, lp), 1)]; d["fam"] = np.where(d.K == 2, "Bin", "Ord")
    one = d[d.type.isin([1, 4, 5]) & (d.p >= 2)]; print("the named covariate is the first one of the stored ranking:", f3(((one.named == one.car1) == (one.r_net == 1)).mean()), " p-value of the package at most .05:", f3((d.p_now <= .05).mean()))
    M, body, keep = {"TypeSets": thou(len(d))}, [], []
    for t in (1, 2, 4, 5, 3, 6):
        line = [NAMES[t]]
        for fam, cols in (("Bin", ["curve", "product", "scale", "link"]), ("Ord", TERMS)):
            q = d[(d.type == t) & (d.fam == fam)]
            if not len(q):
                line += ["--"] * (1 + len(cols)); continue
            s = q.guess.value_counts(normalize=True).reindex(TERMS).fillna(0); keep.append(dict(type=NAMES[t], model=fam, sets=len(q), **s.round(5)))
            line += [thou(len(q))] + [("\\textbf{%s}" % f2(s[c])) if RIGHT.get(t) == c else f2(s[c]) for c in cols]
            if t in RIGHT:
                M[f"Type{fam}{KEY[t]}"], M[f"Type{fam}{KEY[t]}SE"] = f2(s[RIGHT[t]]), f3(np.sqrt(s[RIGHT[t]] * (1 - s[RIGHT[t]]) / len(q)))
        body.append(" & ".join(line) + " \\\\")
    sm = d[d.type == 1]
    for fam in ("Bin", "Ord"):
        q = sm[sm.fam == fam]; M["TypePairs" + fam] = f2((q.s_pair > q.s_single).mean())
        q = d[(d.fam == fam) & d.type.isin([1, 2, 4] if fam == "Ord" else [1, 2])]; hit = q.guess == q.type.map(RIGHT); M["TypeAll" + fam] = f2(hit.mean()); M["TypeAllSE" + fam] = f3(hit.std() / np.sqrt(len(q)))
    v = [float(M[k]) for k in ("TypeBinSmooth", "TypeOrdSmooth", "TypeBinInter", "TypeOrdInter", "TypeOrdNpo")]; M["TypeMin"], M["TypeMax"] = f2(min(v)), f2(max(v))
    v = [float(M[k]) for k in ("TypeBinScale", "TypeOrdScale", "TypeBinLink", "TypeOrdLink")]; M["TypeHardMin"], M["TypeHardMax"] = f2(min(v)), f2(max(v))
    os.makedirs(OUT, exist_ok=True); pd.DataFrame(keep).to_csv(OUT + "/types.csv", index=False, lineterminator="\n")
    d[["i", "n", "K", "p", "type", "sub", "car1", "car2", "named", "pair1", "pair2", "guess"] + ["lp_" + t for t in TERMS]].round(4).to_csv(OUT + "/types_rows.csv", index=False, lineterminator="\n")
    with open(TEX + "/bf_kindfound.tex", "w", encoding="utf-8", newline="\n") as h:
        h.write("\\begin{tabular}{lrccccrccccc}\n\\toprule\n& \\multicolumn{5}{c}{Binary} & \\multicolumn{6}{c}{Ordinal} \\\\ \\cmidrule(lr){2-6} \\cmidrule(lr){7-12}\n"
                "Misfit & Sets & Curve & Product & Scale & Link & Sets & Curve & Product & Slopes & Scale & Link \\\\\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
    if os.path.exists(LEFT + "/leftout.csv"):
        g = pd.read_csv(LEFT + "/leftout.csv"); shutil.copyfile(LEFT + "/leftout.csv", OUT + "/leftout.csv"); M["LeftSets"] = thou(int(g.sets.min())); assert g.sets.nunique() == 1
        for x in g.itertuples():
            M["Left" + x.kind.capitalize() + ("Bin" if x.K == 2 else "Ord")] = f"{np.floor(1000 * x.rate + .5 + 1e-9) / 1000:.3f}"      # 0.0465 is 0.047
        M["LeftSEMax"], M["LeftKnownMin"] = f3(g.se.max()), f3(np.floor(1000 * g.rate_w.min()) / 1000)
    with open(TEX + "/numbers_bf_types.tex", "w", encoding="utf-8", newline="\n") as h:
        h.write("% written by code/tables_misfit_types.py -- do not edit by hand\n" + "".join(f"\\newcommand{{\\bf{k}}}{{{v}}}\n" for k, v in M.items()))
    print("\n".join(body)); print("\n".join(f"{k} = {v}" for k, v in M.items()))


if __name__ == "__main__":
    main()
