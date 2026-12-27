"""tables_fixed_places.py -- number macros on the choice and the confirmation of the fixed places (online appendix).
Usage: python tables_fixed_places.py --tex FOLDER     reads results/fixed_places/{development,confirmation,confirmation_level,confirmation point 2}.csv
Further numbers: the version in which nothing is learned, with the fixed places, on the designs of other authors (ext_hand, made by other_designs.py
--net external_hand.csv), the leverage factor and the networks alone on data sets with zero slopes and more than .06 parameters for an observation,
and the share of the held-out pool that has no fit."""
import argparse, re
import pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--tex", required=True); a = ap.parse_args(); R = "../results/fixed_places/"; f3 = lambda v: f"{v + 1e-9:.3f}"; num = lambda v: f"{int(v):,}".replace(",", "{,}")
D, C, L, P = (pd.read_csv(R + f) for f in ("development.csv", "confirmation.csv", "confirmation_level.csv", "confirmation point 2.csv")); g = lambda T, w, t: T[(T.what == w) & (T.test == t)].iloc[0]
new = pd.read_csv("data/fixed/fx/new1.csv", usecols=["file"]).file.nunique(); fam = L.columns[0]
sets = L.set_index(list(L.columns[:2])).sets if "sets" in L else L.sets; rate = (L.F * L.sets).sum() / L.sets.sum()
M = dict(FixDevSets=num(new), FixDevTrained=f3(g(D, "trained", "p_F").value), FixDevTrainedAlone=f3(g(D, "trained", "p_N").value), FixDevStrong=f3(g(D, "strong", "p_F").value), FixDevStrongAlone=f3(g(D, "strong", "p_N").value),
         FixConfNulls=num(L.sets.sum()), FixConfLevMin=f3(L.F.min()), FixConfLevMax=f3(L.F.max()), FixConfLev=f3(rate), FixConfSets=num(24768), FixConfTrained=f3(g(P, "trained", "p_F").value), FixConfTrainedAlone=f3(g(P, "trained", "p_N").value), FixConfLoss=f3(-g(P, "trained", "p_F").change), FixConfLossSE=f3(g(P, "trained", "p_F").se),
         FixConfStrong=f3(g(C, "strong", "p_F").value), FixConfStrongAlone=f3(g(C, "strong", "p_N").value), FixConfStrongSE=f3(g(C, "strong", "p_F").se))
F = "data/fixed/final/"; x = dict(re.findall(r"\\bf(\w+)\}\{([^}]*)\}", open(F + "ext_hand/tables/numbers_bf_external.tex", encoding="utf-8").read())); M["FixExtHandBin"], M["FixExtHandOrd"] = x["ExtTypeAll"], x["ExtPowFagNet"]
for v, nm in (("L", "Lev"), ("A", "Alone")):
    H = pd.concat([pd.read_csv(F + f"scores/null_{v}/a_{q}/meta/rows_0.csv").query("fit_ok == 1")[["file", "n", "K", "p"]].merge(pd.read_csv(F + f"scores/null_{v}/a_{q}/F/rows_0.csv")[["file", "p_net"]], on="file") for q in ("p2", "p3")])
    H = H[(H.p + H.K - 1) / H.n > .06]; M["FixHardBoth" + nm] = f3((H.p_net <= .05).mean()); print(nm, len(H), "sets")
M["FixFirstLoss"], M["FixFirstLossSE"] = f3(-g(C, "trained", "p_F").change), f3(g(C, "trained", "p_F").se)      # condition 2 on the first sample
q = pd.read_csv(R + "confirm/POOLS.csv").set_index("pool").loc["p5"]; M["HeldFailed"] = f"{100 * (1 - q.fitted / q.made):.1f}"
open(a.tex + "/tables/numbers_bf_fixed.tex", "w", encoding="utf-8", newline="\n").write("% written by code/tables_fixed_places.py -- do not edit by hand\n" + "".join(f"\\newcommand{{\\bf{k}}}{{{v}}}\n" for k, v in M.items())); print(M)
