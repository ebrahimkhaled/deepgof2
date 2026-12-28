"""known_misfit_fixed.py -- rates of the test with the fixed places on the real data sets with a known missing term.

Usage: python known_misfit_fixed.py [--out ../results/fixed_places/real]
Takes the p-values of all other tests from results/known_misfit/ROWS_L1.csv and ROWS_L2.csv and those of the test from data/fixed/final/scores/known_misfit
(N networks and fixed places, A networks alone, L with the leverage factor, H nothing learned, HF nothing learned and fixed places); writes RATES_known.csv and MEANS_known.csv as known_misfit_report.py does.
Check: with the p-values of the old store the two files must come out as they are in results/known_misfit."""
import argparse, os, shutil
import numpy as np, pandas as pd
import known_misfit_report as K

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="../results/fixed_places/real"); ap.add_argument("--more", default="", help="folder with L1.csv and L2.csv of collect_added_tests.py: the added published tests"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); IN = "../results/known_misfit/"; S = "data/fixed/final/scores/known_misfit/"
sets = pd.read_csv(IN + "SETS_known.csv", keep_default_na=False, na_values=["NA"]); sets["corrected_adequate"] = sets.corrected_adequate.map({"TRUE": True, "FALSE": False, True: True, False: False})
D = {p: pd.read_csv(f"{IN}ROWS_{p}.csv", low_memory=False) for p in ("L1", "L2")}; old = K.rates(D, {"N": 0, "L": 0}); ref = pd.read_csv(IN + "RATES_known.csv"); x = old.merge(ref, on=["pool", "set", "n", "method"], suffixes=("", "_r")); print("old rates again:", len(x), "of", len(ref), "cells, largest difference", float((x.rate - x.rate_r).abs().max()))
for p, d in D.items():
    for v in ("N", "A", "L", "H", "HF"):
        q = pd.read_csv(f"{S}{p}_{v}/rows_0.csv")[["file", "p_net"]].rename(columns={"p_net": "new"}); m = d[["file"]].merge(q, on="file", how="left").new; assert (m.notna() | (d.fit_ok != 1) | (d.full == 1)).all(), int((m.isna() & (d.fit_ok == 1) & (d.full == 0)).sum()); d["p_" + v] = m.to_numpy()
if a.more:
    for p, d in D.items():
        q = pd.read_csv(f"{a.more}/{p}.csv"); m = d[["file"]].merge(q, on="file", how="left"); assert len(m) == len(d) and (m.p_rst.notna() | (d.fit_ok != 1)).mean() > .95; d["p_gtlir"] = d.p_gtli
        for c in ("p_gtli", "p_rst", "p_rstc", "p_het", "p_asy", "p_imt", "p_osr"):
            d[c] = m[c].to_numpy()
R = K.rates(D, {"N": 0, "L": 0, "A": 0, "H": 0, "HF": 0}); M = K.means(R, sets); R.to_csv(a.out + "/RATES_known.csv", index=False, float_format="%.5f"); M.to_csv(a.out + "/MEANS_known.csv", index=False, float_format="%.5f"); shutil.copy(IN + "SETS_known.csv", a.out)
for b in (K.DETECT, K.ALARM):
    q = M[(M.block == b) & (M.n.astype(str) == "all")]; print(b); print(q.pivot_table(index="method", columns="group", values="rate", sort=False).round(3).T[["N", "A", "L", "H", "HF"] + [c for c in ("projp", "proj", "po", "ygn", "term") if c in set(q.method)]].to_string())
