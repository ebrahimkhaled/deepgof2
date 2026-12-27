"""collect_p_values_small.py -- the p-values of the smaller studies of the paper in the folders and files that their report programs read.

Usage: python collect_p_values_small.py [hard] [real] [observed] [designs]
  hard      data sets without misfit that are hard for the test:  scores/null_<N|A|L>/<a|b|c>_<p2|p3>/{meta,F}
  real      subsamples of real data with a known missing term:    scores/known_misfit/<L1|L2>_<N|A|L>
  observed  observed responses of the textbook data sets:         scores/rs_N/N, scores/rs_L/L, scores/rs_A/A
  designs   designs of other authors:                             external_net.csv (cell, set, p_net and the versions)
All under data/fixed/final. The networks alone must have the p-values of the old store (hard, real, observed)."""
import glob, os, sys
import numpy as np, pandas as pd

O = "data/fixed/final"; E = "data/fixed/eval"; OLD = "scores"; VER = {"N": "p_F", "A": "p_N", "L": "p_FL", "H": "p_H", "HF": "p_HF"}; what = sys.argv[1:] or ["hard", "real", "observed", "designs"]
rd = lambda d: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(d + "/rows_*.csv"))], ignore_index=True).drop_duplicates("file")


def put(D, folder, col):
    os.makedirs(folder, exist_ok=True); pd.DataFrame(dict(file=D.file, T=np.nan, B_ok=199, p_net=D[col])).to_csv(folder + "/rows_0.csv", index=False)


def same(D, old, name):
    x = D.merge(rd(old)[["file", "p_net"]], on="file"); d = (x.p_N - x.p_net).abs(); print(f"{name}: {len(D)} data sets, {len(x)} in the old store, equal {float((d < 1e-9).mean()):.4f}, largest difference {float(d.max()):.3f}")


if "hard" in what:
    for w in "abc":
        for q in ("p2", "p3"):
            D = pd.read_csv(f"{E}/hard/null_{w}_{q}.csv"); same(D, f"{OLD}/null_N/{w}_{q}/F", f"hard {w} {q}"); m = rd(f"{OLD}/null_N/{w}_{q}/meta")
            for v, c in VER.items():
                put(D, f"{O}/scores/null_{v}/{w}_{q}/F", c); os.makedirs(f"{O}/scores/null_{v}/{w}_{q}/meta", exist_ok=True); m.to_csv(f"{O}/scores/null_{v}/{w}_{q}/meta/rows_0.csv", index=False)
if "real" in what:
    for p in ("L1", "L2"):
        D = pd.concat([pd.read_csv(f) for f in (f"{E}/no/{p}.csv", f"{E}/no/{p}_more.csv") if os.path.exists(f)], ignore_index=True); assert not D.file.duplicated().any(); same(D, f"{OLD}/known_misfit/{p}_N/N", "real " + p)
        for v, c in VER.items():
            put(D, f"{O}/scores/known_misfit/{p}_{v}", c)
if "observed" in what:
    D = pd.read_csv(f"{E}/no/RS.csv"); same(D, f"{OLD}/rs_N/N", "observed")
    for v, c in VER.items():
        put(D, f"{O}/scores/rs_{v}/{v}", c)
if "designs" in what:
    D = pd.read_csv(f"{E}/no/EX.csv"); i = D.file.str.extract(r"d(\d+)")[0].astype(int); D["cell"], D["set"] = i // 10000, i % 10000; assert not D.duplicated(["cell", "set"]).any()
    R = pd.concat([pd.read_csv(f, usecols=["cell", "set", "fp_y", "fp_x", "p_net", "fit_ok"]) for f in glob.glob("data/external/rows/c*.csv")], ignore_index=True); R = R[R.fit_ok == 1]; x = R.merge(D, on=["cell", "set"], how="outer", suffixes=("", "_n"), indicator=True)
    b = x[x._merge == "both"]; print("designs:", len(D), "of", len(R), "| in both", len(b), "| same responses", float((b.fp_y == b.fp_y_n).mean()), "| same covariates", float(((b.fp_x - b.fp_x_n).abs() < 1e-6).mean()), "| correlation of the networks' p-values with the stored ones (other draws)", round(float(np.corrcoef(b.p_net, b.p_N)[0, 1]), 4), "| rates at 5%", round(float((b.p_net <= .05).mean()), 4), round(float((b.p_N <= .05).mean()), 4), round(float((b.p_F <= .05).mean()), 4))
    D.rename(columns={"p_F": "p_net", "p_N": "p_alone", "p_FL": "p_lev", "p_G": "p_fixed", "p_HF": "p_hand"})[["cell", "set", "fp_y", "fp_x", "p_net", "p_alone", "p_lev", "p_fixed", "p_hand"]].to_csv(O + "/external_net.csv", index=False)
if "parts" in what:                                                         # the ablation of the paper on every second data set, with the versions that hold fixed places
    import copy, json
    S = json.load(open("data/final/spec_parts2.json", encoding="utf-8"))
    for q in S:
        for arm, v in (("fixed", "G"), ("handf", "HF"), ("nets", "A"), ("dg", "N")):
            q["arms"][arm] = f"{O}/scores/CF_{v}_no/{q['pool']}/F"
        for k in [k for k in q["arms"] if k.startswith("no_")]:             # the hidden types have a program of their own (tables_hidden_types.py)
            del q["arms"][k]
    json.dump(S, open(O + "/spec_parts2.json", "w", encoding="utf-8"), indent=1); print("spec_parts2", [q["pool"] for q in S], list(S[0]["arms"]))
