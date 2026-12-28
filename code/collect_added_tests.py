"""collect_added_tests.py -- the p-values of the added published tests in the folders and files that the report programs read.

Usage: python collect_added_tests.py [--root data/added] [--new data/fixed] [--old data]
Reads <root>/score/<pool>.csv (published_score_tests.py), <root>/globaltest/<sets|packs|sets_extra>/<pool>/*.csv (global_test_scaled.R) and <root>/kernel/<pool>.csv
(kernel_test.py). Writes under <root>/final

  rows/<pool>.csv           one row for each data set: file, i and
                            p_rst, p_rstc  RESET with the square, with the square and the cube of the linear predictor
                            p_het          unequal scale                 p_asy   asymmetric distribution (three or more categories)
                            p_imt          information matrix test, rank among the draws          p_osr   Osius and Rojek, rank among the draws
                            p_gtli         global test, interactions, scaled covariates           (binary models)
                            and, with the name ending in x, the other reference distribution (chi-squared or normal, or rank)
  rivals/o_<pool>/all.csv   the same for the four pools of the evaluation, with p_gtlir, the global test on raw covariates of the first evaluation
  ml/<pool>/mmd             the kernel test with the terms i = j
  spec_conf_no.json, spec_parts2.json      those of the first evaluation with these folders (the new ones first, so that p_gtli is the scaled version)
"""
import argparse
import copy
import glob
import json
import os

import numpy as np
import pandas as pd

SCORE = {"p_rst": "p_reset1", "p_rstc": "p_reset2", "p_het": "p_scale", "p_asy": "p_asym", "p_imt": "p_im_b", "p_osr": "p_or_b"}
OTHER = {"p_rstx": "p_reset1_b", "p_rstcx": "p_reset2_b", "p_hetx": "p_scale_b", "p_asyx": "p_asym_b", "p_imtx": "p_im", "p_osrx": "p_or"}
WHERE = {"RS": ["sets/RS"], "L1": ["sets/L1", "sets_extra/L1"], "L2": ["sets/L2", "sets_extra/L2"], "EX": ["sets/EX"], "conf1": ["packs/conf1"], "new1": ["packs/new1"],
         "p2": ["sets/p2"], "p3": ["sets/p3"], "p5": ["sets/p5_2", "sets/p5_ord"], "PE": ["sets/PE"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/added")
    ap.add_argument("--new", default="data/fixed")
    ap.add_argument("--old", default="data")
    a = ap.parse_args()
    out = a.root + "/final"
    os.makedirs(out + "/rows", exist_ok=True)
    ready = []
    for pool, folders in WHERE.items():
        names = [f.split("/")[1] + ("_more" if f.startswith("sets_extra") else "") for f in folders]
        files = [f"{a.root}/score/{n}.csv" for n in names]
        packs = [sorted(glob.glob(f"{a.new}/{f}/*.pack")) for f in folders]
        done = [glob.glob(f"{a.root}/globaltest/{f}/*.csv") for f in folders]
        if not all(os.path.exists(f) for f in files) or any(len(d) < len(p) for d, p in zip(done, packs) if not (pool == "p5" and p and "p5_ord" in p[0])):
            print(pool, "is not complete")
            continue
        D = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        assert not D["i"].duplicated().any()
        G = pd.concat([pd.read_csv(f) for d in done for f in d], ignore_index=True)
        assert not G["i"].duplicated().any() and set(G["i"]) == set(D.loc[D.K == 2, "i"]), "the binary data sets of the two programs differ"
        E = D[["file", "i", "n", "K", "p"]].copy()
        for new, col in {**SCORE, **OTHER}.items():
            E[new] = D[col]
        E = E.merge(G[["i", "p_gtlis"]].rename(columns={"p_gtlis": "p_gtli"}), on="i", how="left")
        E.to_csv(f"{out}/rows/{pool}.csv", index=False)
        ready.append(pool)
        print(f"{pool}: {len(E)} data sets, {int((E.K == 2).sum())} binary; without a value: " + ", ".join(f"{c[2:]} {int(E.loc[(E.K == 2) if c == 'p_gtli' else (E.K > 2) if c == 'p_asy' else (E.K > 1), c].isna().sum())}" for c in [*SCORE, "p_gtli"]))
        if pool in ("p2", "p3", "p5", "PE"):
            old = pd.concat([pd.read_csv(f) for f in glob.glob(f"{a.old}/final/scores/rivals/gt_{pool}/*.csv")]).drop_duplicates("file")
            E = E.merge(old[["file", "p_gtli"]].rename(columns={"p_gtli": "p_gtlir"}), on="file", how="left")
            os.makedirs(f"{out}/rivals/o_{pool}", exist_ok=True)
            E[["file", *SCORE, "p_gtli", "p_gtlir"]].to_csv(f"{out}/rivals/o_{pool}/all.csv", index=False)
    kernel = []
    for pool in ("p2", "p3", "p5", "PE"):
        files = [f"{a.root}/kernel/{f.split('/')[1]}.csv" for f in WHERE[pool]]
        if not all(os.path.exists(f) for f in files):
            print("kernel test", pool, "is not complete")
            continue
        M = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        old = pd.concat([pd.read_csv(f) for f in glob.glob(f"{a.old}/final/scores/ml/{pool}/mmd/rows_*.csv")]).drop_duplicates("file")
        x = M.merge(old, on="file")
        print(f"kernel test {pool}: {len(M)} data sets, {len(x)} in the old store; without i = j, correlation with the stored p-values {np.corrcoef(x.p_mmdu, x.p_net)[0, 1]:.4f}, "
              f"rates at 5% {(x.p_mmdu <= .05).mean():.4f} and {(x.p_net <= .05).mean():.4f}")
        os.makedirs(f"{out}/ml/{pool}/mmd", exist_ok=True)
        os.makedirs(f"{out}/ml/{pool}/mmdu", exist_ok=True)
        for v in ("mmdv", "mmdu"):
            M[["file", f"p_{v}"]].rename(columns={f"p_{v}": "p_net"}).to_csv(f"{out}/ml/{pool}/{'mmd' if v == 'mmdv' else 'mmdu'}/rows_0.csv", index=False)
        kernel.append(pool)
    for name in ("spec_conf_no", "spec_parts2"):
        spec = [copy.deepcopy(q) for q in json.load(open(f"{a.new}/final/{name}.json", encoding="utf-8")) if q["pool"] in ready]
        for q in spec:
            q["rivals"] = [f"{out}/rivals/o_{q['pool']}"] + q["rivals"]
            if "mmd" in q["arms"] and q["pool"] in kernel:
                q["arms"]["mmd"] = f"{out}/ml/{q['pool']}/mmd"
        json.dump(spec, open(f"{out}/{name}.json", "w", encoding="utf-8"), indent=1)
        for q in spec:
            json.dump([q], open(f"{out}/{name}_{q['pool']}.json", "w", encoding="utf-8"), indent=1)
        print(name, [q["pool"] for q in spec])


if __name__ == "__main__":
    main()
