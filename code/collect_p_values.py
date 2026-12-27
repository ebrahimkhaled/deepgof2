"""collect_p_values.py -- the p-values of fixed_places.py on the data sets of the paper's tables in the folders that the report programs read.

Usage: python collect_p_values.py [--eval data/fixed/eval] [--out data/fixed/final] [--old data/final]
Writes <out>/scores/CF_<arm>_<no|y>/<pool>/F/rows_0.csv (file, T, B_ok, p_net) and the specifications spec_conf_no.json, spec_conf_y.json and
spec_parts2.json, which are those of the old store with these arms:
  N  networks and fixed places (the test)      L  the same with the leverage factor
  A  networks alone                            AL networks alone, leverage factor        A1 to A5  single networks (old store)
  G  fixed places alone                        H  nothing learned                        HF nothing learned, with the fixed places
  R  direct network (old store)                the tests from machine learning and the published tests (old store)
Checks that the networks alone have the p-values of the old store."""
import argparse, copy, glob, json, os
import numpy as np, pandas as pd

ARMS = {"N": "p_F", "L": "p_FL", "A": "p_N", "AL": "p_NL", "G": "p_G", "H": "p_H", "HF": "p_HF"}
PARTS = {"p2": ["p2"], "p3": ["p3"], "p5": ["p5_2", "p5_ord"], "PE": ["PE"]}
rd = lambda d: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(d + "/rows_*.csv"))], ignore_index=True).drop_duplicates("file")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--eval", default="data/fixed/eval"); ap.add_argument("--out", default="data/fixed/final"); ap.add_argument("--old", default="data/final"); a = ap.parse_args(); have = {}
    for how in ("no", "y"):
        for pool, parts in PARTS.items():
            fs = [f"{a.eval}/{how}/{p}.csv" for p in parts]
            if not all(os.path.exists(f) for f in fs):
                print(how, pool, "not ready"); continue
            D = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True); assert not D.file.duplicated().any(); m = rd(f"{a.old}/scores/CF_N_no/{pool}/meta"); m = m[m.fit_ok == 1]; miss = set(m.file) - set(D.file)
            print(how, pool, len(D), "of", len(m), "data sets, missing", len(miss)); x = D.merge(rd(f"{a.old}/scores/CF_N_{how}/{pool}/F")[["file", "p_net"]], on="file"); d = (x.p_N - x.p_net).abs()
            print("   networks alone, same p-value as in the old store:", round(float((d < 1e-9).mean()), 5), "largest difference", round(float(d.max()), 3))
            if miss:
                continue
            have.setdefault(how, []).append(pool)
            for arm, col in ARMS.items():
                if col in D and D[col].notna().any():
                    f = f"{a.out}/scores/CF_{arm}_{how}/{pool}/F"; os.makedirs(f, exist_ok=True); pd.DataFrame(dict(file=D.file, T=D["T"] if arm == "N" else np.nan, B_ok=199, p_net=D[col])).to_csv(f + "/rows_0.csv", index=False)
    for how in have:
        S = json.load(open(f"{a.old}/spec_conf_{how}.json", encoding="utf-8")); out = []
        for q in S:
            if q["pool"] not in have[how]:
                continue
            q = copy.deepcopy(q); old = q["arms"]; arms = {arm: f"{a.out}/scores/CF_{arm}_{how}/{q['pool']}/F" for arm in ARMS if os.path.isdir(f"{a.out}/scores/CF_{arm}_{how}/{q['pool']}/F")}
            arms.update({"A" + k[1]: v for k, v in old.items() if k in ("N1", "N2", "N3", "N4", "N5")}); arms.update({k: old[k] for k in ("R", "R1", "mmd", "skce", "c2st", "c2stl") if k in old}); q["arms"] = arms; q["ref"] = "N"
            q["pairs"] = [[x, y] for x, y in [("N", "L"), ("N", "A"), ("N", "G"), ("N", "H"), ("N", "HF"), ("HF", "H"), ("N", "R"), ("A", "R"), ("L", "AL"), ("N", "mmd"), ("N", "skce"), ("N", "c2st"), ("N", "c2stl")] + [("A", f"A{k}") for k in range(1, 6)] if x in arms and y in arms]; out.append(q)
        json.dump(out, open(f"{a.out}/spec_conf_{how}.json", "w", encoding="utf-8"), indent=1); print("spec_conf_" + how, [q["pool"] for q in out], list(out[0]["arms"]))


if __name__ == "__main__":
    main()
