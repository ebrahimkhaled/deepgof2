"""published_tests_added.py -- collects the p-values of published_tests_added.R, checks them and adds them to the evaluation.

Usage: python published_tests_added.py ROWS_DIR [--add]
ROWS_DIR holds quick/<pool> and bagoft/<pool> with csv files. Checks, for every pool: no data set twice, the fingerprints of the stored
data sets, the number of fitted sets without a p-value. Writes
  final/scores/rivals/pub2_<pool>/all.csv and bagoft_<pool>/all.csv   pools p2, p3, p5, PE (read by report.py)
  published2/all/<pool>.csv                                          RS, L1, L2, EX, with every version of the tests
--add puts the two folders of every pool into the specs of the evaluation (the old specs stay as *_before_pub2.json).
A saturated model (no more covariate patterns than parameters) gets p = 1 from the tests that use one fit: there is nothing to test.
"""
import argparse, glob, json, os, shutil
import numpy as np
import pandas as pd

D = "data"; F = D + "/final"; R = F + "/scores/rivals"; OUT = D + "/published2/all"
KEEP = ["p_szp", "p_sz", "p_spark", "p_giviti", "p_mccg"]; ONEFIT = ["p_szp", "p_sz", "p_giviti", "p_mccg"]


def get(folder, pattern="*.csv"):
    fs = sorted(glob.glob(f"{folder}/{pattern}")); return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None


def stored(pool):
    """Fingerprints of the data sets as the earlier runs saw them."""
    if pool == "EX":
        d = get(D + "/external/rows"); d["i"] = 10000 * d.cell + d.set; return d[["i", "fp_y", "fp_x", "fit_ok"]]
    d = get(f"{D}/pearson_vm/p5" if pool == "p5" else f"{D}/pearson/{pool}"); d["i"] = d.file.str[1:9].astype(int); return d[["i", "fp_y", "fp_x", "fit_ok"]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("rows"); ap.add_argument("--add", action="store_true"); a = ap.parse_args(); bad = 0; os.makedirs(OUT, exist_ok=True)
    for pool in ("p2", "p3", "p5", "PE", "RS", "L1", "L2", "EX"):
        old = stored(pool); sat = None
        if pool in ("p2", "p3", "p5", "PE"):
            s = get(f"{R}/stukel_{pool}"); sat = set(s[s.saturated == 1].file)
        both = []
        for what in ("quick", "bagoft"):
            d = get(f"{a.rows}/{what}/{pool}")
            if d is None:
                continue
            m = d.merge(old, on="i", how="left", suffixes=("", "_s")); tests = [c for c in d if c.startswith("p_")]; fit = d.fit_ok == 1
            if pool in ("L1", "L2"):                      # the earlier runs wrote no row when the model could not be fitted
                m = m[(m.fit_ok == 1) | m.fp_y_s.notna()]
            twice, new, fy, fx, ft = int(d.i.duplicated().sum()), int(m.fp_y_s.isna().sum()), int((m.fp_y != m.fp_y_s).sum()), float(((m.fp_x - m.fp_x_s).abs() / (1 + m.fp_x_s.abs())).max()), int((m.fit_ok != m.fit_ok_s).sum())
            gone = {c[2:]: int(d.loc[fit, c].isna().sum()) for c in tests}; bad += twice + new + fy + ft + (fx > 1e-9)
            print(f"{pool} {what}: {len(d)} data sets, {int(fit.sum())} fitted; twice {twice}, unknown {new}, fp_y differs {fy}, fp_x at most {fx:.0e}, fit differs {ft}; fitted but without p-value {({k: v for k, v in gone.items() if v} or 0)}")
            if what == "quick" and sat:
                k = d.file.isin(sat); print(f"   saturated {int(k.sum())}; p-values there before they are set to one: " + ", ".join(f"{c[2:]} {d.loc[k, c].min():.3g} to {d.loc[k, c].max():.3g}" for c in ONEFIT)); d.loc[k, ONEFIT] = 1.0
            if sat is not None:
                o = f"{R}/{'pub2' if what == 'quick' else 'bagoft'}_{pool}"; os.makedirs(o, exist_ok=True); d.loc[fit, ["file"] + (KEEP if what == "quick" else ["p_bagoft"])].to_csv(o + "/all.csv", index=False, lineterminator="\n")
            both.append(d[["i", "file", "n", "p", "fit_ok"] + tests].set_index(["i", "file", "n", "p", "fit_ok"]))
        if both:
            z = pd.concat(both, axis=1).reset_index().sort_values("i"); z = z if "p_bagoft" in z else z.assign(p_bagoft=np.nan)          # BAGofT not run yet
            z.to_csv(f"{OUT}/{pool}.csv", index=False, lineterminator="\n")
    if bad:
        raise SystemExit("the data sets are not the stored ones")
    if a.add:
        for f in ("spec_conf_no.json", "spec_conf_y.json", "spec_parts2.json"):
            q = json.load(open(f"{F}/{f}")); b = f"{F}/{f}".replace(".json", "_before_pub2.json")
            if not os.path.exists(b):
                shutil.copy(f"{F}/{f}", b)
            for x in q:
                for k in ("pub2", "bagoft"):
                    o = f"{R}/{k}_{x['pool']}"
                    if os.path.isdir(o) and o not in x["rivals"]:
                        x["rivals"].append(o)
            json.dump(q, open(f"{F}/{f}", "w"), indent=1); print(f, [(x["pool"], len(x["rivals"])) for x in q])


if __name__ == "__main__":
    main()
