"""published_test_discrete.py -- lists for published_test_discrete.R (test of Yang, Genest and Neslehova 2026) and the check of its p-values.

Usage: python published_test_discrete.py lists  OUT_DIR              writes disc_<pool>.csv (i, n, K) for every pool of the paper
       python published_test_discrete.py gather ROWS_DIR [--add]     checks the rows and stores them where the tables read them
Pools: p2, p3, p5, PE (evaluation), RS (textbook data with the observed responses), L1, L2 (known misfits), EX (other authors).
gather checks, for every pool: no data set twice, none missing, the fingerprints of the stored data sets, fitted sets without a
p-value. It writes final/scores/rivals/ygn_<pool>/all.csv (p2, p3, p5, PE) and discrete/all/<pool>.csv (RS, L1, L2, EX); --add puts
the folders of the four pools into the specs of the evaluation (the old specs stay as *_before_ygn.json).
A saturated binary model (no more covariate patterns than parameters) gets p = 1, as for the other tests: there is nothing to test.
"""
import argparse, glob, json, os, shutil
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = "data"; F = D + "/final"; R = F + "/scores/rivals"; OUT = D + "/discrete/all"
MAIN = ("p2", "p3", "p5", "PE")


def get(folder, pattern="*.csv", **k):
    fs = sorted(glob.glob(f"{folder}/{pattern}")); return pd.concat([pd.read_csv(f, **k) for f in fs], ignore_index=True) if fs else None


def number(d):
    return d.file.str[1:9].astype(int)


def wanted(pool):
    """i, n, K of the data sets of a pool, those that the tables use."""
    if pool in MAIN:
        m = get(f"{F}/scores/CF_N_no/{pool}/meta", "rows_*.csv", usecols=["file", "n", "K", "fit_ok"]).drop_duplicates("file"); m = m[m.fit_ok == 1]; m["i"] = number(m)
    elif pool == "RS":
        m = pd.read_csv(D + "/res_rs/TASKS_RS.csv")
        if "i" not in m:
            m["i"] = number(m)
    elif pool == "EX":
        c = pd.read_csv(D + "/external/cells.csv"); m = pd.concat([pd.DataFrame(dict(i=10000 * r.cell + np.arange(1, r.sets + 1), n=r.n, K=r.K)) for r in c.itertuples()])
    else:                                                      # the tests that were added last ran on the binary subsamples marked slow; ordinal: all
        m = pd.read_csv(f"{BASE}/results/known_misfit/TASKS_{pool}.csv"); m = m[(m.slow == 1) | ((m.K > 2) & (m.full == 0))]
    return m[["i", "n", "K"]].astype(int).drop_duplicates("i").sort_values("i").reset_index(drop=True)


def stored(pool):
    """Fingerprints of the data sets as the earlier runs saw them, for binary and ordinal models."""
    if pool == "EX":
        d = get(D + "/external/rows"); d["i"] = 10000 * d.cell + d.set
    elif pool in ("L1", "L2"):
        d = pd.read_csv(f"{BASE}/results/known_misfit/ROWS_{pool}.csv")
    elif pool == "RS":
        d = get(f"{D}/pearson/RS"); d["i"] = number(d)
    else:
        d = get(f"{D}/pearson_vm/p5" if pool == "p5" else f"{D}/pearson/{pool}"); d["i"] = number(d)              # binary; ordinal sets are recognized by p_po
    return d[["i", "fp_y", "fp_x", "fit_ok"]].drop_duplicates("i")


def lists(out):
    os.makedirs(out, exist_ok=True)
    for pool in MAIN + ("RS", "L1", "L2", "EX"):
        m = wanted(pool); m.to_csv(f"{out}/disc_{pool}.csv", index=False, lineterminator="\n"); print(pool, len(m), "data sets, binary", int((m.K == 2).sum()), "ordinal", int((m.K > 2).sum()))
    for f in ("TASKS_L1.csv", "TASKS_L2.csv", "sets_known.rds"):
        shutil.copyfile(f"{D}/published2/lists/{f}", f"{out}/{f}")


def gather(rows, add):
    os.makedirs(OUT, exist_ok=True); bad = 0
    for pool in MAIN + ("RS", "L1", "L2", "EX"):
        parts = [get(f) for f in sorted(glob.glob(f"{rows}/{pool}")) + sorted(glob.glob(f"{rows}/{pool}_*")) if os.path.isdir(f)]; parts = [p for p in parts if p is not None]
        if not parts:
            print(pool, "no rows"); continue
        d = pd.concat(parts, ignore_index=True); w = wanted(pool); old = stored(pool); m = d.merge(old, on="i", how="left", suffixes=("", "_s")); k = m.fp_y_s.notna(); fit = d.fit_ok == 1
        twice, miss, extra = int(d.i.duplicated().sum()), len(set(w.i) - set(d.i)), len(set(d.i) - set(w.i)); fy = int((m.fp_y[k] != m.fp_y_s[k]).sum()); fx = float(((m.fp_x - m.fp_x_s).abs() / (1 + m.fp_x_s.abs()))[k].max()) if k.any() else 0.0
        ft = int((m.fit_ok != m.fit_ok_s)[k].sum()); gone = int(d.loc[fit, "p_ygn"].isna().sum()); bad += twice + miss + extra + fy + (fx > 1e-9)
        print(f"{pool}: {len(d)} data sets ({int((d.K > 2).sum())} ordinal), fitted {int(fit.sum())}; twice {twice}, missing {miss}, not asked {extra}; compared {int(k.sum())}: fp_y differs {fy}, fp_x at most {fx:.0e}, fit differs {ft}; without p-value {gone}; seconds {d.sec_ygn.sum():.0f}")
        if pool in MAIN:
            q = get(f"{F}/scores/CF_N_no/{pool}/meta", "rows_*.csv", usecols=["file", "K", "fit_ok", "p_po"]).drop_duplicates("file"); q = q[(q.K > 2) & (q.fit_ok == 1)].merge(d[["file", "p_po", "fit_ok"]], on="file", how="left", suffixes=("_s", ""))
            e = (q.p_po - q.p_po_s).abs(); off = int((e > 1e-6).sum()) + int((q.p_po.isna() != q.p_po_s.isna()).sum()); bad += off; print(f"   ordinal: score test compared on {int(e.notna().sum())} of {len(q)}, largest difference {e.max():.1e}, {off} differ")
            s = get(f"{R}/stukel_{pool}"); sat = d.file.isin(set(s[s.saturated == 1].file)); print(f"   saturated binary {int(sat.sum())}"); d.loc[sat, "p_ygn"] = 1.0
            o = f"{R}/ygn_{pool}"; os.makedirs(o, exist_ok=True); d.loc[fit, ["file", "p_ygn"]].to_csv(o + "/all.csv", index=False, lineterminator="\n")
        else:
            d.sort_values("i").to_csv(f"{OUT}/{pool}.csv", index=False, lineterminator="\n")
    if bad:
        raise SystemExit("the data sets are not the stored ones")
    if add:
        for f in ("spec_conf_no.json", "spec_conf_y.json", "spec_parts2.json"):
            q = json.load(open(f"{F}/{f}")); b = f"{F}/{f}".replace(".json", "_before_ygn.json")
            if not os.path.exists(b):
                shutil.copy(f"{F}/{f}", b)
            for x in q:
                o = f"{R}/ygn_{x['pool']}"
                if os.path.isdir(o) and o not in x["rivals"]:
                    x["rivals"].append(o)
            json.dump(q, open(f"{F}/{f}", "w"), indent=1); print(f, [(x["pool"], len(x["rivals"])) for x in q])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["lists", "gather"]); ap.add_argument("folder"); ap.add_argument("--add", action="store_true"); a = ap.parse_args()
    lists(a.folder) if a.mode == "lists" else gather(a.folder, a.add)
