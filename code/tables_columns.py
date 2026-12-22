"""tables_columns.py -- size-adjusted power by the number of covariate columns of the fitted model.

Usage: python tables_columns.py SPEC.json [--main N] [--tex paper] [--out results/further] [--reps 400]
SPEC is the spec of the evaluation (report.py). All data sets with a misfit of the four pools are taken together and split by the
number of columns; every data set counts alike. The critical value of a test is the one of the pool and sample size, as in the other
tables. Standard errors come from --reps bootstrap samples of the data sets, drawn within pool, sample size and label, the same for
all tests; the critical values are computed again in each. Saturated models are counted as not rejected, like everywhere.
Writes <tex>/tables/bf_columns.tex, <tex>/tables/numbers_bf_columns.tex (macros bfCol...) and <out>/columns.csv.
"""
import argparse, json, os
import numpy as np
import pandas as pd

from report import cut, load
from tables_more import macros, num
from tables_main import BASE, BIN, NAME, ORD, TEXT, f3, table

f3s = lambda v: f3(0.0 if abs(v) < 5e-4 else v)                             # no minus sign before a zero
BANDS = [("1", "One", 1, 1), ("2 to 3", "Few", 2, 3), ("4 to 7", "Some", 4, 7), ("8 to 15", "Many", 8, 99)]


def parts(spec, K, tests):
    """One entry for every pool and sample size: p-values without misfit, with misfit, and the number of columns of the latter."""
    out = []
    for q in json.load(open(spec, encoding="utf-8")):
        X = load(dict(q, arms={tests[0]: q["arms"][tests[0]]})); X = X[(X.K == 2) == (K == 2)]; cols = ["p_" + t for t in tests]; X = X.assign(**{c: np.nan for c in cols if c not in X})
        for _, g in X.groupby("n"):
            a, b = g[g.label == 0], g[g.label == 1]; out.append((a[cols].to_numpy(float), b[cols].to_numpy(float), b.p.to_numpy()))
    return out


def shares(P, tests, rng=None):
    """{band: power of every test}; rng: on a bootstrap sample."""
    hit, col = [], []
    for nul, mis, p in P:
        if rng is not None:
            nul, i = nul[rng.integers(0, len(nul), len(nul))], rng.integers(0, len(mis), len(mis)); mis, p = mis[i], p[i]
        w = np.full(mis.shape, np.nan)
        for k in range(len(tests)):
            z = nul[:, k]; z = z[np.isfinite(z)]; ok = np.isfinite(mis[:, k])
            if len(z) >= 20:
                c, h = cut(z); w[ok, k] = (mis[ok, k] < c) + h * (mis[ok, k] == c)
        hit.append(w); col.append(p)
    hit, col = np.concatenate(hit), np.concatenate(col); out = {}
    for _, nm, lo, hi in BANDS:
        z = hit[(col >= lo) & (col <= hi)]; out[nm] = (np.array([np.nanmean(v) if np.isfinite(v).sum() > 100 else np.nan for v in z.T]), len(z))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("spec"); ap.add_argument("--main", default="N"); ap.add_argument("--tex", default=BASE + "/paper")
    ap.add_argument("--out", default=BASE + "/results/further"); ap.add_argument("--reps", type=int, default=400); a = ap.parse_args()
    M, keep, rows = {}, [], []; rng = np.random.default_rng(31)
    for fam, K, title, pub in (("Bin", 2, "Binary models", BIN), ("Ord", 3, "Ordinal models", ORD)):
        tests = [a.main] + pub; P = parts(a.spec, K, tests); est = shares(P, tests); bs = [shares(P, tests, rng) for _ in range(a.reps)]
        rows += (["\\addlinespace"] if rows else []) + [f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}} \\\\"]
        for band, nm, _, _ in BANDS:
            v, m = est[nm]; k = 1 + int(np.nanargmax(v[1:])); se = np.array([np.std([b[nm][0][0] - b[nm][0][j] for b in bs], ddof=1) for j in range(len(tests))]); x = fam + nm
            rows.append([band, num(m), f3(v[0]), f3(v[k]), NAME[tests[k]], f"{f3s(v[0] - v[k])} ({f3(se[k])})"])
            M["Col" + x], M["ColPub" + x], M["ColBest" + x], M["ColLead" + x], M["ColSE" + x], M["ColSets" + x] = f3(v[0]), f3(v[k]), TEXT[tests[k]], f3s(v[0] - v[k]), f3(se[k]), num(m)
            M.update({f"Col{nm}{fam}{t.capitalize()}": f3(v[j]) for j, t in enumerate(tests) if nm == "One" and np.isfinite(v[j])})
            keep += [dict(fam=fam.lower(), columns=band, test=t, sets=m, power=v[j], lead=v[0] - v[j] if j else np.nan, lead_se=se[j] if j else np.nan, best=int(j == k)) for j, t in enumerate(tests)]
            print(fam, f"{band:8s}{m:7d} sets: " + ", ".join(f"{t} {u:.3f}" for t, u in zip(tests, v)) + f"; lead over {tests[k]} {v[0] - v[k]:+.3f} ({se[k]:.3f})")
    os.makedirs(a.out, exist_ok=True); pd.DataFrame(keep).round(5).to_csv(a.out + "/columns.csv", index=False)
    table(f"{a.tex}/tables/bf_columns.tex", ["Columns", "Data sets", "Pretrained", "Published", "Published test", "Lead (SE)"], rows, "lrcclc"); macros(a, "columns", M)


if __name__ == "__main__":
    main()
