"""tables_spark.py -- table for the simulation with binary responses of Liu, Yang and Xu (2026, Simulation 3), run by design_spark.R.

Usage: python tables_spark.py [--data data/spark_design] [--tex ../paper] [--net FOLDER]
--net: folder with net*.csv (n, xi, r, net) of design_spark_test.R; these p-values of the pretrained test replace those stored in n*.csv.
Reads n*.csv (SPARK for every n, the other tests for n = 200 and 500), b*.csv (BAGofT) and published_figure3.csv, the rates of their
Figure 3, read from the vector graphics of the preprint. Writes tables/bf_spark.tex and tables/numbers_bf_spark.tex.
All entries are shares of p <= .05; no critical value is adjusted, because the printed rates are not.
"""
import argparse, glob
import numpy as np
import pandas as pd

from tables_more import macros
from tables_main import BASE, f3, table

OURS = [("net", "DeepGOF-2"), ("projp", "Proj."), ("proj", "Raw"), ("szp", "SZ"), ("sz", "SZ raw"), ("bagoft", "BAGofT"), ("spark", "SPARK")]; PRINTED = ["SPARK", "BAGofT", "GRASP"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/spark_design"); ap.add_argument("--tex", default=BASE + "/paper"); ap.add_argument("--net", default=""); a = ap.parse_args()
    get = lambda k: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{a.data}/{k}*_x*.csv"))], ignore_index=True)
    D = get("n"); b = glob.glob(a.data + "/b*_x*.csv"); D = D.merge(get("b")[["n", "xi", "r", "bagoft"]], on=["n", "xi", "r"], how="left") if b else D.assign(bagoft=np.nan)
    if a.net:
        N = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(a.net + "/net*.csv"))], ignore_index=True); old = D.net.copy()
        D = D.drop(columns="net").merge(N[["n", "xi", "r", "net"]], on=["n", "xi", "r"], how="left"); assert (D.net.notna() == old.notna()).all(), "not the same data sets as in the stored study"
        print("agreement with the stored decisions", round(((D.net <= .05) == (old <= .05))[old.notna()].mean(), 3))
    P = pd.read_csv(a.data + "/published_figure3.csv").set_index(["test", "xi", "n"]).rate; rate = lambda g, t: (g[t].dropna() <= .05).mean() if g[t].notna().any() else np.nan
    rows, M, z = [], {}, []
    for xi, gx in D.groupby("xi"):
        rows += ["\\addlinespace"] if rows else []
        for n, g in gx.groupby("n"):
            v = {t: rate(g, t) for t, _ in OURS}; rows.append([f"{xi:g}", str(n)] + [f3(P[(t, xi, n)]) for t in PRINTED] + [f3(v[t]) for t, _ in OURS])
            p, q, m = P[("SPARK", xi, n)], v["spark"], len(g); s = (500 * p + m * q) / (500 + m); z.append(abs(p - q) <= 2 * np.sqrt(s * (1 - s) * (1 / 500 + 1 / m)))
            if n <= 500 and xi:
                k = {(.5, 200): "WeakSmall", (.5, 500): "WeakLarge", (1., 200): "StrongSmall", (1., 500): "StrongLarge"}[(xi, n)]
                M.update({f"Spark{t.capitalize()}{k}": f3(v[t]) for t, _ in OURS}); M[f"SparkPrinted{k}"] = f3(p); M[f"SparkPrintedBag{k}"] = f3(P[("BAGofT", xi, n)])
    M["SparkRates"], M["SparkIn"], M["SparkSets"], M["SparkSetsBag"] = str(len(z)), str(int(sum(z))), str(int(D.groupby(["xi", "n"]).size().min())), str(int(D.groupby(["xi", "n"]).bagoft.count().max()))
    table(a.tex + "/tables/bf_spark.tex", ["$\\xi$", "$n$"] + PRINTED + [h for _, h in OURS], rows, "rr" + "c" * (len(PRINTED) + len(OURS)),
          f"& & \\multicolumn{{{len(PRINTED)}}}{{c}}{{Printed}} & \\multicolumn{{{len(OURS)}}}{{c}}{{Our programs}} \\\\ \\cmidrule(lr){{3-{2 + len(PRINTED)}}} \\cmidrule(lr){{{3 + len(PRINTED)}-{2 + len(PRINTED) + len(OURS)}}}")
    macros(a, "spark", M); print("\n".join(r if isinstance(r, str) else " | ".join(r) for r in rows)); print(M)


if __name__ == "__main__":
    main()
