"""export_p_values.py -- every p-value behind the tables of the evaluation, one compressed csv file for each pool.

Usage: python export_p_values.py SPEC.json OUT [SPEC_reversed.json] [--tasks TASKS_PE.csv] [--collection COLLECTION.csv]
One row per data set whose fit succeeded: its number, the public data set that gave its covariates (textbook and held-out pool), n, K, p,
the type, kind and strength of the misfit (0 = none), and the p-values of all tests. Columns: pretrained (draws at the fit), leverage, refits (the two other versions of its p-value), network1 to network5 (single
networks), direct and direct1 (the direct networks, five and one), then the published tests and the tests from machine learning.
A second specification gives the p-values on the same data sets with the order of the categories reversed.
"""
import argparse, json, os
import pandas as pd
from report import BIN, ORD, load

NAME = dict({"N": "pretrained", "L": "leverage", "B": "refits", "L1": "leverage1", "B1": "refits1", "R": "direct", "R1": "direct1", "A": "networks_alone", "AL": "networks_alone_leverage", "G": "fixed_places_alone", "H": "nothing_learned", "HF": "nothing_learned_fixed_places"}, **{f"{v}{k}": f"network{k}" for v in "NA" for k in range(1, 6)})
POOL = {"p2": "basic", "p3": "broad", "p5": "held_out", "PE": "textbook"}
KEEP = ["set", "data", "n", "K", "p", "type", "sub", "s"]


def source(M, pool, a):
    """Name of the public data set behind every row, or None for simulated covariates."""
    if pool == "PE" and a.tasks:
        t = pd.read_csv(a.tasks)[["file", "set"]].drop_duplicates("file").set_index("file").set; return M.file.map(t)
    if pool == "p5" and a.collection:                                                      # the number of a source is its position among the files that were kept
        c = pd.read_csv(a.collection); c = c[c.fate == "ok"].reset_index(drop=True); i = M.forced.astype(int).to_numpy() - 1
        assert (c.group.to_numpy()[i] == "test").all(); return (c.source + "/" + c.set).to_numpy()[i]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("spec"); ap.add_argument("out"); ap.add_argument("reversed", nargs="?"); ap.add_argument("--tasks"); ap.add_argument("--collection"); a = ap.parse_args()
    out = a.out; os.makedirs(out, exist_ok=True)
    for tag, spec in (("", a.spec), ("_reversed", a.reversed)):
        for q in json.load(open(spec)) if spec else []:
            M = load(q); M["set"] = M.file.str.extract(r"(\d+)\.bin$")[0].astype(int); M["data"] = source(M, q["pool"], a)
            first = [c for c in M if c.startswith("p_") and c[2:] in q["arms"]]; rest = [f"p_{m}" for m in dict.fromkeys(BIN + ORD) if f"p_{m}" in M]
            d = M[KEEP + first + rest].rename(columns={c: "p_" + NAME.get(c[2:], c[2:]) for c in first}).rename(columns={"sub": "kind", "s": "strength"}).dropna(axis=1, how="all").sort_values("set")
            f = os.path.join(out, f"p_values_{POOL[q['pool']]}{tag}.csv.gz"); d.to_csv(f, index=False, float_format="%.9g", compression=dict(method="gzip", compresslevel=9, mtime=0))
            print(f, len(d), "rows,", d.shape[1], "columns,", round(os.path.getsize(f) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
