"""tables_time.py -- table of the computing times measured by timing.R, and by timing_added.R for the published tests added later.
Usage: python tables_time.py <times.csv> [--more times2.csv] [--tex ../paper]"""
import argparse, os
import pandas as pd
from tables_more import macros
from tables_main import BASE, table

COL = [("draws", "Draws"), ("one", "One network"), ("refit", "Refits"), ("proj", "Proj."), ("grp", "GRP"), ("gtps", "Splines"), ("gtks", "Smooth."), ("gtli", "Inter.")]
MORE = [("sz", "SZ"), ("spark", "SPARK"), ("giviti", "GiViTI"), ("bagoft", "BAGofT"), ("ygn", "Yang")]          # binary models only, except the last one


def sec(v):
    return "--" if v != v else "$<$0.01" if v < 0.005 else f"{v:.2f}" if v < 9.995 else f"{v:.1f}" if v < 99.95 else f"{v:.0f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--more"); ap.add_argument("--tex", default=BASE + "/paper"); a = ap.parse_args()
    d = pd.read_csv(a.csv); m = d.groupby(["K", "n", "p"]).median().reset_index(); cols = list(COL)
    if a.more:
        e = pd.read_csv(a.more).drop(columns="rep"); e = e.groupby(["K", "n", "p"]).median().reset_index()       # medians over the repetitions; BAGofT ran once
        m = m.merge(e, on=["K", "n", "p"], how="left"); cols += MORE
    rows = []
    for K, g in m.groupby("K"):
        rows += (["\\midrule"] if rows else []) + [f"\\multicolumn{{{2 + len(cols)}}}{{l}}{{\\emph{{{'Binary models' if K == 2 else 'Ordinal models with four categories'}}}}} \\\\"]
        for r in g.itertuples():
            rows.append([str(r.n), str(r.p)] + ["" if K > 2 and i > 2 and c != "ygn" else sec(getattr(r, c)) for i, (c, _) in enumerate(cols)])                # most of the published tests are those of binary models
    pub = len(cols) - 3
    table(a.tex + "/tables/bf_time.tex", ["$n$", "$p$"] + [h for _, h in cols], rows, "rr" + "r" * len(cols),
          f"& & \\multicolumn{{3}}{{c}}{{DeepGOF-2}} & \\multicolumn{{{pub}}}{{c}}{{Published}} \\\\ \\cmidrule(lr){{3-5}} \\cmidrule(lr){{6-{5 + pub}}}")
    q = m.refit / m.draws; b = m[m.K == 2]
    M = dict(TimeRefitMin=f"{q.min():.0f}", TimeRefitMax=f"{q.max():.0f}", TimeReps=str(int(d.groupby(["K", "n", "p"]).size().min())), TimeMax=sec(m.draws.max()), TimeSmall=sec(m.draws.min()))
    if a.more:
        M.update(TimeBagMin=sec(b.bagoft.min()), TimeBagMax=sec(b.bagoft.max()), TimeBagMinutesMin=f"{b.bagoft.min() / 60:.0f}", TimeBagMinutesMax=f"{b.bagoft.max() / 60:.0f}", TimeMoreReps=str(int(pd.read_csv(a.more).query("K == 2").groupby(["n", "p"]).sz.count().min())), TimeYangMin=sec(m.ygn.min()), TimeYangMax=sec(m.ygn.max()))
    macros(a, "time", M); print(m.round(3).to_string(index=False)); print("projection / pretrained", (b.proj / b.draws).round(1).tolist(), "GRP / pretrained", (b.grp / b.draws).round(1).tolist())


if __name__ == "__main__":
    main()
