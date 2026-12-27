"""tables_counts.py -- counts that the text names: failed fits, saturated models, training data by source.
Usage: python tables_counts.py <scores folder> <POOLS.csv> [--tex ../paper]
A model is saturated when its covariates take no more different values than it has parameters (column of stukel.py)."""
import argparse, glob
import pandas as pd
from tables_main import BASE

TRAIN = dict(Basic=(("p2/T", 0), ("p2/T2", 238964)), Broad=(("p3/T", 0), ("p3/T2", 295377)), Real=(("p5/T", 183739), ("p5/ST1", 314559), ("p5/ST2", 314146)))   # data sets with a misfit in the caches


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scores"); ap.add_argument("pools"); ap.add_argument("--tex", default=BASE + "/paper")
    ap.add_argument("--p2", type=int, default=0, help="misfit sets in p2/T"); ap.add_argument("--p3", type=int, default=0, help="misfit sets in p3/T"); ap.add_argument("--pen", default="data/final/pen", help="folder with the p-values of the penalized fit"); a = ap.parse_args(); num = lambda v: f"{int(v):,}".replace(",", "{,}")
    M = {}; P = pd.read_csv(a.pools).set_index("pool")
    D = []
    for q in ("p2", "p3", "p5", "PE"):
        s = pd.read_csv(f"{a.scores}/rivals/stukel_{q}/all.csv"); r = pd.concat([pd.read_csv(f) for f in glob.glob(f"{a.scores}/CF_N_no/{q}/F/rows_*.csv")]); D.append(s.merge(r, on="file"))
    D = pd.concat(D); z = D[D.saturated == 1]; M["Saturated"], M["SaturatedOf"], M["SaturatedRejected"] = num(len(z)), num(len(D)), num((z.p_net <= .05).sum())
    print(z.p_net.describe().round(3).to_dict())
    b, w = a.p2 + TRAIN["Basic"][1][1], a.p3 + TRAIN["Broad"][1][1]; M["TrainBasic"], M["TrainBroad"], M["TrainReal"] = num(b), num(w), num(sum(v for _, v in TRAIN["Real"])); print("sum", b + w + sum(v for _, v in TRAIN["Real"]))
    # the penalized fit of the package on data sets without misfit and without a maximum likelihood fit (penalized_fit.R)
    pen = pd.read_csv(BASE + "/results/further/penalized_fit.csv")
    for nm in ("Bin", "Ord"):
        d = pen[(pen.K == 2) == (nm == "Bin")]
        M["Pen" + nm], M["Pen" + nm + "Lev"], M["Pen" + nm + "Sets"] = (f"{(d.p_draws <= .05 + 1e-9).mean():.3f}", f"{(d.p_leverage <= .05 + 1e-9).mean():.3f}", num(len(d)))
    with open(a.tex + "/tables/numbers_bf_counts.tex", "w", encoding="utf-8", newline="\n") as h:
        h.write("% written by code/tables_counts.py\n" + "".join(f"\\newcommand{{\\bf{k}}}{{{v}}}\n" for k, v in M.items()))
    print(M)


if __name__ == "__main__":
    main()
