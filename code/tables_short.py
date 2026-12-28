"""tables_short.py -- the main table and the main figure of the paper.

Usage: python tables_short.py [--conf ../results/evaluation] [--main N] [--tex ../paper] [--top 99]
--top: the table shows only so many published tests of each kind of model, those with the highest mean power over the pools; the figure shows all.
Reads <conf>/no/LEVEL.csv, POWER.csv, LEADS.csv and <conf>/POOLS.csv. Writes tables/bf_main.tex (size-adjusted power of every test by pool,
with the range of its type I error rate), tables/numbers_bf_short.tex and figures/main_result.pdf.
"""
import argparse
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tables_more import macros
from tables_main import BASE, BIN, FAMS, ML, NAME, ORD, POOLS, f3, table

SHORT = dict(projp="projection", proj="projection, raw", grp="GRP", szp="Stute–Zhu", sz="Stute–Zhu, raw", bagoft="BAGofT", spark="SPARK", gtps="global, P-splines", gtks="global, smoothing", gtli="global, interactions", stukel="Stukel",
             giviti="GiViTI", lecessie="sum of squares", mccg="McCullagh", hl="Hosmer–Lemeshow", po="PO score", brant="Brant", lipsitz="Lipsitz", hlord="ordinal HL", ygn="Yang et al.",
             rst="RESET", rstc="RESET, cube", het="unequal scale", asy="asymmetry", imt="information matrix", osr="Osius–Rojek", gtlir="global, interactions, raw")
BLUE, DARK, GRAY, INK = "#2a6fbb", "#3a3a38", "#a9a9a4", "#222222"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--conf", default=BASE + "/results/evaluation"); ap.add_argument("--main", default="N"); ap.add_argument("--tex", default=BASE + "/paper"); ap.add_argument("--top", type=int, default=99); a = ap.parse_args()
    L, W, D = (pd.read_csv(f"{a.conf}/no/{f}.csv") for f in ("LEVEL", "POWER", "LEADS")); m0 = a.main; M = {}
    L["level"] = (L.level * L.sets).round() / L.sets                                    # the exact share, not five decimals of it
    lev = L[L.n.astype(str) == "all"].set_index(["pool", "fam", "test"]).level; pw = W[W.by == "all"].set_index(["pool", "fam", "test"]).adj; ld = D[(D.by == "all") & (D.a == m0)].set_index(["pool", "fam", "b"])
    pools = [p[0] for p in POOLS]; get = lambda s, p, f, t: float(s.get((p, f, t), np.nan)); rows = []; best = {}
    for f, title, _ in FAMS:
        tests = [t for t in (BIN if f == "bin" else ORD) if any(np.isfinite(get(pw, p, f, t)) for p in pools)]; tests.sort(key=lambda t: -np.nanmean([get(pw, p, f, t) for p in pools]))
        for p in pools:
            best[p, f] = max(tests, key=lambda t: np.nan_to_num(get(pw, p, f, t)))
        def row(name, t, bold=False):
            v = [get(lev, p, f, t) for p in pools]; v = [x for x in v if np.isfinite(x)]
            return [name] + [f"\\textbf{{{f3(get(pw, p, f, t))}}}" if bold and best[p, f] == t else f3(get(pw, p, f, t)) for p in pools] + [f"{f3(min(v))} to {f3(max(v))}" if v else "--"]
        rows += (["\\midrule"] if rows else []) + [f"\\multicolumn{{6}}{{l}}{{\\emph{{{title} models}}}} \\\\", row("DeepGOF-2", m0)]
        rows += [["\\quad lead (standard error)"] + [f"{f3(ld.loc[(p, f, best[p, f]), 'lead'])} ({f3(ld.loc[(p, f, best[p, f]), 'se'])})" for p in pools] + [""], "\\addlinespace"]
        show = tests[:a.top]; assert all(best[p, f] in show for p in pools); M["Shown" + dict(bin="Bin", ord="Ord")[f]] = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"][len(show)] if len(show) < 13 else str(len(show)); M["Hidden" + dict(bin="Bin", ord="Ord")[f]] = str(len(tests) - len(show))
        rows += [row(NAME[t], t, True) for t in show] + ["\\addlinespace"] + [row(NAME[t], t) for t in ML if a.top > 20 or t != "c2stl"] + [row("Direct network", "R")]
    table(a.tex + "/tables/bf_main.tex", ["Test"] + [p[1] for p in POOLS] + ["Type I error rate"], rows, "lccccc", "& \\multicolumn{4}{c}{Size-adjusted power} & \\\\ \\cmidrule(lr){2-5}")
    P = pd.read_csv(a.conf + "/POOLS.csv"); c = next(x for x in P if x.lower().startswith("fitted")) if any(x.lower().startswith("fitted") for x in P) else None
    M["PoolsFitted"] = f"{int(P[c].sum()):,}".replace(",", "{,}") if c else "--"; macros(a, "short", M)

    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman"], "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": .6, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.35), sharey=True, sharex=True)
    for x, (f, title, _) in zip(ax, FAMS):
        tests = BIN if f == "bin" else ORD
        for i, p in enumerate(pools):
            y = len(pools) - 1 - i; b = best[p, f]; v = [get(pw, p, f, t) for t in tests if t != b]; v = [u for u in v if np.isfinite(u)]; vb, vn = get(pw, p, f, b), get(pw, p, f, m0)
            x.plot([vb, vn], [y, y], color=BLUE, lw=1.1, alpha=.45, zorder=1); x.scatter(v, [y] * len(v), s=15, color=GRAY, edgecolor="white", lw=.4, zorder=2)
            x.scatter([vb], [y], s=26, color=DARK, edgecolor="white", lw=.5, zorder=3); x.scatter([vn], [y], s=44, marker="D", color=BLUE, edgecolor="white", lw=.6, zorder=4)
            x.text(vb, y - .31, SHORT[b], ha="center", va="center", fontsize=7.5, color=INK); x.text((vb + vn) / 2, y + .2, f"+{vn - vb:.2f}", ha="center", va="center", fontsize=8, color=BLUE)
        x.set_title(f"{title} models ({len(set({'projp': 'proj', 'szp': 'sz', 'rstc': 'rst', 'gtlir': 'gtli'}.get(t, t) for t in tests))} published tests)", fontsize=9, loc="left", color=INK)
        x.set_xlim(0, .66); x.set_ylim(-.62, len(pools) - .55); x.set_yticks(range(len(pools))); x.set_yticklabels([q[1] for q in POOLS][::-1]); x.set_xlabel("Size-adjusted power", fontsize=9); x.grid(axis="x", color="#e3e3df", lw=.5, zorder=0); x.set_axisbelow(True)
        for s in ("top", "right", "left"): x.spines[s].set_visible(False)
        x.tick_params(axis="y", length=0); x.tick_params(axis="x", length=2.5, width=.5, labelsize=8)
    h = [plt.Line2D([], [], marker="D", ls="", ms=6, color=BLUE, mec="white"), plt.Line2D([], [], marker="o", ls="", ms=5.2, color=DARK, mec="white"), plt.Line2D([], [], marker="o", ls="", ms=4, color=GRAY, mec="white")]
    fig.legend(h, ["DeepGOF-2", "best published test (named)", "other published tests"], loc="lower center", ncol=3, frameon=False, fontsize=8.5, handletextpad=.3, columnspacing=1.6, bbox_to_anchor=(.5, -.015))
    fig.tight_layout(rect=(0, .075, 1, 1), w_pad=1.2); fig.savefig(a.tex + "/figures/main_result.pdf"); fig.savefig(a.tex + "/figures/main_result.png", dpi=200); print(best)


if __name__ == "__main__":
    main()
