"""figure_types.py -- figure of the power by type of misfit (Section 6 of the paper) and its macros.

Usage: python figure_types.py [--conf results/evaluation] [--tex paper]

Reads <conf>/no/LEADS.csv, the file behind tables/bf_types.tex (written by tables_main.py, now in Online Appendix 1),
checks every number of that table against it, and writes figures/types.pdf and tables/numbers_bf_types_fig.tex.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POOLS = [("p2", "Basic"), ("p3", "Broad"), ("p5", "Held-out"), ("PE", "Textbook")]
FAMS = [("bin", "Binary models"), ("ord", "Ordinal models")]
TYPE = dict(smooth="Smooth", interaction="Interaction", link="Link", npo="Non-proportional", scale="Scale", mixture="Mixture")
BLUE, DARK, INK = "#2a6fbb", "#3a3a38", "#222222"                       # as in figures/main_result.pdf
f2 = lambda v: f"{v:.2f}".replace("-0.00", "0.00").replace("-", "$-$")


def check(q, path):
    """Every power, lead and standard error of the table must be the rounded value of the file."""
    rows, fam = {}, None
    for line in open(path, encoding="utf-8"):
        if "\\emph{" in line:
            fam = "bin" if "Binary" in line else "ord"
        elif fam and "&" in line:
            c = [x.strip() for x in line.replace("\\\\", "").split("&")]; rows[(fam, c[0])] = c[1:]
    n = 0
    for f, _ in FAMS:
        for t, name in TYPE.items():
            for j, (p, _) in enumerate(POOLS):
                r = q[(q.fam == f) & (q.group == t) & (q.pool == p)]
                if len(r):
                    r = r.iloc[0]; cell = rows[(f, name)][2 * j: 2 * j + 2]
                    if cell != [f2(r.adj_a), f"{f2(r.lead)} ({f2(r.se)})"]:
                        raise SystemExit(f"table and file differ: {f} {t} {p} {cell}")
                    n += 1
    return n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--conf", default=BASE + "/results/evaluation"); ap.add_argument("--tex", default=BASE + "/paper"); a = ap.parse_args()
    D = pd.read_csv(a.conf + "/no/LEADS.csv"); q = D[(D.by == "type") & (D.a == "N") & (D.best == 1)]
    print(check(q, a.tex + "/tables/bf_types.tex"), "cells agree with tables/bf_types.tex")

    # rows from the top: binary types, a gap, ordinal types
    rows, heads, y = [], [], 0.0
    for f, title in FAMS:
        heads.append((y, title)); y += 1
        for t, name in TYPE.items():
            if len(q[(q.fam == f) & (q.group == t)]):
                rows.append((y, f, t, name)); y += 1
        y += .35
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman"], "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": .6, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 4, figsize=(6.0, 2.6), sharey=True, sharex=True)
    for x, (p, title) in zip(ax, POOLS):
        for yy, f, t, _ in rows:
            r = q[(q.fam == f) & (q.group == t) & (q.pool == p)].iloc[0]
            x.plot([r.adj_b, r.adj_a], [yy, yy], color=BLUE, lw=1.1, alpha=.45, zorder=1)
            x.scatter([r.adj_b], [yy], s=17, color=DARK, edgecolor="white", lw=.5, zorder=4)
            x.scatter([r.adj_a], [yy], s=30, marker="D", color=BLUE, edgecolor="white", lw=.5, zorder=3)
        x.set_title(title, fontsize=9, color=INK); x.set_xlim(0, .86); x.set_xticks([0, .2, .4, .6, .8]); x.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8"], fontsize=8)
        x.grid(axis="x", color="#e3e3df", lw=.5, zorder=0); x.set_axisbelow(True); x.tick_params(axis="y", length=0)
        for s in ("top", "right"):
            x.spines[s].set_visible(False)
    ax[0].set_ylim(y - .6, -.6); ax[0].set_yticks([r[0] for r in rows]); ax[0].set_yticklabels([r[3] for r in rows], fontsize=8.5)
    tr = blended_transform_factory(ax[0].transAxes, ax[0].transData)
    for yy, title in heads:
        ax[0].text(-.04, yy, title, transform=tr, ha="right", va="center", fontsize=8.5, style="italic", color=INK)
    h = [plt.Line2D([], [], marker="D", ls="", ms=5.5, color=BLUE, mec="white"), plt.Line2D([], [], marker="o", ls="", ms=5, color=DARK, mec="white")]
    fig.legend(h, ["pretrained test", "published test with the highest power for the type, pool and model"], loc="lower center", ncol=2, frameon=False, fontsize=8.5,
               handletextpad=.3, columnspacing=1.6, bbox_to_anchor=(.5, -.01))
    fig.tight_layout(rect=(0, .125, 1, 1), w_pad=.8); l, r = ax[0].get_position(), ax[-1].get_position()
    fig.text((l.x0 + r.x1) / 2, l.y0 - .095, "Size-adjusted power", ha="center", va="top", fontsize=9)
    fig.savefig(a.tex + "/figures/types.pdf"); fig.savefig(a.tex + "/figures/types.png", dpi=200)

    se = q.se.to_numpy(float)
    with open(a.tex + "/tables/numbers_bf_types_fig.tex", "w", encoding="utf-8", newline="\n") as h:
        h.write("% written by code/figure_types.py -- do not edit by hand\n")
        h.write(f"\\newcommand{{\\bfTypeSEMin}}{{{np.min(se):.2f}}}\n\\newcommand{{\\bfTypeSEMax}}{{{np.max(se):.2f}}}\n")
    print("standard errors of the leads", f"{se.min():.3f}", "to", f"{se.max():.3f}")


if __name__ == "__main__":
    main()
