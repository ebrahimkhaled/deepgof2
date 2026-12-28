"""known_misfit_report.py -- known misfit in real data: rates, decision effect and checks from the stored pools.

Usage: python known_misfit_report.py [--net R=<dir L1>,<dir L2>] [--net R1=<dir L1>,<dir L2>] [--no-read] [--no-report]

Reads TASKS_L1.csv and TASKS_L2.csv (results/known_misfit) and the pools under data/known/p2: the headers of the .bin files
(quick rivals), the side files (Stukel, the test of the named term, decision effect, rows drawn) and the slow rivals.
WHOLE_known.csv holds the published tests on all N rows (Lipsitz and ordinal HL: median and range over
51 random orders of the rows, because these two tests depend on the order when fitted values are tied). A network is added with --net NAME=<dir L1>,<dir L2>, where each
folder holds the rows_*.csv of one arm as written by direct_score.py or score.py (columns file and p_net); its columns
then fill themselves. KNOWN_DATA and KNOWN_RES move the data root and the results folder.

Writes to the results folder: ROWS_L1.csv and ROWS_L2.csv (one row per subsample), RATES_known.csv, MEANS_known.csv,
DECISION_known.csv, FULL_known.csv, CHECKS_known.txt and, with a network, PAIRED_known.csv and PAIRED_MEANS_known.csv. The tables of
REPORT_known.md stand between marker lines; the script replaces what is between the markers and leaves the rest alone (the
file is made when it does not exist). With --no-report the tables are printed and REPORT_known.md is not touched.

Rate = share of p <= 0.05 among the subsamples whose fit exists and for which the test gives a p-value, binomial SE.
Means give every cell (data set x n) the same weight; a cell whose fit exists in under 80% of the subsamples is left out.
A subsample is consequential when at least 5% of all N rows change class between the two models, and harmful when the
simple model puts at least 5% of all N rows more in the wrong class than the corrected model does (wrong: not the class
given by the corrected model fitted to all N rows).
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
from data_files import read_header, read_set

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("KNOWN_RES", os.path.normpath(os.path.join(HERE, "..", "results", "known_misfit")))
DATA = os.environ.get("KNOWN_DATA", "data/known")
ALPHA, CONS, MINFIT, MINSUB = 0.05, 0.05, 0.80, 20
USED = {"burn", "womenlf", "wvs", "housing"}          # covariates already used to choose the network
GT = os.environ.get("KNOWN_GT", "scores/known_global_test")      # the global test, csv files of global_test.R in L1 and L2
PUB2 = os.environ.get("KNOWN_PUB2", "data/published2/all")                  # the tests of published_tests_added.R
DISCRETE = os.environ.get("KNOWN_DISCRETE", "data/discrete/all")                # the test of published_test_discrete.R
PEARSON = os.environ.get("KNOWN_PEARSON", "data/pearson")            # the projection test with Pearson residuals
NAMES = dict(projp="projection, Pearson residuals", proj="projection.gof", grp="GRPtest", gtps="global, P-splines", gtks="global, smoothing", gtli="global, interactions", lecessie="le Cessie", hl="Hosmer-Lemeshow", stukel="Stukel", szp="Stute-Zhu", sz="Stute-Zhu, raw residuals", spark="SPARK", giviti="GiViTI", mccg="McCullagh", ygn="Yang et al.", bagoft="BAGofT", po="PO score",
             brant="Brant", lipsitz="Lipsitz", hlord="ordinal HL", term="knows the term",
             rst="RESET", rstc="RESET, cube", het="unequal scale", asy="asymmetry", imt="information matrix", osr="Osius-Rojek", gtlir="global, interactions, raw covariates")
RIVALS = dict(bin=["projp", "proj", "grp", "gtps", "gtks", "gtli", "lecessie", "hl", "stukel", "szp", "sz", "spark", "giviti", "mccg", "bagoft", "ygn", "rst", "rstc", "het", "imt", "osr", "gtlir"], ord=["po", "brant", "lipsitz", "hlord", "ygn", "rst", "rstc", "het", "asy", "imt", "osr"])
QUICK = ["po", "brant", "lipsitz", "hlord", "hl", "lecessie"]
DETECT, ALARM, OTHER = "detection, simple model", "false alarms, adequate model", "corrected model, not adequate"
UNUSED = DETECT + ", sets not used to choose the network"


# ---------------------------------------------------------------- collect
def read_parts(folder):
    f = [x for x in sorted(glob.glob(os.path.join(folder, "d*.csv"))) if not x.endswith(".err.csv")]
    return pd.concat([pd.read_csv(x, keep_default_na=False, na_values=["NA"]) for x in f], ignore_index=True) if f else pd.DataFrame()


def collect(pool, nets):
    t = pd.read_csv(os.path.join(RES, f"TASKS_{pool}.csv"), keep_default_na=False, na_values=["NA"])
    rows = []
    for i, f in zip(t.i, t.file):
        p = os.path.join(DATA, "p2", pool, f)
        if not os.path.exists(p):
            continue
        m = read_header(p)
        r = dict(i=i, status=m["status"], B=m["B"], fit_ok=m["fit_ok"], boot_missing=m["boot_missing"], boot_redraws=m["boot_redraws"],
                 m_n=m["n"], m_K=m["K"], m_p=m["p"], m_dseed=m["dseed"], fp_y=m["fp_y"], fp_x=m["fp_x"], fp_rng=m["fp_rng"], t_boot=m["t_boot"])
        r.update({f"p_{q}": m[f"p_{q}"] for q in QUICK})
        rows.append(r)
    d = t.merge(pd.DataFrame(rows), on="i", how="left")
    d["done"] = d.status.notna()
    s = read_parts(os.path.join(DATA, "p2", pool + "_side"))
    keep = ["i", "why", "p_stukel", "df_stukel", "p_term", "df_term", "th_ok", "diff", "err0", "err1", "gap", "mae0", "mae1", "idx"]
    d = d.merge(s[keep], on="i", how="left") if len(s) else d.assign(**{k: np.nan for k in keep[1:]})
    w = read_parts(os.path.join(DATA, "p2", pool + "_main"))
    d = d.merge(w[["i", "p_proj", "t_proj", "p_grp", "t_grp"]], on="i", how="left") if len(w) else d.assign(p_proj=np.nan, t_proj=np.nan, p_grp=np.nan, t_grp=np.nan)
    q = [pd.read_csv(x) for x in sorted(glob.glob(os.path.join(PEARSON, pool, "c*.csv")))]                        # projection_pearson.R
    d = d.merge(pd.concat(q, ignore_index=True)[["file", "p_projp"]], on="file", how="left") if q else d.assign(p_projp=np.nan)
    g = [pd.read_csv(x) for x in sorted(glob.glob(os.path.join(GT, pool, "gt_*.csv")))]; g = [x for x in g if len(x)]
    d = d.merge(pd.concat(g, ignore_index=True)[["file", "p_gtps", "p_gtks", "p_gtli"]], on="file", how="left") if g else d.assign(p_gtps=np.nan, p_gtks=np.nan, p_gtli=np.nan)
    u = pd.read_csv(os.path.join(PUB2, pool + ".csv")); d = d.merge(u[["i"] + ["p_" + c for c in ("szp", "sz", "spark", "giviti", "mccg", "bagoft")]], on="i", how="left")
    d = d.merge(pd.read_csv(os.path.join(DISCRETE, pool + ".csv"))[["i", "p_ygn"]], on="i", how="left")
    for name, dirs in nets.items():
        f = sorted(glob.glob(os.path.join(dirs[pool], "rows_*.csv")))
        v = pd.concat([pd.read_csv(x, usecols=["file", "p_net"]) for x in f], ignore_index=True)
        d = d.merge(v.rename(columns={"p_net": f"p_{name}"}), on="file", how="left")
    return d


# ---------------------------------------------------------------- rates
def methods(fam, nets, pool):
    return list(nets) + RIVALS[fam] + (["term"] if pool == "L1" else [])


def num(p):
    return pd.to_numeric(p, errors="coerce")


def rate(p):
    p = num(p).dropna(); m = len(p); r = float((p <= ALPHA).mean()) if m else np.nan
    return m, r, np.sqrt(r * (1 - r) / m) if m else np.nan


def rates(D, nets):
    out = []
    for pool, d in D.items():
        for (st, fam, n), g in d[(d.full == 0) & d.done].groupby(["set", "fam", "n"], sort=False):
            ok = g[g.fit_ok == 1]
            for q in [m for m in methods(fam, nets, pool) if f"p_{m}" in d]:                     # the tests of study d1o are not in the rows of study d1l
                slow = q in ("proj", "projp", "grp", "szp", "sz", "spark", "giviti", "mccg", "bagoft") or (q == "ygn" and fam == "bin"); m, r, se = rate(ok[f"p_{q}"])
                out.append(dict(pool=pool, set=st, fam=fam, p=int(g.p.iloc[0]), n=n, method=q, subsamples=int(g.slow.sum()) if slow else len(g),
                                good_fits=int((ok.slow == 1).sum()) if slow else len(ok), fit_share=len(ok) / len(g), with_p=m, rate=r, se=se))
    return pd.DataFrame(out)


def blocks(x, sets):
    """The questions of the study, for a table with the columns pool and set."""
    good = set(sets[sets.corrected_adequate == True].set); det = x[(x.pool == "L1") & (x.set != "mental")]
    return {DETECT: det, UNUSED: det[~det.set.isin(USED)], ALARM: x[((x.pool == "L2") & x.set.isin(good)) | ((x.pool == "L1") & (x.set == "mental"))],
            OTHER: x[(x.pool == "L2") & ~x.set.isin(good)]}


def grouped(x, sets):
    """Keep the cells with enough fits and add the group: ord, bin (two or more covariates) or bin1 (one covariate)."""
    x = x[x.fit_share >= MINFIT].copy(); p1 = x.set.map(sets.set_index("set").p)
    x["grp"] = np.where(x.fam == "ord", "ord", np.where(p1 == 1, "bin1", "bin"))
    return x


def by_n(g):
    return [(str(n), g[g.n == n]) for n in (100, 200, 400, 800)] + [("100 and 200", g[g.n <= 200]), ("all", g)]


def means(R, sets):
    out = []
    for b, r in blocks(grouped(R, sets), sets).items():
        for (gr, q), g in r.groupby(["grp", "method"], sort=False):
            if q == "term" and not b.startswith(DETECT):
                continue
            for lab, h in by_n(g):
                h = h.dropna(subset=["rate"])
                if len(h):
                    out.append(dict(block=b, group=gr, method=q, n=lab, cells=len(h), rate=h.rate.mean(), se=np.sqrt((h.se ** 2).sum()) / len(h)))
    return pd.DataFrame(out)


def decision(d, nets):
    out = []
    for (st, fam, n), a in d[(d.full == 0) & d.done].groupby(["set", "fam", "n"], sort=False):
        g = a[(a.fit_ok == 1) & (a.th_ok == 1)]
        if not len(g):
            continue
        m = len(g); e = g.err0 - g.err1; sub = {"cons": g[g["diff"] >= CONS], "harm": g[e >= CONS]}
        r = dict(set=st, fam=fam, n=n, subsamples=len(a), both_fits=m, mean_diff=g["diff"].mean(), se_diff=g["diff"].std(ddof=1) / np.sqrt(m),
                 err_simple=g.err0.mean(), err_corrected=g.err1.mean(), excess=e.mean(), se_excess=e.std(ddof=1) / np.sqrt(m),
                 gap=g.gap.mean(), mae_simple=g.mae0.mean(), mae_corrected=g.mae1.mean())
        for k, c in sub.items():
            s = len(c) / m; r.update({f"n_{k}": len(c), f"share_{k}": s, f"se_share_{k}": np.sqrt(s * (1 - s) / m)})
            for q in methods(fam, nets, "L1"):
                w, x, se = rate(c[f"p_{q}"]); r.update({f"m_{k}_{q}": w, f"det_{k}_{q}": x, f"se_{k}_{q}": se})
        out.append(r)
    return pd.DataFrame(out)


def full_data(D, nets):
    """p-values on all N rows: the published tests from WHOLE_known.csv, the networks from the repeats in the pools (N <= 800)."""
    f = os.path.join(RES, "WHOLE_known.csv")
    if not os.path.exists(f):
        return pd.DataFrame()
    w = pd.read_csv(f, keep_default_na=False, na_values=["NA", "NaN"])
    for a in nets:
        for k in ("p", "lo", "hi"):
            w[f"{k}_{a}"] = np.nan
        for pool, d in D.items():
            for st, g in d[(d.full == 1) & (d.fit_ok == 1)].groupby("set"):
                p = num(g[f"p_{a}"]).dropna(); j = (w.set == st) & (w.pool == pool)
                if len(p):
                    w.loc[j, [f"p_{a}", f"lo_{a}", f"hi_{a}"]] = [p.median(), p.min(), p.max()]
    return w


def paired(D, nets):
    out = []
    for pool, d in D.items():
        for (st, fam, n), a in d[(d.full == 0) & d.done].groupby(["set", "fam", "n"], sort=False):
            g = a[a.fit_ok == 1]
            for net in nets:
                for q in RIVALS[fam]:
                    h = pd.DataFrame(dict(a=num(g[f"p_{net}"]), b=num(g[f"p_{q}"]))).dropna(); m = len(h)
                    if m > 1:
                        x = (h.a <= ALPHA).astype(float) - (h.b <= ALPHA).astype(float)
                        out.append(dict(pool=pool, set=st, fam=fam, n=n, fit_share=len(g) / len(a), network=net, rival=q, subsamples=m, lead=x.mean(), se=x.std(ddof=1) / np.sqrt(m)))
    return pd.DataFrame(out)


def paired_means(P, sets):
    out = []
    for b, r in blocks(grouped(P, sets), sets).items():
        for (gr, net, q), g in r.groupby(["grp", "network", "rival"], sort=False):
            for lab, h in by_n(g):
                if len(h):
                    out.append(dict(block=b, group=gr, network=net, rival=q, n=lab, cells=len(h), lead=h.lead.mean(), se=np.sqrt((h.se ** 2).sum()) / len(h),
                                    ahead=int((h.lead > 2 * h.se).sum()), behind=int((h.lead < -2 * h.se).sum())))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- tables of the report
def cell(r, se, k=2):
    return "" if r is None or not np.isfinite(r) else f"{r:.{k}f} ({se:.{k}f})"


def md(head, rows):
    if not rows:
        return "(nothing yet)"
    w = ["| " + " | ".join(head) + " |", "|" + "|".join(":---" if j == 0 else "---:" for j in range(len(head))) + "|"]
    return "\n".join(w + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def shown(nets):
    return list(nets) or ["R", "R1"]                     # empty columns until a network is scored


def rate_table(R, pool, fam, nets, only=None, skip=()):
    r = R[(R.pool == pool) & (R.fam == fam) & ~R.set.isin(skip)]; r = r if only is None else r[r.set.isin(only)]
    ms = RIVALS[fam] + (["term"] if pool == "L1" else []); show = shown(nets); rows = []
    for (st, n), g in r.groupby(["set", "n"], sort=False):
        v = g.set_index("method")
        rows.append([st, n, int(v.good_fits.max())] + ([int(v.loc["proj", "good_fits"])] if fam == "bin" else []) + [cell(v.rate.get(q), v.se.get(q)) for q in show + ms])
    return md(["data set", "n", "fits"] + (["fits, slow tests"] if fam == "bin" else []) + show + [NAMES[q] for q in ms], rows)


def mean_table(Mn, block, gr, nets):
    g = Mn[(Mn.block == block) & (Mn.group == gr)] if len(Mn) else Mn
    if not len(g):
        return "(nothing yet)"
    ms = [q for q in RIVALS[gr[:3]] + (["term"] if block.startswith(DETECT) else []) if q in set(g.method)]; show = shown(nets); rows = []
    for n in ("100", "200", "400", "800", "100 and 200", "all"):
        v = g[g.n == n].set_index("method")
        if len(v):
            rows.append([n, int(v.cells.max())] + [cell(v.rate.get(q), v.se.get(q), 3) for q in show + ms])
    return md(["n", "cells"] + show + [NAMES[q] for q in ms], rows)


def decision_table(Dc):
    return md(["data set", "n", "both fits", "rows that change class, %", "consequential subsamples", "wrong class, simple model, %", "wrong class, corrected model, %",
               "simple minus corrected", "harmful subsamples"],
              [[r.set, r.n, f"{r.both_fits} of {r.subsamples}", cell(100 * r.mean_diff, 100 * r.se_diff, 1), cell(r.share_cons, r.se_share_cons), f"{100 * r.err_simple:.1f}",
                f"{100 * r.err_corrected:.1f}", f"{100 * r.excess:+.1f} ({100 * r.se_excess:.1f})", cell(r.share_harm, r.se_share_harm)] for r in Dc.itertuples()])


def among_table(Dc, fam, k, nets):
    ms = RIVALS[fam] + ["term"]; show = shown(nets)
    f = lambda r, q: cell(r.get(f"det_{k}_{q}"), r.get(f"se_{k}_{q}")) if r.get(f"m_{k}_{q}", 0) >= MINSUB else ""
    return md(["data set", "n", "subsamples"] + show + [NAMES[q] for q in ms],
              [[r["set"], r["n"], r[f"n_{k}"]] + [f(r, q) for q in show + ms] for r in Dc[Dc.fam == fam].to_dict("records") if r[f"n_{k}"] >= MINSUB])


def full_table(F, fam, nets):
    if not len(F):
        return "(nothing yet)"
    show = shown(nets); ms = RIVALS[fam] + ["term"]; rows = []
    f = lambda v: "" if v is None or not np.isfinite(v) else ("< .001" if v < 0.001 else f"{v:.3f}")
    for r in F[F.fam == fam].to_dict("records"):
        c = [f(r.get(f"p_{q}")) + (f" ({f(r.get(f'lo_{q}'))} to {f(r.get(f'hi_{q}'))})" if np.isfinite(r.get(f"p_{q}", np.nan)) else "") for q in show]
        g = lambda q: f(r.get(f"p_{q}")) + (f" ({f(r.get(f'lo_{q}'))} to {f(r.get(f'hi_{q}'))})" if q in ("lipsitz", "hlord") and np.isfinite(r.get(f"lo_{q}", np.nan)) else "")
        rows.append([r["set"], r["N"], "simple" if r["pool"] == "L1" else "corrected"] + c + [g(q) for q in ms])
    return md(["data set", "N", "model"] + show + [NAMES[q] for q in ms], rows)


def paired_table(Pm, block, gr):
    g = Pm[(Pm.block == block) & (Pm.group == gr)] if len(Pm) else Pm
    return md(["network", "published test", "n", "cells", "lead", "cells ahead by 2 SE", "cells behind by 2 SE"],
              [[r.network, NAMES[r.rival], r.n, r.cells, f"{r.lead:+.3f} ({r.se:.3f})", r.ahead, r.behind] for r in g.itertuples()]) if len(g) else "(when a network has been scored)"


def put(tables):
    """Replace the text between <!-- name --> and <!-- /name --> in REPORT_known.md."""
    path = os.path.join(RES, "REPORT_known.md"); miss = []
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8", newline="\n") as h:
            h.write("# Known misfit in real data\n\n" + "\n\n".join(f"## {k}\n\n<!-- {k} -->\n<!-- /{k} -->" for k in tables) + "\n")
    s = open(path, encoding="utf-8").read()
    for k, t in tables.items():
        a, b = f"<!-- {k} -->", f"<!-- /{k} -->"
        if s.count(a) == 1 and s.count(b) == 1:
            s = s[:s.index(a) + len(a)] + "\n" + t + "\n" + s[s.index(b):]
        else:
            miss.append(k)
    blob = s.encode("utf-8")
    with open(path + ".part", "wb") as h:
        h.write(blob)
    os.replace(path + ".part", path)
    return miss


# ---------------------------------------------------------------- checks of the stored files
def checks(D, read):
    L = []; say = lambda ok, t: L.append(("PASS " if ok else "FAIL ") + t)
    for pool, d in D.items():
        g = d[d.done]
        say(len(g) == len(d), f"{pool}: {len(g):,} of {len(d):,} files written; {int((g.fit_ok == 1).sum()):,} with a fit, {int((g.status == 1).sum())} without, {int((g.status == 2).sum())} errors")
        say(bool((g.m_dseed == g.dseed).all()), f"{pool}: the seed in every file is the seed of its task")
        o = g[g.status == 0]; say(bool(((o.m_n == o.n) & (o.m_K == o.K) & (o.m_p == o.p)).all()), f"{pool}: n, K and p of every file as planned")
        say(bool((o.B == 199).all()), f"{pool}: 199 refits in every file with a fit; refits missing after 6 tries: {int(o.boot_missing.sum())}, redrawn: {int(o.boot_redraws.sum())}")
        dup = int(g[g.full == 0].duplicated(["fp_y", "fp_x", "fp_rng"]).sum()); say(dup == 0, f"{pool}: no repeated fingerprint among the subsamples ({dup})")
        w = g[(g.slow == 1) & (g.fit_ok == 1)]; say(int(w.t_proj.isna().sum()) == 0, f"{pool}: slow rivals present for {int(w.t_proj.notna().sum()):,} of {len(w):,} planned subsamples")
        e = glob.glob(os.path.join(DATA, "p2", pool + "_main", "*.err.csv")) + glob.glob(os.path.join(DATA, "p2", pool, "*.err")) + glob.glob(os.path.join(DATA, "p2", pool, "FINGERPRINT*"))
        say(not e, f"{pool}: error notes: {len(e)}")
        u = g[(g.full == 0) & (g.fit_ok != 1)]; L.append(f"NOTE {pool}: subsamples without a fit: " + (", ".join(f"{a} n {b}: {c}" for (a, b), c in u.groupby(["set", "n"]).size().items()) or "none"))
        for q in QUICK + ["stukel", "proj", "grp"]:
            h = o[((o.K == 2) == (q in RIVALS["bin"])) & (o.full == 0)]
            if q in ("proj", "grp"):
                h = h[h.t_proj.notna()]
            z = h[num(h[f"p_{q}"]).isna()]
            if len(z):
                L.append(f"NOTE {pool}: no p-value from {NAMES[q]} in {len(z)} of {len(h):,} subsamples: " + ", ".join(f"{a} n {b}: {c}" for (a, b), c in z.groupby(["set", "n"]).size().items()))
    a = D["L1"][["set", "n", "rep", "full", "idx"]].merge(D["L2"][["set", "n", "rep", "full", "idx"]], on=["set", "n", "rep", "full"], suffixes=("1", "2")).dropna()
    say(bool((a.idx1 == a.idx2).all()), f"the two models were fitted to the same rows in all {len(a):,} subsamples that have both")
    if read:
        bad = k = 0
        for pool, d in D.items():
            for _, g in d[d.status == 0].groupby("cell"):
                for f in g.file.iloc[[0, -1]]:
                    s = read_set(os.path.join(DATA, "p2", pool, f)); r = g[g.file == f].iloc[0]; k += 1
                    bad += not (s["n"] == r.n and s["K"] == r.K and s["p"] == r.p and s["B"] == 199 and np.isfinite(s["X"]).all() and s["y"].min() >= 1 and s["y"].max() <= s["K"]
                                and s["boot_y"].shape == (199, s["n"]) and abs(float((s["y"] * np.arange(1, s["n"] + 1)).sum()) - r.fp_y) < 1e-9 and abs(s["X"].sum() - r.fp_x) < 1e-6)
        say(bad == 0, f"read back with data_files.read_set: {k} files (the first and the last of every cell), {bad} with a difference")
    return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--net", action="append", default=[]); ap.add_argument("--no-read", action="store_true"); ap.add_argument("--no-report", action="store_true"); a = ap.parse_args()
    nets = {s.split("=", 1)[0]: dict(zip(("L1", "L2"), s.split("=", 1)[1].split(","))) for s in a.net}
    sets = pd.read_csv(os.path.join(RES, "SETS_known.csv"), keep_default_na=False, na_values=["NA"])
    sets["corrected_adequate"] = sets.corrected_adequate.map({"TRUE": True, "FALSE": False, True: True, False: False})
    D = {p: collect(p, nets) for p in ("L1", "L2")}
    ck = checks(D, not a.no_read)
    with open(os.path.join(RES, "CHECKS_known.txt"), "w", encoding="utf-8", newline="\n") as h:
        h.write("\n".join(ck) + "\n")
    print("\n".join(ck))
    save = lambda x, f, d="%.5f": x.to_csv(os.path.join(RES, f), index=False, float_format=d)
    for p, d in D.items():
        save(d.drop(columns=["idx", "type", "status", "m_n", "m_K", "m_p", "m_dseed"]), f"ROWS_{p}.csv", "%.10g")
    R = rates(D, nets); Mn = means(R, sets); Dc = decision(D["L1"], nets); F = full_data(D, nets)
    save(R, "RATES_known.csv"); save(Mn, "MEANS_known.csv"); save(Dc, "DECISION_known.csv"); save(F, "FULL_known.csv", "%.6g")
    Pm = pd.DataFrame()
    if nets:
        P = paired(D, nets); Pm = paired_means(P, sets); save(P, "PAIRED_known.csv"); save(Pm, "PAIRED_MEANS_known.csv")
    ok = list(sets[sets.corrected_adequate == True].set)
    T = {"means detection bin": mean_table(Mn, DETECT, "bin", nets), "means detection bin1": mean_table(Mn, DETECT, "bin1", nets), "means detection ord": mean_table(Mn, DETECT, "ord", nets),
         "means unused bin": mean_table(Mn, UNUSED, "bin", nets), "means unused ord": mean_table(Mn, UNUSED, "ord", nets),
         "means alarms bin": mean_table(Mn, ALARM, "bin", nets), "means alarms bin1": mean_table(Mn, ALARM, "bin1", nets), "means alarms ord": mean_table(Mn, ALARM, "ord", nets),
         "rates simple bin": rate_table(R, "L1", "bin", nets), "rates simple ord": rate_table(R, "L1", "ord", nets, skip=("mental",)), "rates mental": rate_table(R, "L1", "ord", nets, only=["mental"]),
         "rates corrected bin": rate_table(R, "L2", "bin", nets, only=ok), "rates corrected ord": rate_table(R, "L2", "ord", nets, only=ok),
         "rates other bin": rate_table(R, "L2", "bin", nets, skip=ok), "rates other ord": rate_table(R, "L2", "ord", nets, skip=ok),
         "decision": decision_table(Dc), "consequential bin": among_table(Dc, "bin", "cons", nets), "consequential ord": among_table(Dc, "ord", "cons", nets),
         "harmful bin": among_table(Dc, "bin", "harm", nets), "harmful ord": among_table(Dc, "ord", "harm", nets), "full bin": full_table(F, "bin", nets), "full ord": full_table(F, "ord", nets),
         "paired bin": paired_table(Pm, DETECT, "bin"), "paired bin1": paired_table(Pm, DETECT, "bin1"), "paired ord": paired_table(Pm, DETECT, "ord")}
    if a.no_report:
        print("\n".join(f"\n[{k}]\n{t}" for k, t in T.items())); return
    miss = put(T)
    print("tables written" + (f"; no marker in the report for: {', '.join(miss)}" if miss else ""))


if __name__ == "__main__":
    main()
