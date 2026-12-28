"""tables_main.py -- tables and number macros of the evaluation of the averaged-factor test.

Usage: python tables_main.py --conf results/evaluation [--main N] [--versions N,L,B] [--single 1] [--tex paper]
--versions: the versions of the test with a line of their own; --single 0 leaves out the line of one network.
Reads what report.py wrote into <conf>/no (sets as generated) and <conf>/y (categories reversed): LEVEL.csv, POWER.csv,
LEADS.csv, and <conf>/POOLS.csv (made, fitted and counts). Writes <tex>/tables/bf_*.tex and <tex>/tables/numbers_bf.tex. Every
number of the new sections that comes from this study is a macro from the last file.
"""
import argparse, os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POOLS = [("p2", "Basic", "Basic"), ("p3", "Broad", "Broad"), ("p5", "Held-out", "Held"), ("PE", "Textbook", "Text")]   # code, title, macro
FAMS = [("bin", "Binary", "Bin"), ("ord", "Ordinal", "Ord")]
NAME = dict(hl="Hosmer--Lemeshow", lecessie="Sum of squares", stukel="Stukel", projp="Projection", proj="Projection, raw", grp="GRP", gtps="Global, P-splines",
            gtks="Global, smoothing", gtli="Global, interactions", po="PO score", brant="Brant", brant_gofcat="Brant (gofcat)",
            lipsitz="Lipsitz", hlord="Ordinal HL", szp="Stute--Zhu", sz="Stute--Zhu, raw", spark="SPARK", giviti="GiViTI", mccg="McCullagh", bagoft="BAGofT", ygn="Yang et al.", rst="RESET", rstc="RESET, cube", het="Unequal scale", asy="Asymmetry", imt="Information matrix", osr="Osius--Rojek", gtlir="Global, inter., unscaled", mmd="MMD", skce="SKCE", c2st="C2ST", c2stl="C2ST, mean")
TEXT = dict(hl="the Hosmer--Lemeshow test", lecessie="the sum of squares test", stukel="the score test of Stukel", projp="the projection test", proj="the projection test with raw residuals", grp="the GRP test", gtps="the global test with P-splines",
            gtks="the global test with smoothing", gtli="the global test with interactions", po="the score test for proportional odds", brant="Brant's test",
            brant_gofcat="Brant's test (\\texttt{gofcat})", lipsitz="the Lipsitz test", hlord="the ordinal Hosmer--Lemeshow test",
            szp="the test of Stute and Zhu", sz="the test of Stute and Zhu with raw residuals", spark="SPARK", giviti="the GiViTI test", mccg="McCullagh's test", bagoft="BAGofT", ygn="the test of Yang et al.",
            rst="the RESET test", rstc="the RESET test with the cube", het="the score test for unequal scale", asy="the score test for asymmetry", imt="the information matrix test", osr="the test of Osius and Rojek", gtlir="the global test with interactions of raw covariates")
BIN = ["projp", "proj", "szp", "sz", "ygn", "grp", "bagoft", "spark", "gtps", "gtks", "gtli", "gtlir", "stukel", "rst", "rstc", "het", "imt", "osr", "giviti", "lecessie", "mccg", "hl"]; ORD = ["po", "brant", "lipsitz", "hlord", "ygn", "rst", "rstc", "het", "asy", "imt", "osr"]; ML = ["mmd", "skce", "c2st", "c2stl"]
VERSION = dict(N="plain draws", L="leverage factor", B="refits", A="networks alone", G="fixed places alone", H="nothing learned", HF="nothing learned, fixed places")
TYPE = dict(smooth="Smooth", interaction="Interaction", link="Link", npo="Non-proportional", scale="Scale", mixture="Mixture")
f3 = lambda v: "--" if v is None or not np.isfinite(v) else f"{v:.3f}".replace("-", "$-$")
f2 = lambda v: "--" if v is None or not np.isfinite(v) else f"{v:.2f}".replace("-0.00", "0.00").replace("-", "$-$")


def table(path, head, rows, spec, groups=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    s = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule"]
    if groups:
        s.append(groups)
    s += [" & ".join(head) + " \\\\", "\\midrule"]
    s += [r if isinstance(r, str) else " & ".join(r) + " \\\\" for r in rows] + ["\\bottomrule", "\\end{tabular}", ""]
    with open(path, "w", encoding="utf-8", newline="\n") as h:
        h.write("\n".join(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", required=True); ap.add_argument("--main", default="N"); ap.add_argument("--versions", default="N,L,B"); ap.add_argument("--single", type=int, default=1); ap.add_argument("--tex", default=BASE + "/paper")
    a = ap.parse_args(); vers = a.versions.split(","); T = a.tex + "/tables/"; M = {}; m0 = a.main
    rd = lambda how, f: pd.read_csv(f"{a.conf}/{how}/{f}.csv")
    L, W, D = rd("no", "LEVEL"), rd("no", "POWER"), rd("no", "LEADS")
    L["level"] = (L.level * L.sets).round() / L.sets                                    # the exact share, not five decimals of it
    have = [p for p in POOLS if p[0] in set(L.pool)]
    lev = L[L.n.astype(str) == "all"].set_index(["pool", "fam", "test"])
    pw = W[W.by == "all"].set_index(["pool", "fam", "test"]); ld = D[D.by == "all"]
    get = lambda t, k, c: float(t.loc[k, c]) if k in t.index else np.nan
    others = [v for v in vers if v != m0]
    cells = [(p, f) for p in have for f in FAMS]

    # type I error rate and power, one row a test
    ncol = 2 * len(have)
    groups = "& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{p[1]}}}" for p in have) + " \\\\ " + " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(have)))
    head = ["Test"] + [f[1] for _ in have for f in FAMS]
    def line(title, t, tab, col, star=None):
        out = [title]
        for p, f in cells:
            v = get(tab, (p[0], f[0], t), col); s = f3(v)
            out.append(f"\\textbf{{{s}}}" if star and star.get((p[0], f[0])) == t else s)
        return out
    best = {(p[0], f[0]): max((t for t in (BIN if f[0] == "bin" else ORD) if np.isfinite(get(pw, (p[0], f[0], t), "adj"))), key=lambda t: get(pw, (p[0], f[0], t), "adj"), default=None) for p, f in cells}
    def block(tab, col, star=None):
        rows = [line("DeepGOF-2", m0, tab, col)] + [line(f"\\quad {VERSION[v]}", v, tab, col) for v in others] + ([line("\\quad one network", m0 + "1", tab, col)] if a.single else []) + [line("Direct network", "R", tab, col), "\\midrule"]
        rows += [line(NAME[t], t, tab, col, star) for t in BIN] + ["\\midrule"] + [line(NAME[t], t, tab, col, star) for t in ORD if t not in BIN]          # the test of Yang et al. has one line for both kinds of models
        ml = [line(NAME[t], t, tab, col) for t in ML]; rows += ["\\midrule"] + ml if any(c != "--" for r in ml for c in r[1:]) else []
        return [r for r in rows if isinstance(r, str) or any(c != "--" for c in r[1:])]
    table(T + "bf_level.tex", head, block(lev, "level"), "l" + "c" * ncol, groups)
    rows = block(pw, "adj", best); lead = ["Lead"]; se = ["\\quad standard error"]
    for p, f in cells:
        q = ld[(ld.pool == p[0]) & (ld.fam == f[0]) & (ld.a == m0) & (ld.b == best[(p[0], f[0])])]
        lead.append(f3(q.lead.iloc[0]) if len(q) else "--"); se.append(f3(q.se.iloc[0]) if len(q) else "--")
    table(T + "bf_power.tex", head, rows + ["\\midrule", lead, se], "l" + "c" * ncol, groups)
    table(T + "bf_raw.tex", head, block(pw, "raw"), "l" + "c" * ncol, groups)

    # macros of every cell
    for p, f in cells:
        k = p[2] + f[2]; key = (p[0], f[0])
        for t, nm in ((m0, ""), (m0 + "1", "One"), ("R", "Dir"), *((v, "V" + v) for v in vers)):
            M[f"Lev{nm}{k}"], M[f"LevSE{nm}{k}"] = f3(get(lev, key + (t,), "level")), f3(get(lev, key + (t,), "se"))
            M[f"Pow{nm}{k}"], M[f"Raw{nm}{k}"] = f3(get(pw, key + (t,), "adj")), f3(get(pw, key + (t,), "raw"))
        M["Nulls" + k] = f"{int(get(lev, key + (m0,), 'sets')):,}".replace(",", "{,}")
        b = best[key]
        if b:
            q = ld[(ld.pool == p[0]) & (ld.fam == f[0]) & (ld.a == m0) & (ld.b == b)].iloc[0]
            M["Best" + k], M["BestPow" + k], M["Lead" + k], M["LeadSE" + k] = TEXT[b], f3(q.adj_b), f3(q.lead), f3(q.se)
        for x, y, nm in ((m0, "R", "OverDir"), (m0, m0 + "1", "OverOne"), *(("N", v, "N" + v) for v in vers if v != "N")):
            q = ld[(ld.pool == p[0]) & (ld.fam == f[0]) & (ld.a == x) & (ld.b == y)]
            if len(q):
                M[nm + k], M[nm + "SE" + k] = f3(q.lead.iloc[0]), f3(q.se.iloc[0])
    def span(nm, sel=lambda p, f: True, fmt=f3):
        v = [float(M[nm + p[2] + f[2]].replace("$-$", "-")) for p, f in cells if sel(p, f) and M.get(nm + p[2] + f[2], "--") != "--"]
        return (fmt(min(v)), fmt(max(v))) if v else ("--", "--")
    real = lambda p, f: p[0] in ("p5", "PE")
    for nm in ("Lev", *("LevV" + v for v in vers), "Pow", "Lead", "LeadSE", "OverDir", "OverOne", "LevSE", "LevDir", *("N" + v for v in vers if v != "N" and v not in "LB"), *("N" + v + "SE" for v in vers if v != "N" and v not in "LB")):
        M[nm + "Min"], M[nm + "Max"] = span(nm); M[nm + "RealMin"], M[nm + "RealMax"] = span(nm, real); M[nm + "SimMin"], M[nm + "SimMax"] = span(nm, lambda p, f: not real(p, f))
    for f in FAMS:
        M["LeadMin" + f[2]], M["LeadMax" + f[2]] = span("Lead", lambda p, g: g == f)
    q = ld[(ld.a == m0) & ld.b.isin(ML)]                                    # the tests from machine learning
    if len(q):
        M["OverMLMin"], M["OverMLMax"], M["OverMLSEMax"] = f3(q.lead.min()), f3(q.lead.max()), f3(q.se.max())
        for t in ML:
            v, w = lev[lev.index.get_level_values("test") == t].level, pw[pw.index.get_level_values("test") == t].adj
            M[f"LevMin{t.upper().replace('2', 'Two')}"], M[f"LevMax{t.upper().replace('2', 'Two')}"] = f3(v.min()), f3(v.max()); M[f"PowMin{t.upper().replace('2', 'Two')}"], M[f"PowMax{t.upper().replace('2', 'Two')}"] = f3(w.min()), f3(w.max())

    # range of the type I error rate of every other test, and of the lead over the kernel test
    for x in BIN + ORD + ML:
        for f, nm in (("bin", "Bin"), ("ord", "Ord")):
            v = [get(lev, (p[0], f, x), "level") for p in have]; v = [u for u in v if np.isfinite(u)]
            if v:
                k = x.capitalize().replace("2", "Two") + nm; M["Range" + k + "Min"], M["Range" + k + "Max"] = f3(min(v)), f3(max(v))
    q = ld[(ld.a == m0) & (ld.b == "mmd")]
    if len(q):
        M["OverMMDMin"], M["OverMMDMax"], M["OverMMDSEMax"] = f3(q.lead.min()), f3(q.lead.max()), f3(q.se.max())
    # by type of misfit: the test, the best published test of the pool and the published test that is best on the type
    bt = W[W.by == "type"].set_index(["pool", "fam", "test", "group"]); lt = D[D.by == "type"]
    rows = []; ahead = behind = n = 0
    for f in FAMS:
        rows.append(f"\\multicolumn{{{1 + 2 * len(have)}}}{{l}}{{\\emph{{{f[1]} models}}}} \\\\")
        for t, tt in TYPE.items():
            r = [tt]
            for p in have:
                q = lt[(lt.pool == p[0]) & (lt.fam == f[0]) & (lt.group == t) & (lt.a == m0) & (lt.best == 1)]
                if len(q):
                    q = q.iloc[0]; n += 1; ahead += q.lead > 2 * q.se; behind += q.lead < -2 * q.se
                    r += [f2(q.adj_a), f2(q.lead) + " (" + f2(q.se) + ")"]
                    k = p[2] + f[2] + {"npo": "Npo"}.get(t, t.capitalize()); M["TLead" + k], M["TLeadSE" + k], M["TBest" + k], M["TPow" + k], M["TBestPow" + k] = f3(q.lead), f3(q.se), TEXT[q.b], f3(q.adj_a), f3(q.adj_b)
                else:
                    r += ["--"] * 2
            if any(v != "--" for v in r[1:]):
                rows.append(r)
    word = lambda v: ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"][v] if v < 10 else str(v)
    # how much the power of the two sides rises from the smallest to the largest sample size
    q = D[(D.by == "n") & (D.a == m0) & (D.best_all == 1)].copy(); q["group"] = q.group.astype(str)
    if {"100", "800"} <= set(q.group):
        w = lambda c: q.pivot_table(index=["pool", "fam"], columns="group", values=c)
        for nm, c in (("Ours", "adj_a"), ("Pub", "adj_b")):
            r = w(c)["800"] - w(c)["100"]; M[f"Rise{nm}Min"], M[f"Rise{nm}Max"] = f3(r.min()), f3(r.max())
    q = lambda t, c: [get(pw, (p[0], f[0], t), c) for p, f in cells]
    M["PowMean"], M["PowDirMean"] = f3(np.mean(q(m0, "adj"))), f3(np.mean(q("R", "adj")))
    for v in others:
        z = [get(lev, (p[0], f[0], v), "level") for p, f in cells]
        if np.isfinite(z).all():
            M[f"LevV{v}Min"], M[f"LevV{v}Max"] = f3(min(z)), f3(max(z))
    z = ld[(ld.a == m0) & (ld.b == "B")].lead
    if len(z) == len(cells):
        M["NBMin"], M["NBMax"] = f3(z.min()), f3(z.max())
    z = -lt[(lt.a == m0) & (lt.b == "R") & (lt.group == "scale")].lead; M["DirScaleMin"], M["DirScaleMax"] = f3(z.min()), f3(z.max())
    M["TypeCells"], M["TypeAhead"], M["TypeBehind"] = str(n), word(ahead), word(behind)
    g2 = "& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{p[1]}}}" for p in have) + " \\\\ " + " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(have)))
    table(T + "bf_types.tex", ["Misfit"] + ["Power", "Lead (SE)"] * len(have), rows, "l" + "cc" * len(have), g2)

    # by sample size
    bn = D[(D.by == "n") & (D.a == m0) & (D.best_all == 1)]; ln = L[L.n.astype(str) != "all"]
    for p, f in cells:
        for n_, c in zip((100, 200, 400, 800), "ABCD"):
            q = bn[(bn.pool == p[0]) & (bn.fam == f[0]) & (bn.group.astype(str) == str(n_))]
            if len(q):
                M[f"LeadN{c}{p[2]}{f[2]}"], M[f"LeadSEN{c}{p[2]}{f[2]}"] = f3(q.lead.iloc[0]), f3(q.se.iloc[0])
            for v in vers:
                q = ln[(ln.pool == p[0]) & (ln.fam == f[0]) & (ln.test == v) & (ln.n.astype(str) == str(n_))]
                if len(q):
                    M[f"LevV{v}N{c}{p[2]}{f[2]}"] = f3(q.level.iloc[0])

    # kinds of misfit
    kd = D[(D.by == "kind") & (D.a == m0) & (D.best == 1)]
    if len(kd):
        M["KindCells"], M["KindAhead"], M["KindBehind"] = str(len(kd)), str(int((kd.lead > 2 * kd.se).sum())), str(int((kd.lead < -2 * kd.se).sum()))
        kd.to_csv(a.conf + "/KINDS.csv", index=False)

    # categories in reverse order
    if os.path.exists(f"{a.conf}/y/POWER.csv"):
        Y = rd("y", "POWER"); Y = Y[Y.by == "all"].set_index(["pool", "fam", "test"])
        for p, f in cells:
            for t, nm in ((m0, ""), ("R", "Dir")):
                v, w = get(Y, (p[0], f[0], t), "adj"), get(pw, (p[0], f[0], t), "adj"); M[f"Turn{nm}{p[2]}{f[2]}"] = f3(v); M[f"TurnDiff{nm}{p[2]}{f[2]}"] = f3(v - w)
        for nm in ("TurnDiff", "TurnDiffDir"):
            M[nm + "Min"], M[nm + "Max"] = span(nm)
        d = lambda nm: [float(M[f"{nm}{p[2]}{f[2]}"].replace("$-$", "-")) for p, f in cells if M[f"{nm}{p[2]}{f[2]}"] != "--"]
        M["TurnLossDirMax"], M["TurnChangeMax"] = f3(-min(d("TurnDiffDir"))), f3(max(abs(v) for v in d("TurnDiff")))

    if os.path.exists(a.conf + "/POOLS.csv"):
        P = pd.read_csv(a.conf + "/POOLS.csv").set_index("pool"); c = lambda v: f"{int(v):,}".replace(",", "{,}")
        rows = [[p[1]] + [c(P.loc[p[0], k]) for k in ("made", "fitted", "bin0", "bin1", "ord0", "ord1")] for p in have]
        rows += ["\\midrule", ["Total"] + [c(P.loc[[p[0] for p in have], k].sum()) for k in ("made", "fitted", "bin0", "bin1", "ord0", "ord1")]]
        table(T + "bf_pools.tex", ["Pool", "Made", "Fitted", "No misfit", "Misfit", "No misfit", "Misfit"], rows, "lrrrrrr",
              "& & & \\multicolumn{2}{c}{Binary} & \\multicolumn{2}{c}{Ordinal} \\\\ \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}")
        for p in have:
            M["Made" + p[2]], M["Lost" + p[2]] = c(P.loc[p[0], "made"]), c(P.loc[p[0], "made"] - P.loc[p[0], "fitted"])
            M["LostShare" + p[2]] = f"{100 * (1 - P.loc[p[0], 'fitted'] / P.loc[p[0], 'made']):.1f}"
        M["MadeAll"] = c(P.loc[[p[0] for p in have], "made"].sum()); M["NullsAll"] = c(P.loc[[p[0] for p in have], ["bin0", "ord0"]].sum().sum())

    with open(T + "numbers_bf.tex", "w", encoding="utf-8", newline="\n") as h:
        h.write("% written by code/tables_main.py\n" + "".join(f"\\newcommand{{\\bf{k}}}{{{v}}}\n" for k, v in M.items()))
    print(len(M), "macros;", "best published:", {p[2] + f[2]: best[(p[0], f[0])] for p, f in cells})


if __name__ == "__main__":
    main()
