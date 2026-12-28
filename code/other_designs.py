"""other_designs.py -- report of other_designs.R: the test on simulation designs of other authors.

Usage: python other_designs.py [--data data/external] [--tex ../paper] [--out ../results/further] [--reps 400]
Writes <tex>/tables/bf_external.tex (binary models), bf_external_ord.tex (ordinal models) and numbers_bf_external.tex (macros \\bfExt...), <out>/external.csv (every cell and test) and
<out>/external_check.csv (the rates of published tests next to the printed ones).

Measures as in the paper (report.py): the type I error rate and the raw power are the shares of p <= .05. For the size-adjusted
power the critical value is the one at which the test rejects 5% of the sets without misfit of the same paper and n, with ties
broken by chance. Standard errors come from --reps bootstrap samples of the data sets, drawn within every cell, the same for all
tests; the critical values are computed again in each. A mean gives every cell of a paper the same weight.
The best published test of a cell is the one with the highest size-adjusted power there. The best published test of several cells
has the highest mean among the tests that are defined in all of them (the test of interactions needs two covariates).

Printed rates: <out>/external_published.csv holds those of Hosmer et al. (1997), Hosmer and Hjort (2002) and Liu et al. (2024, read
from the curves of Figures 1 to 8, which are vector graphics), results/further/printed_rates_fagerland2013.csv those of Fagerland and Hosmer (2013).
"""
import argparse, glob, os
import numpy as np
import pandas as pd

from report import cut, power
from tables_main import BASE, TEXT, table

BIN = ["projp", "proj", "szp", "sz", "ygn", "bagoft", "spark", "gtps", "gtks", "gtli", "stukel", "giviti", "lecessie", "mccg", "hl"]; ORD = ["po", "brant", "lipsitz", "hlord", "ygn"]
MORE = dict(bin=["rst", "rstc", "het", "imt", "osr"], ord=["rst", "rstc", "het", "asy", "imt", "osr"])                      # added with --more (collect_added_tests.py)
PAPERS = [("H97", "Hos", "Hosmer and Hjort (2002), binary models", BIN), ("L24", "Liu", "Liu et al.\\ (2024), binary models", BIN),
          ("FH13", "Fag", "Fagerland and Hosmer (2013), ordinal models", ORD)]
KINDS = ["quad", "int", "log", "npo", "nominal", "asym", "cloglog", "short", "S1", "S2", "S3", "S4"]                     # order in the table
BASIS = dict(asym="logit", cloglog="logit", short="logit", log="linear", nominal="npo")                                  # design without misfit, if it has another name
TYPES = [("Square", ["quad", "S1", "S2"]), ("Product", ["int", "S3", "S4"]), ("Link", ["asym", "cloglog", "short"]),                 # binary designs of both papers
         ("OneColumn", ["quad", "asym", "cloglog", "short", "S1"]), ("MoreColumns", ["int", "S2", "S3", "S4"]), ("All", None)]
MACRO = dict(quad="Square", int="Product", log="Logarithm", npo="Slopes", nominal="Nominal", asym="Asymmetric", cloglog="Cloglog", short="Short", S1="One", S2="Two", S3="Three", S4="Four")
HEAD = dict(projp="Proj.", proj="Raw", gtps="Splines", gtks="Smooth.", gtli="Inter.", stukel="Stukel", lecessie="SS", hl="HL", szp="SZ", sz="SZ raw", bagoft="BAGofT", spark="SPARK", giviti="GiViTI", mccg="McCull.", ygn="Yang", po="PO score", brant="Brant", lipsitz="Lipsitz", hlord="Ord.\\ HL", rst="RESET", rstc="Cube", het="Scale", asy="Asym.", imt="IM", osr="OR")
MINSETS = 100                                                                                                            # p-values needed for a rate
fmt = lambda v, d: "--" if v is None or not np.isfinite(v) else f"{0 if abs(v) < .5 * 10 ** -d else v:.{d}f}".replace("-", "$-$")     # no minus sign before a zero
f2, f3 = lambda v: fmt(v, 2), lambda v: fmt(v, 3)
num = lambda v: f"{int(v):,}".replace(",", "{,}")
word = lambda v: ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"][v] if v < 10 else str(v)
binse = lambda p, m: np.sqrt(p * (1 - p) / m) if m else np.nan


def label(c):
    b = dict(H97="J" if c.kind == "quad" else "I", FH13="\\beta").get(c.paper, "C"); v = f"{c.par:.2f}" if c.kind == "quad" else f"{c.par:g}"
    return dict(quad=f"Square, ${b} = {v}$", int=f"Product, ${b} = {v}$", npo=f"Slopes, $\\theta = {v}$", asym="Link, asymmetric", cloglog="Link, cloglog", short="Link, short tails",
                log="Logarithm", nominal="Nominal response").get(c.kind, f"Setting {c.kind[1]}, $C = {v}$")


def read(data, sub, cells):
    C = pd.read_csv(f"{data}/{cells}.csv"); D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{data}/{sub}/c*.csv"))], ignore_index=True)
    if D.duplicated(["cell", "set"]).any() or D.duplicated(["fp_y", "fp_x"]).any():
        raise SystemExit("a data set occurs twice")
    size = lambda d: d.groupby("cell").size().reindex(C.cell).fillna(0).astype(int).to_numpy(); C["made"], C["fitted"] = size(D), size(D[D.fit_ok == 1])
    if (C.made != C.sets).any():
        print("INCOMPLETE:", {int(c): f"{a} of {b}" for c, a, b in zip(C.cell, C.made, C.sets) if a != b})
    return C, D[D.fit_ok == 1]


def with_pearson(data, D):
    """Adds the p-values of the projection test with Pearson residuals and of the tests of published_tests_added.R, computed on the same data sets."""
    Q = pd.concat([pd.read_csv(f) for f in glob.glob(f"{data}/pearson/c*.csv")], ignore_index=True); D = D.merge(Q.rename(columns=dict(fp_y="q_y", fp_x="q_x")), on=["cell", "set"], how="left")
    if ((D.q_y.notna()) & ((D.q_y != D.fp_y) | ((D.q_x - D.fp_x).abs() > 1e-6))).any():
        raise SystemExit("the second pass did not make the same data sets")
    D = D.drop(columns=["q_y", "q_x"]); E = pd.read_csv(f"{os.path.dirname(data)}/published2/all/EX.csv"); E["cell"], E["set"] = E.i // 10000, E.i % 10000          # published_tests_added.py has checked the data sets
    D = D.merge(E[["cell", "set"] + [c for c in E if c.startswith("p_")]], on=["cell", "set"], how="left")
    Y = pd.read_csv(f"{os.path.dirname(data)}/discrete/all/EX.csv"); Y["cell"], Y["set"] = Y.i // 10000, Y.i % 10000          # published_test_discrete.py has checked the data sets
    return D.merge(Y[["cell", "set", "p_ygn"]], on=["cell", "set"], how="left")


def added(f, D):
    """The tests of study d1o on the same data sets; the global test with interactions becomes the version with scaled covariates."""
    E = pd.read_csv(f); E["cell"], E["set"] = E.i // 10000, E.i % 10000; n = len(D); D = D.drop(columns="p_gtli").merge(E[["cell", "set"] + ["p_" + t for t in ["gtli"] + MORE["ord"]]], on=["cell", "set"], how="left"); assert len(D) == n and D.p_rst.notna().mean() > .99
    BIN.extend(MORE["bin"]); ORD.extend(MORE["ord"]); return D


def new_net(f, D):
    """The p-values of the test from another file, for the same data sets."""
    if not f:
        return D
    Q = pd.read_csv(f)[["cell", "set", "fp_y", "p_net"]].rename(columns=dict(p_net="p_new", fp_y="r_y")); n = len(D); D = D.merge(Q, on=["cell", "set"], how="left")
    if len(D) != n or D.p_new.isna().any() or (D.r_y != D.fp_y).any():
        raise SystemExit("the p-values of --net do not belong to these data sets")
    return D.assign(p_net=D.p_new).drop(columns=["p_new", "r_y"])


class Study:
    """The p-values of one paper, {cell: {test: array}}, with its misfit cells (mis) and its cells without misfit (nul)."""

    def __init__(self, C, D, tests):
        self.tests = ["net"] + tests; self.mis = C[C.misfit == 1].assign(o=lambda d: d.kind.map(KINDS.index)).sort_values(["o", "par", "n"]); self.nul = C[C.misfit == 0]
        self.P = {c: {t: g["p_" + t].to_numpy(float) for t in self.tests} for c, g in D.groupby("cell")}

    def adj(self, rng=None, own=False):
        """{(cell, test): size-adjusted power}. rng: on a bootstrap sample of the sets. own: critical values from the sets without
        misfit of the same design only, in place of all sets without misfit of the paper and n."""
        pick = {c: np.arange(len(self.P[c]["net"])) if rng is None else rng.integers(0, len(self.P[c]["net"]), len(self.P[c]["net"])) for c in [*self.mis.cell, *self.nul.cell]}
        take = lambda c, t: self.P[c][t][pick[c]]; out, crit = {}, {}
        for c in self.mis.itertuples():
            base = BASIS.get(c.kind, c.kind); z = self.nul[(self.nul.n == c.n) & ((self.nul.kind == base) | (not own))].cell
            for t in self.tests:
                k = (c.n, base if own else "", t)
                if k not in crit:
                    p = np.concatenate([take(b, t) for b in z]); p = p[np.isfinite(p)]; crit[k] = cut(p) if len(p) >= MINSETS else None
                p = take(c.cell, t); p = p[np.isfinite(p)]; out[(c.cell, t)] = power(p, *crit[k]) if len(p) >= MINSETS and crit[k] else np.nan
        return out

    def rate(self, cells, t):
        p = np.concatenate([self.P[c][t] for c in cells]); p = p[np.isfinite(p)]
        return (float((p <= .05).mean()), len(p)) if len(p) else (np.nan, 0)


def lead(est, bs, cells, t):
    """Mean size-adjusted power of the pretrained test minus that of test t over the cells, with its standard error."""
    x, y = [(c, "net") for c in cells], [(c, t) for c in cells]
    return est[x].mean() - est[y].mean(), float((bs[x].mean(axis=1) - bs[y].mean(axis=1)).std())


def mean(est, cells, t):
    v = est[[(c, t) for c in cells]]; return v.mean() if v.notna().all() else np.nan


def best(est, cells, tests):
    """The published test with the highest mean over the cells, among those that are defined in all of them."""
    return max((t for t in tests if np.isfinite(mean(est, cells, t))), key=lambda t: mean(est, cells, t))


def check(a, M):
    """Rates of published tests next to the printed ones. inside: the difference is at most two of its standard errors."""
    pub = pd.read_csv(a.out + "/external_published.csv"); T = pd.read_csv(BASE + "/results/further/printed_rates_fagerland2013.csv"); rows = []
    T = T[(T.study == "FH13") & (T.level == .05) & T.test.isin(["C10", "Lipsitz"])]; T = T.assign(paper="FH13", kind=T.block.replace("logx", "log"), par=T.par1, test=T.test.map(dict(C10="hlord", Lipsitz="lipsitz")),
                                                                                                  source="Fagerland and Hosmer 2013, " + T.source.str.split(" p").str[0])
    pub = pd.concat([pub, T[["paper", "source", "kind", "par", "n", "test", "pct", "reps"]]], ignore_index=True)
    for sub, cells in (("check", "check_cells"), ("rows", "cells")):
        C, D = read(a.data, sub, cells); C = C[(C.misfit != 0) | (C.paper == "L24")]; D = with_pearson(a.data, D) if sub == "rows" else D
        for c in C.itertuples():
            for r in pub[(pub.paper == c.paper) & (pub.kind == c.kind) & (pub.n == c.n) & ((pub.par - c.par).abs().lt(1e-9) | (pub.par.isna() & pd.isna(c.par)))].itertuples():
                t = dict(stukel="stukel_sum", proj="projp").get(r.test, r.test) if c.paper == "L24" else r.test          # their versions of two tests
                p = D.loc[D.cell == c.cell, "p_" + t].dropna() if "p_" + t in D else []
                if len(p) >= MINSETS:
                    rows.append(dict(run=sub, paper=c.paper, source=r.source, kind=c.kind, par=c.par, n=c.n, test=t, printed=r.pct / 100, reps=r.reps, ours=(p <= .05).mean(), sets=len(p)))
    R = pd.DataFrame(rows); q = (R.printed * R.reps + R.ours * R.sets) / (R.reps + R.sets)
    R["diff"] = R.ours - R.printed; R["band"] = 2 * np.sqrt(q * (1 - q) * (1 / R.reps + 1 / R.sets)); R["inside"] = (R["diff"].abs() <= R.band + 5e-4).astype(int)
    R["used"] = 0
    print(R.groupby(["run", "source", "test"]).agg(rates=("inside", "size"), inside=("inside", "sum"), mean_diff=("diff", "mean"), largest=("diff", lambda v: v.abs().max())).round(3).to_string())
    for nm, s in (("Hos", (R.run == "check") & R.source.str.contains("Hjort")), ("Liu", (R.run == "check") & (R.paper == "L24")), ("Fag", R.paper == "FH13"), ("Proj", (R.paper == "L24") & (R.test == "projp"))):
        M["Check" + nm], M["CheckIn" + nm] = str(int(s.sum())), str(int(R[s].inside.sum())); R.loc[s, "used"] = 1
    M["CheckAll"], M["CheckInAll"] = str(int(R.used.sum())), str(int(R[R.used == 1].inside.sum())); print("printed rates", M["CheckAll"], "within two standard errors", M["CheckInAll"])
    R.round(4).to_csv(a.out + "/external_check.csv", index=False)


def report(paper, key, title, tests, C, D, reps, M, keep):
    """One paper: rows for external.csv (keep), macros (M) and the lines of its block in the table."""
    S = Study(C[C.paper == paper], D, tests); est, own = pd.Series(S.adj()), pd.Series(S.adj(own=True)); rng = np.random.default_rng(11); cells = list(S.mis.cell)
    bs = pd.DataFrame([S.adj(np.random.default_rng(rng.integers(1 << 31))) for _ in range(reps)]); lines = []; ahead = behind = 0
    def line(name, n, vals, b=None, last=""):
        f = f3 if b is None else f2                                                          # powers with two decimals, type I error rates with three
        lines.append([name, str(n)] + [f"\\textbf{{{f(vals[t])}}}" if t == b else f(vals[t]) for t in S.tests] + [last])
    for c in S.mis.itertuples():
        b = best(est, [c.cell], tests); l, s = lead(est, bs, [c.cell], b); ahead += l > 2 * s; behind += l < -2 * s; line(label(c), c.n, {t: est[(c.cell, t)] for t in S.tests}, b, f"{f2(l)} ({f2(s)})")
        for t in S.tests:
            r, m = S.rate([c.cell], t); l, s = lead(est, bs, [c.cell], t) if t != "net" else (np.nan, np.nan)
            keep.append(dict(paper=paper, row="misfit", design=c.kind, strength=c.par, n=c.n, test=t, sets=m, rate=r, rate_se=binse(r, m), adj=est[(c.cell, t)], adj_se=bs[(c.cell, t)].std(), adj_own=own[(c.cell, t)], lead=l, lead_se=s, best=int(t == b)))
    b = best(est, cells, tests); l, s = lead(est, bs, cells, b); lines.append("\\addlinespace"); line("Mean", "", {t: mean(est, cells, t) for t in S.tests}, b, f"{f2(l)} ({f2(s)})")
    M[f"BestPow{key}"] = f3(mean(est, cells, b)); M[f"Best{key}"], M[f"Lead{key}"], M[f"LeadSE{key}"], M[f"Ahead{key}"], M[f"Behind{key}"], M[f"Cells{key}"] = TEXT[b], f3(l), f3(s), word(ahead), word(behind), word(len(cells))
    M[f"LeadOwn{key}"] = f3(mean(own, cells, "net") - mean(own, cells, b)); print(f"\n{paper}: ahead of the best published test of the cell in {ahead}, behind in {behind} of {len(cells)} cells; lead over {b} {l:+.3f} ({s:.3f}), with critical values by design {M[f'LeadOwn{key}']}")
    for t in S.tests:
        v = mean(est, cells, t); r = np.mean([S.rate([c], t)[0] for c in cells]); l, s = lead(est, bs, cells, t) if t != "net" and np.isfinite(v) else (np.nan, np.nan); lev, m = S.rate(S.nul.cell, t)
        keep.append(dict(paper=paper, row="mean", design="all", n="all", test=t, sets=sum(S.rate([c], t)[1] for c in cells), rate=r, adj=v, adj_se=bs[[(c, t) for c in cells]].mean(axis=1).std() if np.isfinite(v) else np.nan, adj_own=mean(own, cells, t), lead=l, lead_se=s, best=int(t == b)))
        for k, g in [((c.kind, c.n), [c.cell]) for c in S.nul.itertuples()] + [(("all", n), list(g.cell)) for n, g in S.nul.groupby("n")] + [(("all", "all"), list(S.nul.cell))]:
            w, j = S.rate(g, t); keep.append(dict(paper=paper, row="no misfit", design=k[0], strength=0, n=k[1], test=t, sets=j, rate=w, rate_se=binse(w, j)))
        M[f"Pow{key}{t.capitalize()}"], M[f"Raw{key}{t.capitalize()}"], M[f"Lev{key}{t.capitalize()}"] = f3(v), f3(r), f3(lev)
    line("Type I error rate", "", {t: S.rate(S.nul.cell, t)[0] for t in S.tests})
    for k, g in S.mis.groupby("kind", sort=False):
        cs = list(g.cell); q = best(est, cs, tests); l, s = lead(est, bs, cs, q); nm = key + MACRO[k]
        M["Kind" + nm], M["KindBest" + nm], M["KindPub" + nm], M["KindLead" + nm], M["KindLeadSE" + nm] = f3(mean(est, cs, "net")), TEXT[q], f3(mean(est, cs, q)), f3(l), f3(s)
        print(f"  {k:8s} pretrained {mean(est, cs, 'net'):.3f}, {q} {mean(est, cs, q):.3f}, lead {l:+.3f} ({s:.3f})")
    return S.mis, est, bs, [f"\\multicolumn{{{4 + len(tests)}}}{{l}}{{\\emph{{{title}}}}} \\\\"] + lines


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/external"); ap.add_argument("--tex", default=BASE + "/paper")
    ap.add_argument("--out", default=BASE + "/results/further"); ap.add_argument("--reps", type=int, default=400); ap.add_argument("--net", default="", help="csv with cell, set and p_net: p-values of the test in place of the stored ones"); ap.add_argument("--more", default="", help="csv of collect_added_tests.py: the added published tests")
    a = ap.parse_args()
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
    C, D = read(a.data, "rows", "cells"); M, keep, rows, both = {}, [], [], []; D = with_pearson(a.data, D); D = new_net(a.net, D); D = added(a.more, D) if a.more else D; head = lambda tests: ["Misfit", "$n$", "DeepGOF-2"] + [HEAD[t] for t in tests] + ["Lead (SE)"]; R2 = []
    mis = C[C.misfit == 1]; M["Sets"], M["Lost"], M["CellsBin"], M["CellsOrd"] = num(C.made.sum()), num((C.made - C.fitted).sum()), word(int((mis.K == 2).sum())), word(int((mis.K > 2).sum()))
    for p in PAPERS:
        m, est, bs, lines = report(*p, C, D, a.reps, M, keep)
        if p[3] is BIN:
            rows += (["\\midrule"] if rows else []) + lines; both.append((m, est, bs))
        else:
            R2 += (["\\midrule"] if R2 else []) + lines
    # the binary designs of both papers together: means by type of misfit, lowest power of every test, how often a published test is the best
    m, est, bs = (pd.concat([b[k] for b in both], axis=ax) for k, ax in ((0, 0), (1, 0), (2, 1))); print()
    for nm, kinds in TYPES:
        cs = list(m.cell if kinds is None else m[m.kind.isin(kinds)].cell); q = best(est, cs, BIN); l, s = lead(est, bs, cs, q)
        M["Type" + nm], M["TypeBest" + nm], M["TypePub" + nm], M["TypeLead" + nm], M["TypeLeadSE" + nm], M["TypeCells" + nm] = f3(mean(est, cs, "net")), TEXT[q], f3(mean(est, cs, q)), f3(l), f3(s), word(len(cs))
        print(f"binary, {nm:11s} {len(cs):2d} cells: " + ", ".join(f"{t} {mean(est, cs, t):.3f}" for t in ["net"] + BIN if np.isfinite(mean(est, cs, t))) + f"; lead over {q} {l:+.3f} ({s:.3f})")
    first = [best(est, [c], BIN) for c in m.cell]; over = [lead(est, bs, [c], b) for c, b in zip(m.cell, first)]
    M["BehindBin"], M["ShortMean"], M["ShortMax"] = word(sum(l < -2 * s for l, s in over)), f3(-np.mean([l for l, _ in over])), f3(-min(l for l, _ in over))
    for t in ["net"] + BIN:
        v = est[[(c, t) for c in m.cell]].dropna(); M["Low" + t.capitalize()] = f3(v.min()); M["First" + t.capitalize()] = word(first.count(t)); print(f"{t}: lowest power {v.min():.3f}, best published test in {first.count(t)} of {len(first)} cells")
    M["FirstTests"] = word(len(set(first))); M["LowFirstMax"] = f3(max(float(M["Low" + t.capitalize()]) for t in set(first))); E = pd.DataFrame(keep); E.round(5).to_csv(a.out + "/external.csv", index=False)
    v = E[(E.row == "no misfit") & (E.design == "all") & (E.n != "all")]
    for t in dict.fromkeys(["net"] + BIN + ORD):
        q = v[v.test == t].rate.dropna(); M["LevMin" + t.capitalize()], M["LevMax" + t.capitalize()] = f3(q.min()), f3(q.max())
    if a.more:                                                             # the added tests have tables of their own
        old = len(BIN) - len(MORE["bin"]); cut_off = lambda r, u, last: r if isinstance(r, str) and "multicolumn" not in r else [r[k] for k in u] + [r[-1]] * last if not isinstance(r, str) else r.replace(f"{{{4 + len(BIN)}}}{{l}}", f"{{{len(u) + last}}}{{l}}")
        u = [0, 1, 2] + list(range(3 + old, 3 + len(BIN))); table(a.tex + "/tables/bf_external_more.tex", [head(BIN)[k] for k in u], [cut_off(r, u, 0) for r in rows], "lr" + "c" * (len(u) - 2))
        u = list(range(3 + old)); rows = [cut_off(r, u, 1) for r in rows]; del BIN[old:]
        old, wide = len(ORD) - len(MORE["ord"]), 4 + len(ORD); names = lambda r, w: r.replace(f"{{{wide}}}{{l}}", f"{{{w}}}{{l}}") if isinstance(r, str) else r
        u = [0, 1, 2] + list(range(3 + old, 3 + len(ORD))); table(a.tex + "/tables/bf_external_ord_more.tex", [head(ORD)[k] for k in u], [names(r, len(u)) if isinstance(r, str) else [r[k] for k in u] for r in R2], "lr" + "c" * (len(u) - 2))
        u = list(range(3 + old)); R2 = [names(r, len(u) + 1) if isinstance(r, str) else [r[k] for k in u] + [r[-1]] for r in R2]; del ORD[old:]
    table(a.tex + "/tables/bf_external.tex", head(BIN), rows, "lr" + "c" * (2 + len(BIN))); table(a.tex + "/tables/bf_external_ord.tex", head(ORD), R2, "lr" + "c" * (2 + len(ORD)))
    E["cell"] = E.design + " " + E.strength.map(lambda u: "" if pd.isna(u) else f"{u:g}") + " n=" + E.n.astype(str)
    for p in PAPERS:
        for w, c in (("misfit", "adj"), ("misfit", "rate"), ("mean", "adj"), ("mean", "rate"), ("no misfit", "rate")):
            print(f"\n{p[0]}, {w}, {'size-adjusted power' if c == 'adj' else 'share of p <= .05'}\n" + E[(E.paper == p[0]) & (E.row == w)].pivot_table(index="cell", columns="test", values=c, sort=False).round(3).to_string())
    print(); check(a, M)
    with open(a.tex + "/tables/numbers_bf_external.tex", "w", encoding="utf-8", newline="\n") as h:
        h.write("% written by code/other_designs.py\n" + "".join(f"\\newcommand{{\\bfExt{k}}}{{{v}}}\n" for k, v in M.items()))
    print(len(M), "macros;", len(E), "rows in external.csv")


if __name__ == "__main__":
    main()
