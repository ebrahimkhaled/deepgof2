"""tables_appendix.py -- tables of the online appendix.

Usage: python tables_appendix.py [--main N] [--tex ../paper] PART=PATH ...
  choice=on     versions of the network on the development pools: the files pick.json of the screens
  conf=DIR      folder with no/{LEVEL,POWER,LEADS}.csv of report.py --kinds
  spec=FILE     the spec of the confirmation (as generated), for the breakdown of the textbook pool by data set
  check=DIR     folder with theory*/CHECK_slopes.csv and theory0*/CHECK_zero.csv of theory_check.py
  local=FILE    local_power.csv of local_power.py
Writes <tex>/tables/bf_{choice,byn,kinds_broad,kinds_basic,bydata,single,check}.tex and numbers_bf_appendix.tex. The macros of the
parts that are not named are kept from the file that exists.
"""
import argparse, glob, json, os, re
import numpy as np
import pandas as pd

from report import NS, Pool, cut, load
from tables_main import BASE, BIN, FAMS, NAME, ORD, POOLS, TEXT, f2, f3, table

D = "data"
KIND = {"quad": "quadratic", "log": "logarithm", "sqrt": "square root", "step": "step", "hinge": "hinge", "sine": "sine", "int": "product", "catint": "binary product",
        "int3": "three-way product", "probit": "probit", "cloglog": "complementary log-log", "loglog": "log-log", "cauchit": "Cauchy", "aranda": "Aranda-Ordaz", "flip": "label flips",
        "npo": "one slope", "npom": "mixed slopes", "scale": "scale", "mixture": "mixture"}
GROUPS = [("Smooth", ["quad", "log", "sqrt", "step", "hinge", "sine"]), ("Interaction", ["int", "catint", "int3"]), ("Link", ["probit", "cloglog", "loglog", "cauchit", "aranda", "flip"]),
          ("Non-proportional odds", ["npo", "npom"]), ("Scale", ["scale"]), ("Mixture", ["mixture"])]
num = lambda v: f"{int(v):,}".replace(",", "{,}")
sgn = lambda v: f"{v:+.3f}".replace("-", "$-$")


def read_pick(f):
    """{version: (mean power, difference from the first version, its standard error)} from the printed table of compare_forms.py."""
    out = {}
    for s in open(f, encoding="utf-8"):
        m = re.match(r"(\w+)\s+(?:[\d.]+ \([\d.]+\) )+\| ([\d.]+) ([+-][\d.]+) \(([\d.]+)\)", s)
        if m:
            out[m.group(1)] = tuple(float(v) for v in m.groups()[1:])
    return out


def choice(a, M):
    """Every version against the reference of its block (its first row)."""
    blocks = [("Form of the network, five epochs on 404{,}678 data sets", ["final/final/pick.txt"], [("PM", "One joint place for all squares and products"), ("PV", "The same with the factor $1 - 2\\Flog$ (chosen)"),
               ("PN", "Scale of a direction depends on its information"), ("PG", "More heads with fewer directions each"), ("PH", "128 units and four layers")]),
              ("Training, eight epochs on 20\\% of a part of the data", ["s9_in/s9/pick.txt", "s11_in/s11/pick.txt"], [("d63", "Chosen form, 63 draws, learning rate $1.46 \\times 10^{-3}$"), ("d255", "255 draws"), ("lr2", "Twice the learning rate (chosen)"),
               ("h3", "Places for products of three covariates"), ("qv", "Both joint places")]),
              ("The same, twice the learning rate", ["s13_in/s13/pick.txt"], [("lr2", "Reference"), ("lr4", "Four times the learning rate"), ("real", "Real covariates only"), ("nce", "Two more epochs with 199 draws"), ("pow", "Two more epochs that maximize power")])]
    rows = []
    for title, files, arms in blocks:
        q = {}
        for f in files:
            q.update({k: v for k, v in read_pick(f"{D}/{f}").items() if k not in q})
        rows += (["\\midrule"] if rows else []) + [f"\\multicolumn{{4}}{{l}}{{\\emph{{{title}}}}} \\\\"]
        for i, (k, t) in enumerate(arms):
            rows.append([t, f3(q[k][0])] + (["--", "--"] if i == 0 else [sgn(q[k][1]), f3(q[k][2])]))
    table(a.tex + "/tables/bf_choice.tex", ["Version", "Power", "Change", "SE"], rows, "lccc")


def confirm(a, d, M):
    L, W, Q = (pd.read_csv(f"{d}/no/{k}.csv") for k in ("LEVEL", "POWER", "LEADS")); m0 = a.main
    L["level"] = (L.level * L.sets).round() / L.sets                                    # the exact share, not five decimals of it
    have = [p for p in POOLS if p[0] in set(L.pool)]; rows = []
    for f in FAMS:
        rows.append(f"\\multicolumn{{{1 + 3 * len(have)}}}{{l}}{{\\emph{{{f[1]} models}}}} \\\\")
        for n in NS:
            r = [f"$n = {n}$"]
            for p in have:
                l = L[(L.pool == p[0]) & (L.fam == f[0]) & (L.test == m0) & (L.n.astype(str) == str(n))]; w = W[(W.pool == p[0]) & (W.fam == f[0]) & (W.test == m0) & (W.by == "n") & (W.group.astype(str) == str(n))]
                q = Q[(Q.pool == p[0]) & (Q.fam == f[0]) & (Q.a == m0) & (Q.by == "n") & (Q.group.astype(str) == str(n)) & (Q.best_all == 1)]
                r += [f3(l.level.iloc[0]) if len(l) else "--", f2(w.adj.iloc[0]) if len(w) else "--", f"{f2(q.lead.iloc[0])} ({f2(q.se.iloc[0])})" if len(q) else "--"]
            rows.append(r)
    g = "& " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{p[1]}}}" for p in have) + " \\\\ " + " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(have)))
    table(a.tex + "/tables/bf_byn.tex", [""] + ["Error", "Power", "Lead (SE)"] * len(have), rows, "l" + "ccc" * len(have), g)
    K = Q[(Q.by == "kind") & (Q.a == m0) & (Q.best == 1)]
    for pool, nm in (("p3", "broad"), ("p2", "basic")):
        rows = []; k = K[K.pool == pool]
        for f in FAMS:
            rows += (["\\midrule"] if rows else []) + [f"\\multicolumn{{6}}{{l}}{{\\emph{{{f[1]} models}}}} \\\\"]
            for t, subs in GROUPS:
                q = k[(k.fam == f[0]) & k.group.isin(subs)].set_index("group")
                if not len(q):
                    continue
                rows.append(f"\\multicolumn{{6}}{{l}}{{{t}}} \\\\")
                for s in subs:
                    if s in q.index:
                        r = q.loc[s]; rows.append(["\\quad " + KIND[s], num(r.sets), f3(r.adj_a), NAME[r.b], f3(r.adj_b), f"{sgn(r.lead)} ({f3(r.se)})"])
        table(a.tex + f"/tables/bf_kinds_{nm}.tex", ["Kind", "Sets", "Pretrained", "Best published test", "Power", "Lead (SE)"], rows, "lrclcc")
        if len(k):
            q = k.sort_values("lead"); M["Kinds" + nm.capitalize()] = str(len(k)); M["KindsAhead" + nm.capitalize()] = str(int((k.lead > 2 * k.se).sum())); M["KindsBehind" + nm.capitalize()] = str(int((k.lead < -2 * k.se).sum()))
            print(nm, "lowest leads:", [(r.fam, r.group, r.b, round(r.lead, 3), round(r.se, 3)) for r in q.head(5).itertuples()])
    w = W[W.by == "all"].set_index(["pool", "fam", "test"]).adj; rows = []
    tests = [m0 + str(k) for k in range(1, 6)]
    if all((have[0][0], "bin", t) in w.index for t in tests):
        for t, tt in [(m0, "Five networks")] + [(t, f"Network {t[1:]}") for t in tests]:
            rows.append([tt] + [f3(w[(p[0], f[0], t)]) for p in have for f in FAMS])
        rows += ["\\midrule", ["Gain"] + [sgn(w[(p[0], f[0], m0)] - np.mean([w[(p[0], f[0], t)] for t in tests])) for p in have for f in FAMS]]
        g = "& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{p[1]}}}" for p in have) + " \\\\ " + " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(have)))
        table(a.tex + "/tables/bf_single.tex", [""] + [f[1] for _ in have for f in FAMS], rows, "l" + "c" * (2 * len(have)), g)
        G = [w[(p[0], f[0], m0)] - np.mean([w[(p[0], f[0], t)] for t in tests]) for p in have for f in FAMS]; M["GainMin"], M["GainMax"] = f3(min(G)), f3(max(G))


def pairs(spec, M, m0):
    """The leads over the best published tests when both tests are taken on the data sets on which both have a p-value."""
    from report import TYPES
    TT = dict(p2="Basic", p3="Broad", p5="Held", PE="Text"); d = []
    for q in json.load(open(spec, encoding="utf-8")):
        X = load(q)
        for f in FAMS:
            g = X[X.fam == f[0]]; tests = [c for c in (BIN if f[0] == "bin" else ORD) if "p_" + c in g and g["p_" + c].notna().sum() > 50]; P = Pool(g, [m0] + tests)
            for t in [0] + sorted({c[1] for c in P.cells}):
                pick = (lambda n, u, t=t: u == t) if t else None; e = P.adj(pick=pick); b = max(tests, key=lambda c: np.nan_to_num(e[c], nan=-1))
                h = g[g["p_" + b].notna() & g["p_" + m0].notna()]; e2 = Pool(h, [m0, b]).adj(pick=pick); d.append(abs((e2[m0] - e2[b]) - (e[m0] - e[b])))
                if not t and q["pool"] in ("p2", "p3") and f[0] == "bin":
                    M[f"LeadPair{TT[q['pool']]}Bin"] = f3(e2[m0] - e2[b])
                print(q["pool"], f[0], TYPES[t] if t else "all", b, round(e[m0] - e[b], 4), round(e2[m0] - e2[b], 4))
    M["LeadPairMax"] = f3(max(d))


def bydata(a, spec, M):
    """The textbook pool by data set: the critical values stay those of the whole pool at the same n."""
    q = next(q for q in json.load(open(spec, encoding="utf-8")) if q["pool"] in ("PE", "PL")); X = load(q); m0 = a.main
    t = pd.read_csv(f"{D}/res_e/TASKS_{q['pool']}.csv")[["file", "set"]]; X = X.merge(t, on="file", how="left"); assert X.set.notna().all()
    rng = np.random.default_rng(5); rows = []
    for f in FAMS:
        g = X[X.fam == f[0]].reset_index(drop=True); tests = [c for c in (BIN if f[0] == "bin" else ORD) if "p_" + c in g and g["p_" + c].notna().sum() > 50]
        e = Pool(g, tests).adj(); best = max(tests, key=lambda c: e[c])
        def hits(i):                                                           # rejection chance of every set with a misfit, for the sets with numbers i
            h = g.iloc[i]; out = {}
            for c in (m0, best):
                p = h["p_" + c].to_numpy(float); r = np.full(len(h), np.nan)
                for n in NS:
                    nul = p[(h.n == n).to_numpy() & (h.label == 0).to_numpy()]; nul = nul[np.isfinite(nul)]; s = (h.n == n).to_numpy() & (h.label == 1).to_numpy() & np.isfinite(p)
                    if len(nul) >= 20 and s.any():
                        v, z = cut(nul); r[s] = np.where(p[s] < v, 1.0, np.where(p[s] == v, z, 0.0))
                out[c] = r
            return h, out
        h, o = hits(np.arange(len(g))); both = np.isfinite(o[m0]) & np.isfinite(o[best]); base = pd.DataFrame(dict(set=h.set, a=o[m0], b=o[best]))[both].groupby("set").mean()
        cells = list(g.groupby(["n", "type", "label", "set"], dropna=False).indices.values()); bs = []
        for _ in range(a.reps):
            h, o = hits(np.concatenate([rng.choice(c, len(c)) for c in cells])); ok = np.isfinite(o[m0]) & np.isfinite(o[best]); x = pd.DataFrame(dict(set=h.set, d=o[m0] - o[best]))[ok].groupby("set").d.mean(); bs.append(x)
        se = pd.DataFrame(bs).std(); lev = g[g.label == 0].groupby("set")["p_" + m0].apply(lambda p: (p <= .05).mean()); cnt = g[g.label == 1].groupby("set").size()
        rows += (["\\midrule"] if rows else []) + [f"\\multicolumn{{6}}{{l}}{{\\emph{{{f[1]} models; best published test: {TEXT[best].removeprefix('the ')}}}}} \\\\"]
        for s in sorted(base.index, key=str.lower):
            rows.append(["\\texttt{" + s.replace("_", "\\_") + "}", num(cnt[s]), f3(lev.get(s, np.nan)), f3(base.a[s]), f3(base.b[s]), f"{sgn(base.a[s] - base.b[s])} ({f3(se[s])})"])
        d = base.a - base.b; M["DataSets" + f[2]] = str(len(d)); M["DataAhead" + f[2]] = str(int((d > 2 * se[d.index]).sum())); M["DataBehind" + f[2]] = str(int((d < -2 * se[d.index]).sum()))
        if f[0] == "bin" and "p_L" in g:
            M["BreastN"], M["BreastLev"] = f3(lev["BreastCancer"]), f3((g[(g.label == 0) & (g.set == "BreastCancer")].p_L <= .05).mean())
        print(f[1], "ahead by 2 SE on", M["DataAhead" + f[2]], "of", len(d), "behind on", M["DataBehind" + f[2]], list(d[d < -2 * se[d.index]].index))
    table(a.tex + "/tables/bf_bydata.tex", ["Data set", "Sets", "Error", "Pretrained", "Best published", "Lead (SE)"], rows, "lrcccc")


def check(a, d, M):
    """Type I error rate of trained networks and of networks with random weights, by sample size; mean over the five networks of a kind,
    which see the same data sets."""
    col = "q05" if a.main == "L" else "p05"; T = []
    for part, f in [(s, f) for s in ("slopes", "zero") for f in glob.glob(f"{d}/*/CHECK_{s}.csv")]:
        q = pd.read_csv(f); q["kind"] = np.where(q.net.str.startswith("random"), "random", "trained"); q["part"] = part; T.append(q)
    T = pd.concat(T, ignore_index=True); rows = []; cols = [(s, K, k) for s in ("slopes", "zero") for K in (2, 4) for k in ("trained", "random")]
    for n in sorted(T.n.unique()):
        r = [num(n)]
        for s, K, k in cols:
            r.append(f3(T[(T.n == n) & (T.part == s) & (T.K == K) & (T.kind == k)][col].mean()))
        rows.append(r)
    g = "& \\multicolumn{4}{c}{Random slopes} & \\multicolumn{4}{c}{All slopes zero} \\\\ \\cmidrule(lr){2-5} \\cmidrule(lr){6-9} & \\multicolumn{2}{c}{$K = 2$} & \\multicolumn{2}{c}{$K = 4$} & \\multicolumn{2}{c}{$K = 2$} & \\multicolumn{2}{c}{$K = 4$} \\\\ \\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9}"
    table(a.tex + "/tables/bf_check.tex", ["$n$"] + ["Trained", "Random"] * 4, rows, "r" + "c" * 8, g)
    m = int(T.sets.min()); M["CheckSets"] = num(m); M["CheckSE"] = f3(np.sqrt(.05 * .95 / m)); z = T.groupby(["part", "K", "n", "kind"])[col].mean()
    for k in ("trained", "random"):
        v = z.xs(k, level="kind"); big = v[v.index.get_level_values("n") >= 400]
        M["Check" + k.capitalize() + "Min"], M["Check" + k.capitalize() + "Max"] = f3(v.min()), f3(v.max()); M["Check" + k.capitalize() + "LargeMin"], M["Check" + k.capitalize() + "LargeMax"] = f3(big.min()), f3(big.max())
    for s, nm in (("slopes", "Slopes"), ("zero", "Zero")):
        for k in ("trained", "random"):
            v = z.xs(s, level="part").xs(k, level="kind"); w = v.index.get_level_values("n")
            for tag, q in (("", v), ("Large", v[w >= 400])):
                M[f"Check{nm}{k.capitalize()}{tag}Min"], M[f"Check{nm}{k.capitalize()}{tag}Max"] = f3(q.min()), f3(q.max())
    for n, c in ((50, "Fifty"), (100, "Hundred")):
        for K, b in ((2, "Bin"), (4, "Ord")):
            M[f"CheckZeroTrained{b}{c}"] = f3(z[("zero", K, n, "trained")])
    M["CheckNMax"] = num(T.n.max())
    u = T.groupby(["kind", "n"]).dU_scaled.mean().unstack(0); print(z.unstack("kind").round(4).to_string()); print("largest block of U(fit) - U(truth) times root n:\n", u.round(2).to_string())


def local(a, f, M):
    """Power against misfits whose size falls like n^(-1/2), next to the score test of the true term."""
    q = pd.read_csv(f); ns = sorted(q.n.unique()); NM = {"quad": "Square", "inter": "Product", "npo": "Unequal slopes", "scale": "Unequal scale"}; rows = []
    for K in (2, 4):
        for k in ("quad", "inter", "npo", "scale"):
            g = q[(q.K == K) & (q.kind == k)].set_index("n")
            if len(g):
                rows.append([f"{NM[k]}, $K = {K}$"] + [f3(g[a.main][n]) if n in g.index else "" for n in ns] + [f3(g.term[n]) if n in g.index else "" for n in ns])
    c = len(ns); g = f"& \\multicolumn{{{c}}}{{c}}{{Pretrained test, $n$}} & \\multicolumn{{{c}}}{{c}}{{Score test of the true term, $n$}} \\\\ \\cmidrule(lr){{2-{c + 1}}} \\cmidrule(lr){{{c + 2}-{2 * c + 1}}}"
    table(a.tex + "/tables/bf_local.tex", ["Misfit"] + [num(n) for n in ns] * 2, rows, "l" + "c" * (2 * c), g)
    w = q[(q.n >= 400) & (q.kind != "scale")].groupby(["K", "kind"])[a.main].agg(lambda v: v.max() - v.min()); M["LocalSets"] = num(int(round(q.sets.max(), -2))); M["LocalSE"] = f3(.5 / np.sqrt(q.sets.min())); M["LocalRange"] = f3(w.max())
    print(q.round(3).to_string()); print("largest less smallest power for n of 200 or more:\n", w.round(3).to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--main", default="N"); ap.add_argument("--tex", default=BASE + "/paper"); ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("parts", nargs="+"); a = ap.parse_args(); P = dict(p.split("=", 1) for p in a.parts)
    f = a.tex + "/tables/numbers_bf_appendix.tex"
    M = dict(re.findall(r"\\newcommand\{\\bf(\w+)\}\{(.*)\}", open(f, encoding="utf-8").read())) if os.path.exists(f) else {}
    if "choice" in P:
        choice(a, M)
    if "conf" in P:
        confirm(a, P["conf"], M)
    if "spec" in P:
        bydata(a, P["spec"], M); pairs(P["spec"], M, a.main)
    if "check" in P:
        check(a, P["check"], M)
    if "local" in P:
        local(a, P["local"], M)
    with open(f, "w", encoding="utf-8", newline="\n") as h:
        h.write("% written by code/tables_appendix.py\n" + "".join(f"\\newcommand{{\\bf{k}}}{{{v}}}\n" for k, v in M.items()))
    print(len(M), "macros")


if __name__ == "__main__":
    main()
