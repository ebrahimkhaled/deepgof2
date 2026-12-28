"""tables_added_tests.py -- what the added published tests and the other form of the kernel test change in the evaluation.

Usage: python tables_added_tests.py [--conf ../work/added/confirm] [--before ../work/before] [--spec data/added/final/spec_conf_no.json]
                             [--rows data/added/final/rows] [--out ../work/added/added.csv] [--tex FOLDER]
 1 the leads over the best published test with and without the added tests, and the best test of both lists
 2 the kernel test without the terms i = j (first evaluation) and with them: type I error rate and size-adjusted power by pool and model
 3 the added score tests with their other reference distribution: type I error rate and size-adjusted power, mean of the four pools
 4 an analyst who knows the type of the misfit and always takes the published test with the highest power for this type, pool and model: mean over the types,
   and the lead of the test over this analyst (standard error from --reps bootstrap samples of the data sets, critical values computed again)
Writes added.csv and <tex>/tables/numbers_bf_added.tex (macros bfAdd...)."""
import argparse
import json
import os

import numpy as np
import pandas as pd

from names import TYPES
from report import BIN, ORD, Pool, cut, load
from report import power as rate
from tables_main import TEXT

NAMES = dict(p2="Basic", p3="Broad", p5="Held", PE="Text")
FAMILY = dict(bin="Bin", ord="Ord")
ADDED = ["rst", "rstc", "het", "asy", "imt", "osr"]
f3 = lambda v: f"{v:.3f}".replace("-", "$-$")


def by_type(P, rng=None):
    """{type: {test: size-adjusted power, mean over the sample sizes}} of a Pool; rng: on a bootstrap sample of the data sets"""
    out, drawn = {}, {}
    for n, t, _, mis, nul in P.cells:
        size = len(next(iter(nul.values())))
        if n not in drawn:
            drawn[n] = np.arange(size) if rng is None else rng.integers(0, size, size)
        size = len(next(iter(mis.values())))
        pick = np.arange(size) if rng is None else rng.integers(0, size, size)
        for m in P.tests:
            x, y = nul[m][drawn[n]], mis[m][pick]
            x, y = x[np.isfinite(x)], y[np.isfinite(y)]
            if len(x) >= 20 and len(y) >= 2:
                out.setdefault(t, {}).setdefault(m, []).append(rate(y, *cut(x)))
    return {t: {m: np.mean(v) for m, v in d.items()} for t, d in out.items()}


def knows_type(D, fam, reps):
    """mean power of the test and of the analyst who knows the type, their difference, its standard error and the tests that the analyst takes"""
    pub = [m for m in (BIN if fam == "bin" else ORD) if "p_" + m in D and D["p_" + m].notna().sum() > 50]
    P, rng = Pool(D, ["N"] + pub), np.random.default_rng(21)
    e = by_type(P)
    best = {t: max((m for m in pub if m in e[t]), key=lambda m: e[t][m]) for t in e}
    mean = lambda x: (np.mean([x[t]["N"] for t in best]), np.mean([x[t][best[t]] for t in best]))
    ours, analyst = mean(e)
    d = [mean(by_type(P, rng)) for _ in range(reps)]
    return ours, analyst, ours - analyst, np.std([x - y for x, y in d], ddof=1), {TYPES[t]: m for t, m in best.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", default="../work/added/confirm")
    ap.add_argument("--before", default="../work/before")
    ap.add_argument("--spec", default="data/added/final/spec_conf_no.json")
    ap.add_argument("--rows", default="data/added/final/rows")
    ap.add_argument("--out", default="../work/added/added.csv")
    ap.add_argument("--tex", default="")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--score", default="data/added/score")
    a = ap.parse_args()
    M, R = {}, []

    # 1 leads
    get = lambda folder: (lambda D: D[(D.by == "all") & (D.a == "N") & (D.best == 1)].set_index(["pool", "fam"]))(pd.read_csv(folder + "/no/LEADS.csv"))
    new, old = get(a.conf), get(a.before)
    drop = {f: [] for f in FAMILY}
    first = {f: [] for f in FAMILY}
    for (pool, fam), r in new.iterrows():
        o = old.loc[(pool, fam)]
        R.append(dict(part="lead", pool=pool, fam=fam, test=r.b, before=o.b, lead=r.lead, se=r.se, lead_before=o.lead, change=r.lead - o.lead))
        drop[fam].append(o.lead - r.lead)
        first[fam].append(r.b)
        M[f"Lead{NAMES[pool]}{FAMILY[fam]}Before"] = f3(o.lead)
        M[f"Best{NAMES[pool]}{FAMILY[fam]}Before"] = TEXT[o.b]
    for fam, nm in FAMILY.items():
        M["DropMin" + nm], M["DropMax" + nm] = f3(min(drop[fam])), f3(max(drop[fam]))
        M["Beaten" + nm] = ["none", "one", "two", "three", "four"][sum(t in ADDED for t in first[fam])]

    # the score test against an unequal scale on this type of misfit, and two of the added tests on the new kinds
    D = pd.read_csv(a.conf + "/no/LEADS.csv")
    q = D[(D.by == "type") & (D.group == "scale") & (D.a == "N") & (D.b == "het")]
    o, b = q[q.fam == "ord"], q[q.fam == "bin"]
    M["ScaleOrdMin"], M["ScaleOrdMax"] = f3(-o.lead.max()), f3(-o.lead.min())
    M["ScaleBinMax"], M["ScaleBinSE"] = f3(b.lead.abs().max()), f3(b.se.max())
    print(q[["pool", "fam", "adj_a", "adj_b", "lead", "se"]].round(4).to_string(index=False))
    K = pd.read_csv(os.path.dirname(a.out) + "/new kinds and published tests.csv")
    K = K[(K.pool == "conf1") & (K.kind == "mean") & (K.strength == "all")].set_index(["fam", "test"]).power
    for t in ("imt", "het"):
        M[f"New{t.capitalize()}Bin"], M[f"New{t.capitalize()}Ord"] = f3(K["bin", t]), f3(K["ord", t])

    # computing time of all added score tests together
    sec = pd.concat([pd.read_csv(f"{a.score}/{f}.csv", usecols=["sec"]) for f in ("p2", "p3", "p5_2", "p5_ord", "PE")])["sec"]
    M["TimeMax"] = f"{np.ceil(sec.max() * 10) / 10:.1f}"
    print("seconds for all added score tests: median", round(sec.median(), 3), "largest", round(sec.max(), 2))

    # 2 and 3 from the p-values
    kernel, other = [], []
    for q in json.load(open(a.spec, encoding="utf-8")):
        path = q["arms"]["mmd"]
        D = load(dict(q, arms={"V": path, "U": path + "u"}, rivals=[]))
        E = pd.read_csv(f"{a.rows}/{q['pool']}.csv")
        D = D.merge(E[["file"] + [f"p_{t}{s}" for t in ADDED for s in ("", "x")]], on="file", how="left")
        for fam in FAMILY:
            g = D[D.fam == fam]
            tests = ["U", "V"] + [t + s for t in ADDED if fam == "ord" or t != "asy" for s in ("", "x")]
            power = Pool(g, tests).adj()
            nul = g[g.label == 0]
            for t in tests:
                p = nul["p_" + t].dropna()
                (kernel if t in "UV" else other).append(dict(pool=q["pool"], fam=fam, test=t, level=(p <= .05).mean(), sets=len(p), power=power[t]))
    # 4 the analyst who knows the type
    known = []
    for q in json.load(open(a.spec, encoding="utf-8")):
        D = load(dict(q, arms={"N": q["arms"]["N"]}))
        for fam, nm in FAMILY.items():
            ours, analyst, d, se, best = knows_type(D[D.fam == fam], fam, a.reps)
            known.append(dict(part="analyst who knows the type", pool=q["pool"], fam=fam, power=analyst, ours=ours, lead=d, se=se, test=json.dumps(best)))
            M[f"Known{NAMES[q['pool']]}{nm}"], M[f"KnownLead{NAMES[q['pool']]}{nm}"], M[f"KnownSE{NAMES[q['pool']]}{nm}"] = f3(analyst), f3(d), f3(se)
    known = pd.DataFrame(known)
    for fam, nm in FAMILY.items():
        k = known[known.fam == fam]
        M["KnownLeadMin" + nm], M["KnownLeadMax" + nm], M["KnownMin" + nm], M["KnownMax" + nm] = f3(k.lead.min()), f3(k.lead.max()), f3(k.power.min()), f3(k.power.max())
    M["KnownSEMax"], M["KnownAhead"] = f3(known.se.max()), ["none", "one", "two", "three", "four", "five", "six", "seven", "eight"][int((known.lead > 2 * known.se).sum())]
    kernel, other = pd.DataFrame(kernel), pd.DataFrame(other)
    for fam, nm in FAMILY.items():
        u, v = (kernel[(kernel.fam == fam) & (kernel.test == t)] for t in "UV")
        M["KernelLev" + nm + "Max"], M["KernelPow" + nm], M["KernelNew" + nm] = f3(u.level.max()), f3(u.power.mean()), f3(v.power.mean())
        M["KernelNewLev" + nm + "Min"], M["KernelNewLev" + nm + "Max"] = f3(v.level.min()), f3(v.level.max())
    mean = other.groupby(["fam", "test"], sort=False).agg(level_min=("level", "min"), level_max=("level", "max"), power=("power", "mean")).reset_index()
    print(pd.DataFrame(R).round(4).to_string(index=False))
    print(kernel.round(4).to_string(index=False))
    print(mean.round(4).to_string(index=False))
    print(known.drop(columns="part").round(4).to_string(index=False))
    pd.concat([pd.DataFrame(R), kernel.assign(part="kernel test, U without and V with the terms i = j"), mean.assign(part="reference distributions; x: the other one"), known]).round(5).to_csv(a.out, index=False)
    if a.tex:
        with open(a.tex + "/tables/numbers_bf_added.tex", "w", encoding="utf-8", newline="\n") as h:
            h.write("% written by code/tables_added_tests.py -- do not edit by hand\n" + "".join(f"\\newcommand{{\\bfAdd{k}}}{{{v}}}\n" for k, v in M.items()))
    print(len(M), "macros")


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    main()
