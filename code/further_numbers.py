"""further_numbers.py -- further numbers of Sections 6 and 7 and of the online appendix.

Usage: python further_numbers.py [--final data/final] [--tex ../paper] [--out ../results/further/review.csv] [--reps 200]

Everything comes from the stored p-values of the evaluation; nothing is simulated again.
 1 all published tests together, corrected for their number: every test runs at one common type I error rate, with its own critical
   values, and this rate is chosen so that at least one test rejects in 5% of the data sets without misfit of the same pool, model and n.
   BAGofT, which ran on a sample, is left out; on that sample the leads are computed with and without it.
 2 lead by the number of covariate columns in binary models at strengths of the misfit that occur for every number of columns, with
   equal weight for the types (from four columns on most ranges are doubled).
 3 the fully trained direct network on the data sets of the ablation table, also with the order of the categories reversed.
 4 the version with nothing learned against the single networks of the test, simulated and real covariates.
 5 designs without misfit in which all slopes are zero and there are more than 0.06 parameters per observation.
 6 standard errors of the leads with real covariates when whole source data sets are resampled.
 7 real responses: detection and false alarms with the leverage factor, and the test that is told the term where that term is the main misfit.
 8 type I error rates at the 10% and 20% level.
 9 wrong links: ordinal models against the test of Yang et al. without the responses moved to a wrong category, and the Cauchy link in
   binary models against the score test of Stukel.
Writes the csv file and tables/numbers_bf_review.tex.
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
from names import NS, SUBS, TYPES
from report import BIN, ORD, Pool, cut, load, rd

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
POOLS = dict(p2="Basic", p3="Broad", p5="Held", PE="Text"); FAM = dict(bin="Bin", ord="Ord"); f3 = lambda v: f"{v:.3f}".replace("-", "$-$"); f2 = lambda v: f"{v:.2f}".replace("-0.00", "0.00").replace("-", "$-$")
PUB = {"bin": [t for t in BIN if t != "bagoft"], "ord": [t for t in ORD if t != "brant_gofcat"]}


def reject(nul, mis):
    """Rejections (0 to 1) of mis at the 5% critical value of nul."""
    c, g = cut(nul); return (mis < c) + g * (mis == c)


def smallest(nul, x):
    """For every row of x the smallest type I error rate at which one of the tests rejects it, each test with the critical values of nul."""
    out = np.full(len(x), np.nan)
    for k in range(nul.shape[1]):
        z = np.sort(nul[np.isfinite(nul[:, k]), k])
        if len(z) >= 20:
            r = np.searchsorted(z, x[:, k], "right") / len(z); r[~np.isfinite(x[:, k])] = np.nan; out = np.fmin(out, r)
    return np.where(np.isfinite(out), out, 1.0)


def together(D, fam, reps, rng, tests=None):
    """Power of the corrected combination, power of the pretrained test and their difference with its standard error."""
    cells = []
    for n in NS:
        g = D[D.n == n]; a, b = g[g.label == 0], g[g.label == 1]; cols = ["p_" + t for t in tests or PUB[fam] if g["p_" + t].notna().any()]
        cells.append((a[cols].to_numpy(float), a.p_N.to_numpy(float), [(b[b.type == t][cols].to_numpy(float), b[b.type == t].p_N.to_numpy(float)) for t in range(1, 7) if (b.type == t).sum() >= 5]))

    def one(draw):
        c, o = [], []
        for A, a, T in cells:
            i = rng.integers(0, len(a), len(a)) if draw else np.arange(len(a)); s0 = smallest(A[i], A[i])
            for B, b in T:
                j = rng.integers(0, len(b), len(b)) if draw else np.arange(len(b)); c.append(reject(s0, smallest(A[i], B[j])).mean()); o.append(reject(a[i], b[j]).mean())
        return np.mean(c), np.mean(o)

    c, o = one(False); s = np.array([one(True) for _ in range(reps)]); return c, o, o - c, (s[:, 1] - s[:, 0]).std(ddof=1) if reps else np.nan


def bagoft(A):
    """The corrected combination with and without BAGofT, on the data sets on which BAGofT ran."""
    R = []
    for q in POOLS:
        D = A[(A.pool == q) & A.p_bagoft.notna()]; a, b = (together(D, "bin", 0, np.random.default_rng(1), t) for t in (None, PUB["bin"] + ["bagoft"]))
        R.append(dict(part=1, what="the same on the sample of BAGofT, with BAGofT", group=q + " bin", sets=len(D), ours=b[1], other=b[0], diff=b[2])); R.append(dict(part=1, what="the same on the sample of BAGofT, without BAGofT", group=q + " bin", sets=len(D), ours=a[1], other=a[0], diff=a[2]))
    d = [abs(R[i]["diff"] - R[i + 1]["diff"]) for i in range(0, len(R), 2)]; return R, f3(max(d))


def columns(D, reps, rng):
    """Leads by the number of columns at strengths that occur for few and for many columns. D: binary data sets of all pools."""
    keep = np.zeros(len(D), bool); few = (D.p < 4).to_numpy(); s, lab = D.s.to_numpy(float), D.label.to_numpy()
    for _, i in D[D.label == 1].groupby(["pool", "n", "sub"]).indices.items():
        i = np.flatnonzero(lab == 1)[i]; a, b = s[i[few[i]]], s[i[~few[i]]]
        if len(a) and len(b):
            lo, hi = max(a.min(), b.min()), min(a.max(), b.max()); keep[i[(s[i] >= lo) & (s[i] <= hi)]] = True
    bands = [(1, 1), (2, 3), (4, 7), (8, 15)]; tests = ["N"] + PUB["bin"]; P = D[["p_" + t for t in tests]].to_numpy(float); typ, p = D.type.to_numpy(int), D.p.to_numpy(int)
    groups = [np.flatnonzero(x) for x in (((D.pool == q) & (D.n == n)).to_numpy() for q in POOLS for n in NS)]

    def one(draw, use):
        W = np.full(P.shape, np.nan); ix = []
        for g in groups:
            a, b = g[lab[g] == 0], g[(lab[g] == 1) & use[g]]
            if not len(b):
                continue
            if draw:
                a = a[rng.integers(0, len(a), len(a))]; b = np.concatenate([q[rng.integers(0, len(q), len(q))] for q in (b[typ[b] == t] for t in np.unique(typ[b]))])
            w = np.full((len(b), P.shape[1]), np.nan)
            for k in range(P.shape[1]):
                z = P[a, k]; z = z[np.isfinite(z)]; x = P[b, k]; ok = np.isfinite(x)
                if len(z) >= 20:
                    w[ok, k] = reject(z, x[ok])
            ix.append((b, w))
        i, w = np.concatenate([x[0] for x in ix]), np.concatenate([x[1] for x in ix]); out = []
        for lo, hi in bands:
            m = (p[i] >= lo) & (p[i] <= hi); ts = [t for t in range(1, 7) if (m & (typ[i] == t)).sum() >= 15]
            with np.errstate(all="ignore"):
                v = np.mean([[np.nanmean(w[m & (typ[i] == t), k]) if np.isfinite(w[m & (typ[i] == t), k]).mean() > .5 else np.nan for k in range(w.shape[1])] for t in ts], 0)
            out.append(np.append(v, m.sum()))
        return np.array(out)

    res = []
    for name, use in (("same strengths", keep), ("all strengths", lab == 1)):
        e = one(False, use); B = np.array([one(True, use) for _ in range(reps)])
        for r, (lo, hi) in enumerate(bands):
            k = 1 + int(np.nanargmax(e[r, 1:-1])); d = B[:, r, 0] - B[:, r, k]
            res.append(dict(part=2, what=name, group=f"{lo} to {hi}", sets=int(e[r, -1]), ours=e[r, 0], other=e[r, k], test=tests[k], diff=e[r, 0] - e[r, k], se=np.nanstd(d, ddof=1)))
    return res


def links(A, reps, rng):
    """Leads on wrong links by pool: the link functions alone in ordinal models, the Cauchy link in binary models."""
    R, M = [], {}
    for what, key, f, t, pick in (("link functions alone", "LinkOnly", "ord", "ygn", lambda s: s != SUBS.index("flip")), ("Cauchy link", "Cauchy", "bin", "stukel", lambda s: s == SUBS.index("cauchit"))):
        for q, pn in POOLS.items():
            g = A[(A.pool == q) & (A.fam == f) & ((A.label == 0) | ((A.type == TYPES.index("link")) & pick(A["sub"])))].reset_index(drop=True); P = Pool(g, ["N", t]); e = P.adj(); B = [P.adj(rng) for _ in range(reps)]
            R.append(dict(part=9, what=what, group=q + " " + f, sets=int((g.label == 1).sum()), test=t, ours=e["N"], other=e[t], diff=e["N"] - e[t], se=np.std([b["N"] - b[t] for b in B], ddof=1))); M[f"Rev{key}{pn}"] = f3(R[-1]["diff"])
        d = [r["diff"] for r in R if r["what"] == what]; M[f"Rev{key}Min"], M[f"Rev{key}Max"] = f3(min(d)), f3(max(d))
    return R, M


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--final", default="data/final"); ap.add_argument("--tex", default=BASE + "/paper"); ap.add_argument("--out", default=BASE + "/results/further/review.csv"); ap.add_argument("--reps", type=int, default=200); ap.add_argument("--real", default=BASE + "/results/known_misfit", help="folder with MEANS_known.csv and RATES_known.csv"); ap.add_argument("--spec", default="", help="specification of the evaluation, if it is not spec_conf_no.json of --final")
    a = ap.parse_args(); R, M = [], {}; spec = lambda f: json.load(open(f"{a.final}/{f}", encoding="utf-8"))
    A = pd.concat([load(dict(q, arms={k: q["arms"][k] for k in ("N", "R")})).assign(pool=q["pool"]) for q in (json.load(open(a.spec, encoding="utf-8")) if a.spec else spec("spec_conf_no.json"))], ignore_index=True)

    # 1 the corrected combination
    for q, pn in POOLS.items():
        for f, fn in FAM.items():
            c, o, d, se = together(A[(A.pool == q) & (A.fam == f)], f, a.reps, np.random.default_rng(11)); R.append(dict(part=1, what="published tests together", group=q + " " + f, ours=o, other=c, diff=d, se=se)); M[f"RevAll{pn}{fn}"], M[f"RevAllLead{pn}{fn}"] = f3(c), f3(d)
    X = pd.DataFrame(R)
    for f, fn in FAM.items():
        x = X[X.group.str.endswith(f)]; M[f"RevAllMin{fn}"], M[f"RevAllMax{fn}"], M[f"RevAllLeadMin{fn}"], M[f"RevAllLeadMax{fn}"] = f3(x.other.min()), f3(x.other.max()), f3(x["diff"].min()), f3(x["diff"].max())
    M["RevAllSEMax"] = f3(X.se.max()); r, M["RevAllBagMax"] = bagoft(A); R += r

    # 2 the number of columns at equal strengths
    c = columns(A[A.fam == "bin"].reset_index(drop=True), a.reps, np.random.default_rng(12)); R += c
    for r, w in zip(c[:4], ("One", "Few", "Some", "Many")):
        M["RevCol" + w] = f2(r["diff"])
    M["RevColSEMax"] = f3(max(r["se"] for r in c[:4]))

    # 3 and 4 the data sets of the ablation table
    Y = pd.concat([load(dict(q, arms={"R": q["arms"]["R"]}, rivals=[])).assign(pool=q["pool"]) for q in spec("spec_conf_y.json")], ignore_index=True); full = {}; diff = {}
    for q in spec("spec_parts2.json"):
        arms = ["hand"] + [f"full_{k}" for k in (1, 2, 3)]; Q = load(dict(q, arms={k: q["arms"][k] for k in arms}, rivals=[]))
        for nm, Z in (("no", A), ("y", Y)):
            z = Z[(Z.pool == q["pool"]) & Z.file.isin(Q.file)]
            for f in FAM:
                full.setdefault(nm, []).append(Pool(z[z.fam == f], ["R"]).adj()["R"])
        for f in FAM:
            P = Pool(Q[Q.fam == f], arms); rng = np.random.default_rng(13); g = lambda e: np.mean([e[x] for x in arms[1:]]) - e["hand"]; diff[q["pool"], f] = (g(P.adj()), np.array([g(P.adj(rng)) for _ in range(a.reps)]))
    M["RevDirect"], M["RevDirectTurned"] = f3(np.mean(full["no"])), f3(np.mean(full["y"])); R += [dict(part=3, what="direct network, " + k, ours=np.mean(v)) for k, v in full.items()]
    for nm, ps in (("Sim", ("p2", "p3")), ("Real", ("p5", "PE"))):
        v = [diff[k] for k in diff if k[0] in ps]; d, se = np.mean([x[0] for x in v]), np.std(np.mean([x[1] for x in v], 0), ddof=1); M["RevLearn" + nm], M["RevLearnSE" + nm] = f3(d), f3(se); R.append(dict(part=4, what="networks of the test minus nothing learned", group=nm, diff=d, se=se))

    # 5 both difficulties
    H = []
    for q in ("p2", "p3"):
        f = f"{a.final}/scores/null_N/a_{q}"; t = rd(f + "/meta"); H.append(t[t.fit_ok == 1][["file", "n", "K", "p"]].merge(rd(f + "/F")[["file", "p_net"]], on="file"))
    H = pd.concat(H); H = H[(H.p + H.K - 1) / H.n > .06]; r = (H.p_net <= .05).mean(); M["RevHardBoth"], M["RevHardBothSE"], M["RevHardBothSets"] = f3(r), f3(np.sqrt(r * (1 - r) / len(H))), str(len(H)); R.append(dict(part=5, what="all slopes zero, more than 0.06 parameters per observation", sets=len(H), ours=r, se=np.sqrt(r * (1 - r) / len(H))))

    # 6 whole source data sets resampled, over the best published test of the column
    src = pd.read_csv("data/res_e/TASKS_PE.csv")[["file", "set"]]; B = pd.concat([A[A.pool == "PE"].merge(src, on="file", how="left"), A[A.pool == "p5"].assign(set=A.forced)], ignore_index=True)
    for q in ("p5", "PE"):
        for f, fn in FAM.items():
            g = B[(B.pool == q) & (B.fam == f)].reset_index(drop=True); e = Pool(g, ["N"] + PUB[f]).adj(); b = max(PUB[f], key=lambda t: np.nan_to_num(e[t])); ix = list(g.groupby("set").indices.values()); rng = np.random.default_rng(14); d = []
            for _ in range(a.reps):
                x = g.iloc[np.concatenate([ix[k] for k in rng.integers(0, len(ix), len(ix))])]; v = Pool(x, ["N", b]).adj(); d.append(v["N"] - v[b])
            R.append(dict(part=6, what="whole source data sets resampled", group=q + " " + f, sets=len(ix), test=b, diff=e["N"] - e[b], se=np.std(d, ddof=1))); M[f"RevSource{POOLS[q]}{fn}"] = f2(np.std(d, ddof=1))

    # 7 real responses
    m = pd.read_csv(a.real + "/MEANS_known.csv"); m = m[(m.group == "bin") & (m.n == "all")]; print(m[m.method.isin(["N", "L", "proj"])].to_string())
    for nm, block in (("Found", "detection, simple model"), ("Alarm", "false alarm")):
        for t, tn in (("L", "Lev"), ("proj", "Proj")):
            x = m[m.block.str.startswith(block) & (m.method == t)]
            if len(x):
                M[f"Rev{nm}{tn}"] = f3(x.rate.iloc[0]); R.append(dict(part=7, what=x.block.iloc[0], group=t, ours=x.rate.iloc[0], se=x.se.iloc[0]))
    t = pd.read_csv(a.real + "/RATES_known.csv"); t = t[t.set.isin(["pneumo", "housing"]) & (t.method == "term") & (t.pool == "L1")]; M["RevNamedTold"] = f2(t.rate.mean()); R.append(dict(part=7, what="told the term, lung disease and housing", sets=len(t), ours=t.rate.mean()))

    # 8 other levels
    for f, fn in FAM.items():
        x = A[(A.fam == f) & (A.label == 0)].p_N
        for v, w in ((.1, "Ten"), (.2, "Twenty")):
            M[f"RevRate{w}{fn}"] = f3((x <= v).mean()); R.append(dict(part=8, what=f"type I error rate at {v}", group=f, sets=len(x), ours=(x <= v).mean()))

    # 9 wrong links
    r, m = links(A, a.reps, np.random.default_rng(15)); R += r; M.update(m)
    R = pd.DataFrame(R).round(5); R.to_csv(a.out, index=False); print(R.to_string())
    with open(a.tex + "/tables/numbers_bf_review.tex", "w", encoding="utf-8", newline="\n") as h:
        h.write("% written by code/further_numbers.py -- do not edit by hand\n" + "".join(f"\\newcommand{{\\bf{k}}}{{{v}}}\n" for k, v in M.items()))
    print(len(M), "macros")


if __name__ == "__main__":
    main()
