"""report.py -- type I error rate and size-adjusted power of several tests on one or more pools, with standard errors that
include the error of the critical values.

Usage: python report.py --spec FILE.json --out DIR [--reps 400] [--print]
The spec is a list of pools:
  {"pool": "p5", "title": "...", "meta": DIR, "arms": {"N": DIR, ...}, "rivals": [DIR, ...], "ref": "N", "pairs": [["N", "R"]]}
or, for the stored p-values (results/evaluation/spec.json), with the name of a column for every arm:
  {"pool": "p5", "csv": FILE, "arms": {"N": "pretrained", ...}, "ref": "N", "pairs": [["N", "R"]]}
meta holds rows_*.csv with file, n, K, p, label, type, sub, fit_ok; an arm is a folder with rows_*.csv (file, p_net); a rival folder
holds csv files with file and p_* columns.

Measures, for binary (bin) and ordinal (ord) models apart:
  level   share of p <= .05 (also .01 and .10) among the sets without misfit
  raw     share of p <= .05 among the sets with a misfit and a p-value, equal weight for every cell of misfit type and sample size
  adj     the same at the critical value at which the test rejects 5% of the sets without misfit of the same n (ties by chance)
  lead    difference of two adj on the sets on which both tests have a p-value
Standard errors of adj and lead come from --reps bootstrap samples of the sets, drawn within every cell of family, n and type (the
sets without misfit are a cell of their own), the same samples for all tests; the critical values are computed again in each.
Writes LEVEL.csv (by n and over all n), POWER.csv (all types, by type, by kind, by n) and LEADS.csv.
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

from names import BIN_RIV, NS, ORD_RIV, SUBS, TYPES

BIN = [m for m in BIN_RIV if m != "bagoft"] + ["projp", "gtps", "gtks", "gtli", "stukel", "szp", "sz", "spark", "giviti", "mccg", "bagoft", "ygn", "rst", "rstc", "het", "imt", "osr", "gtlir"]         # szp to bagoft: published_tests_added.R; ygn, for both kinds of models: published_test_discrete.R; rst to gtlir: collect_added_tests.py
ORD = ORD_RIV + ["ygn", "rst", "rstc", "het", "asy", "imt", "osr"]


def rd(folder):
    fs = sorted(glob.glob(os.path.join(folder, "rows_*.csv")))
    if not fs:
        raise SystemExit("nothing in " + folder)
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).drop_duplicates("file")


def stored(q):
    """The data frame of load() from a file of stored p-values."""
    M = pd.read_csv(q["csv"]).rename(columns=dict({"p_" + v: "p_" + k for k, v in q["arms"].items()}, kind="sub", strength="s"))
    M["label"], M["file"], M["fam"] = (M.type > 0).astype(int), M.set.map("d{:08d}.bin".format), np.where(M.K == 2, "bin", "ord"); return M


def load(q):
    if "csv" in q:
        return stored(q)
    M = rd(q["meta"]); M = M[M.fit_ok == 1]
    for nm, d in q["arms"].items():
        M = M.merge(rd(d)[["file", "p_net"]].rename(columns={"p_net": "p_" + nm}), on="file", how="inner")
    for d in q.get("rivals", []):
        r = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(d, "*.csv"))], ignore_index=True).drop_duplicates("file")
        M = M.merge(r[["file"] + [c for c in r if c.startswith("p_") and c not in M]], on="file", how="left")
    M["fam"] = np.where(M.K == 2, "bin", "ord")
    return M.reset_index(drop=True)


def cut(p0):
    """Critical value and the chance of rejection at a p-value equal to it, for 5% of the null p-values p0."""
    s = np.sort(p0); c = s[int(np.ceil(0.05 * len(s))) - 1]
    lo, hi = np.searchsorted(s, c, "left"), np.searchsorted(s, c, "right")
    return c, (0.05 * len(s) - lo) / (hi - lo)


def power(p, c, g):
    return np.mean(p < c) + g * np.mean(p == c)


class Pool:
    """Sets of one pool and family, split by n and type; p-values of every test as arrays in the same order."""

    def __init__(self, M, tests, min_cell=5, min_null=20):
        self.tests = tests; self.cells = []
        for n in NS:
            g = M[M.n == n]; nul = g[g.label == 0]
            if len(nul) < min_null:
                continue
            P0 = {m: nul["p_" + m].values.astype(float) for m in tests}
            for t in range(1, 7):
                k = g[(g.label == 1) & (g.type == t)]
                if len(k) >= min_cell:
                    self.cells.append((n, t, k["sub"].values, {m: k["p_" + m].values.astype(float) for m in tests}, P0))

    def adj(self, rng=None, pick=None, keep=None):
        """{test: pooled size-adjusted power} over the cells that pick accepts; rng: on a bootstrap sample. keep = a pair of
        tests: only the sets on which both have a p-value."""
        out = {m: [] for m in self.tests}; drawn = {}
        for n, t, sub, P1, P0 in self.cells:
            if pick and not pick(n, t):
                continue
            N0 = len(next(iter(P0.values()))); N1 = len(sub)
            if rng is not None:
                if n not in drawn:
                    drawn[n] = rng.integers(0, N0, N0)
                i0, i1 = drawn[n], rng.integers(0, N1, N1)
            else:
                i0, i1 = np.arange(N0), np.arange(N1)
            for m in self.tests:
                a, b = P0[m][i0], P1[m][i1]; a, b = a[np.isfinite(a)], b[np.isfinite(b)]
                if len(a) >= 20 and len(b) >= 2:
                    c, g = cut(a); out[m].append(power(b, c, g))
        return {m: float(np.mean(v)) if v else np.nan for m, v in out.items()}

    def by_sub(self, rng=None):
        """{(test, kind): size-adjusted power}, the sets of a kind pooled over n with the critical value of their own n."""
        hit = {}; drawn = {}
        for n, t, sub, P1, P0 in self.cells:
            N0 = len(next(iter(P0.values()))); N1 = len(sub)
            if rng is not None and n not in drawn:
                drawn[n] = rng.integers(0, N0, N0)
            i0 = drawn[n] if rng is not None else np.arange(N0); i1 = rng.integers(0, N1, N1) if rng is not None else np.arange(N1)
            s = sub[i1]
            for m in self.tests:
                a, b = P0[m][i0], P1[m][i1]; a = a[np.isfinite(a)]
                if len(a) < 20:
                    continue
                c, g = cut(a); w = np.where(b < c, 1.0, np.where(b == c, g, 0.0)); w[~np.isfinite(b)] = np.nan
                for u in np.unique(s):
                    hit.setdefault((m, int(u)), []).append(w[s == u])
        return {k: float(np.nanmean(np.concatenate(v))) for k, v in hit.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True); ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--kinds", action="store_true", help="also every kind of misfit, with standard errors"); ap.add_argument("--print", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    L, W, D = [], [], []
    for q in json.load(open(a.spec, encoding="utf-8")):
        M = load(q); arms = list(q["arms"])
        for fam, riv in (("bin", BIN), ("ord", ORD)):
            g = M[M.fam == fam]; tests = arms + [r for r in riv if "p_" + r in g and g["p_" + r].notna().sum() > 50]
            nul = g[g.label == 0]
            for m in tests:
                for n in ("all",) + NS:
                    p = nul["p_" + m] if n == "all" else nul.loc[nul.n == n, "p_" + m]; p = p[p.notna()]
                    if len(p):
                        v = {t: float((p <= t).mean()) for t in (.05, .01, .10)}
                        L.append(dict(pool=q["pool"], fam=fam, test=m, n=n, sets=len(p), level=v[.05], se=np.sqrt(v[.05] * (1 - v[.05]) / len(p)), level01=v[.01], level10=v[.10]))
            P = Pool(g, tests); rng = np.random.default_rng(7)
            groups = {("all", "all"): None}
            groups.update({("type", TYPES[t]): (lambda n, u, t=t: u == t) for t in sorted({c[1] for c in P.cells})})
            groups.update({("n", str(n)): (lambda m, u, n=n: m == n) for n in sorted({c[0] for c in P.cells})})
            est = {k: P.adj(pick=f) for k, f in groups.items()}
            bs = {k: [] for k in groups}
            for _ in range(a.reps):
                seed = rng.integers(1 << 31)
                for k, f in groups.items():
                    bs[k].append(P.adj(np.random.default_rng(seed), f))
            sd = {k: pd.DataFrame(v) for k, v in bs.items()}
            riv_best = {}
            for k in groups:
                e = est[k]; cand = [m for m in tests if m not in arms and np.isfinite(e[m])]
                if cand:
                    riv_best[k] = max(cand, key=lambda m: e[m])
                for m in tests:
                    raw = [np.mean(c[3][m][np.isfinite(c[3][m])] <= .05) if np.isfinite(c[3][m]).any() else np.nan for c in P.cells if groups[k] is None or groups[k](c[0], c[1])]   # over the sets with a p-value
                    W.append(dict(pool=q["pool"], fam=fam, test=m, by=k[0], group=k[1], raw=float(np.nanmean(raw)), adj=e[m], se=float(sd[k][m].std())))
                pairs = [tuple(v) for v in q.get("pairs", []) if v[0] in tests and v[1] in tests]
                ref = q.get("ref", arms[0]); pairs += [(ref, m) for m in tests if m not in arms]
                for x, y in dict.fromkeys(pairs):
                    D.append(dict(pool=q["pool"], fam=fam, by=k[0], group=k[1], a=x, b=y, best=int(riv_best.get(k) == y), best_all=int(riv_best.get(("all", "all")) == y),
                                  adj_a=e[x], adj_b=e[y], lead=e[x] - e[y], se=float((sd[k][x] - sd[k][y]).std())))
            if a.kinds:
                e = P.by_sub(); B = pd.DataFrame([P.by_sub(np.random.default_rng(rng.integers(1 << 31))) for _ in range(min(a.reps, 200))])
                cnt = g[g.label == 1].groupby("sub").size()
                for (m, u), v in e.items():
                    W.append(dict(pool=q["pool"], fam=fam, test=m, by="kind", group=SUBS[u], raw=np.nan, adj=v, se=float(B[(m, u)].std())))
                for u in sorted({k[1] for k in e}):
                    ref = q.get("ref", arms[0])
                    for m in tests:
                        if m not in arms and np.isfinite(e.get((m, u), np.nan)):
                            D.append(dict(pool=q["pool"], fam=fam, by="kind", group=SUBS[u], a=ref, b=m, best=int(m == max((x for x in tests if x not in arms), key=lambda x: np.nan_to_num(e.get((x, u), np.nan), nan=-1))),
                                          best_all=int(riv_best.get(("all", "all")) == m), adj_a=e[(ref, u)], adj_b=e[(m, u)], lead=e[(ref, u)] - e[(m, u)], se=float((B[(ref, u)] - B[(m, u)]).std()), sets=int(cnt[u])))
    L, W, D = pd.DataFrame(L), pd.DataFrame(W), pd.DataFrame(D)
    for nm, t in (("LEVEL", L), ("POWER", W), ("LEADS", D)):
        t.round(5).to_csv(os.path.join(a.out, nm + ".csv"), index=False)
    if a.print:
        pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
        l = L[L.n == "all"].pivot_table(index=["pool", "fam"], columns="test", values="level", sort=False).round(3)
        w = W[W.by == "all"].pivot_table(index=["pool", "fam"], columns="test", values="adj", sort=False).round(3)
        print("level\n", l.to_string(), "\nraw power\n", W[W.by == "all"].pivot_table(index=["pool", "fam"], columns="test", values="raw", sort=False).round(3).to_string(),
              "\nsize-adjusted power\n", w.to_string(), "\nleads\n", D[D.by == "all"][["pool", "fam", "a", "b", "best", "lead", "se"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
