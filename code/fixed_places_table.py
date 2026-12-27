"""fixed_places_table.py -- loss on the trained kinds, gain on the new kinds and type I error rate of every form, with standard errors.

Usage: python fixed_places_table.py [--p data/fixed/pvalues.pkl] [--boot 200] [--trained PL,W2,W3] [--new new1] [--only text] [--csv FILE]
Standard errors: bootstrap of the sets with a misfit within (pool, family, n, kind) and of the sets without within (pool, family, n),
the same samples for all tests, critical values computed again each time.
"""
import argparse
import numpy as np, pandas as pd


class Cells:
    def __init__(self, M, tests, pools):
        self.cells = []
        for (pool, fam, n), g in M[M.pool.isin(pools)].groupby(["pool", "fam", "n"]):
            a, b = g[g.label == 0], g[g.label == 1]
            if len(a) >= 20 and len(b):
                b = b.sort_values("type"); self.cells.append((pool, fam, n, a[tests].values.astype(float), b[tests].values.astype(float), b.type.values, b.s.values))

    def hits(self, rng=None):
        """Rejections of every set with a misfit at the size-adjusted 5% level: list of (pool, fam, n, types, strengths, hits)."""
        out = []
        for pool, fam, n, P0, P1, t, s in self.cells:
            if rng is not None:
                P0 = P0[rng.integers(0, len(P0), len(P0))]; i = np.concatenate([rng.choice(np.nonzero(t == k)[0], (t == k).sum()) for k in np.unique(t)]); P1, t, s = P1[i], t[i], s[i]
            Q = np.sort(P0, 0); m = len(Q); c = Q[int(np.ceil(.05 * m)) - 1]; lo, hi = (Q < c).sum(0), (Q <= c).sum(0); g = (.05 * m - lo) / (hi - lo)
            out.append((pool, fam, n, t, s, (P1 < c) + g * (P1 == c)))
        return out


def trained(h):
    """{(pool, fam): mean over n and kind}, every kind and n the same weight."""
    d = {}
    for pool, fam, n, t, s, r in h:
        for k in np.unique(t):
            if (t == k).sum() >= 5:
                d.setdefault((pool, fam), []).append(r[t == k].mean(0))
    return {k: np.mean(v, 0) for k, v in d.items()}


def new(h, lo=0, hi=1e9, fam=None, n=None, kinds=None):
    """Mean over the kinds of the mean over the sets of a kind."""
    d = {}
    for _, f, m, t, s, r in h:
        if (fam and f != fam) or (n and m != n):
            continue
        w = (s >= lo) & (s < hi)
        for k in np.unique(t[w]):
            if kinds is None or k in kinds:
                d.setdefault(k, []).append(r[w & (t == k)])
    d = {k: np.concatenate(v).mean(0) for k, v in d.items()}
    return np.mean(list(d.values()), 0), d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--p", default="data/fixed/pvalues.pkl"); ap.add_argument("--boot", type=int, default=200); ap.add_argument("--trained", default="PL,W2,W3")
    ap.add_argument("--new", default="new1"); ap.add_argument("--only", default=""); ap.add_argument("--csv", default=""); a = ap.parse_args(); M = pd.read_pickle(a.p)
    tests = [c for c in M if c.startswith("p_") and (c == "p_N" or a.only in c)]; i0 = tests.index("p_N"); rng = np.random.default_rng(11)
    A, B = Cells(M, tests, a.trained.split(",")), Cells(M, tests, a.new.split(",")); ha, hb = A.hits(), B.hits(); ta = trained(ha); cells = sorted(ta); X = np.array([ta[c] for c in cells])
    g = {"all": new(hb)[0], "usual": new(hb, 0, 25)[0], "strong": new(hb, 25)[0]}; bx, bg = [], {k: [] for k in g}
    for _ in range(a.boot):
        x = trained(A.hits(rng)); bx.append([x[c] for c in cells]); h = B.hits(rng); bg["all"].append(new(h)[0]); bg["usual"].append(new(h, 0, 25)[0]); bg["strong"].append(new(h, 25)[0])
    bx = np.array(bx); dif = lambda v: v - v[..., i0:i0 + 1]
    print("frozen test: trained kinds", {f"{c[0]} {c[1]}": round(float(X[j, i0]), 3) for j, c in enumerate(cells)}, "mean", X[:, i0].mean().round(3), "| new kinds", {k: round(float(v[i0]), 3) for k, v in g.items()})
    rows = []
    for j, t in enumerate(tests):
        if j == i0:
            continue
        loss = dif(X)[:, j]; se = dif(bx)[:, :, j]; r = dict(form=t[2:], change=loss.mean(), change_se=se.mean(1).std(ddof=1), worst=loss.min())
        for k in g:
            r[k] = g[k][j]; r[k + "_gain"] = dif(g[k])[j]; r[k + "_se"] = dif(np.array(bg[k]))[:, j].std(ddof=1)
        nul = M[(M.label == 0) & M.pool.isin(a.trained.split(",") + a.new.split(","))]; q = (nul[t] <= .05).groupby([nul.fam, nul.n]).agg(["mean", "size"]); r["level"] = (nul[t] <= .05).mean(); r["level_min"] = q["mean"].min(); r["level_max"] = q["mean"].max()
        rows.append(r)
    T = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(T.round(3).to_string(index=False))
    nul = M[M.label == 0]; print("frozen test, level", (nul.p_N <= .05).mean().round(4), "of", len(nul), "| by family and n", (nul.p_N <= .05).groupby([nul.fam, nul.n]).mean().round(3).to_dict())
    if a.csv:
        T.round(5).to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
