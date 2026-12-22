"""tables_theory.py -- numerical check of two results of the paper in their limit problem: the power that is lost through a wrong statistic
against the bound from the training loss, and the power when one place out of many carries the misfit.

Usage: python tables_theory.py [--tex ../paper] [--sets 200000]
Writes tables/bf_loss.tex, tables/bf_search.tex and tables/numbers_bf_theory.tex.
"""
import argparse
import numpy as np

from tables_more import macros
from tables_main import BASE, f3, table


def lse(a, axis):
    m = a.max(axis, keepdims=True); return (m + np.log(np.exp(a - m).sum(axis, keepdims=True))).squeeze(axis)


def averaged(u, scale, w):
    """Log of the averaged Bayes factor for places with one direction each: score u with variance one, coefficient N(0, scale^2)."""
    v = scale ** 2; return lse(np.log(w) + u ** 2 * v / (2 * (1 + v)) - .5 * np.log1p(v), -1)


def lost_power(sets, R=63, chunk=20000):
    """Eight places with known weights and scales; every statistic is compared with the best one, the averaged factor with the true prior."""
    w = np.r_[.4, .2, .1, .1, .05, .05, .05, .05]; s = np.r_[3, 2, 4, 2, 5, 3, 2, 4.]; M = len(w); rng = np.random.default_rng(11); out = {}
    for _ in range(sets // chunk):
        place = rng.choice(M, chunk, p=w); u = rng.standard_normal((chunk, R + 1, M)); u[np.arange(chunk), 0, place] += s[place] * rng.standard_normal(chunk)
        best = averaged(u, s, w); gone = np.where(np.arange(M) == 0, 1e-12, w)
        stats = {"best": best, "Noise added": best + rng.normal(0, .3, best.shape), "Equal weights": averaged(u, s, np.full(M, 1 / M)), "Scales halved": averaged(u, s / 2, w), "One scale for all": averaged(u, np.ones(M), w),
                 "Largest factor": (np.log(w) + u ** 2 * s ** 2 / (2 * (1 + s ** 2)) - .5 * np.log1p(s ** 2)).max(-1), "Sum of squares": (u ** 2).sum(-1) / 4, "First place left out": averaged(u, s, gone), "First place only": averaged(u[..., :1], s[:1], np.ones(1))}
        for k, t in stats.items():
            r = 1 + (t[:, 1:] >= t[:, :1]).sum(1); h, l, g = out.get(k, (np.zeros(R + 2), 0., 0.)); out[k] = (h + np.bincount(r, minlength=R + 2), l + (lse(t, 1) - t[:, 0]).sum(), g + np.log(r / (R + 1)).sum())
    n = sets // chunk * chunk; power = {k: np.cumsum(h)[1:R + 1] / n for k, (h, _, _) in out.items()}; loss = {k: l / n for k, (_, l, _) in out.items()}; gm = {k: np.exp(g / n) for k, (_, _, g) in out.items()}
    rows, share = [], []
    for k in list(out)[1:]:
        e = loss[k] - loss["best"]; gap = power["best"] - power[k]; b = np.sqrt(2 * e); share.append(gap.max() / b); rows.append([k, f3(e), f3(b), f3(gap.max()), f3(gap[2])])
    assert all(gm[k] <= np.exp(loss[k]) / (R + 1) for k in out), "the bound on the p-value fails"
    return rows, dict(LossSets=f"{n:,}".replace(",", "{,}"), LossDraws=str(R), LossShare=f3(max(share)), LossBestPower=f3(power["best"][2]), LossBest=f"{loss['best']:.2f}", LossBestP=f3(gm["best"]), LossBestPBound=f3(np.exp(loss["best"]) / (R + 1)))


def unknown_place(sets, ratios=(.25, .5, 1, 1.5, 2, 3), chunk=1000):
    """One shifted score among N independent ones, noncentrality r x 2 log N; information log N at every place, equal weights."""
    rows, M = [], {}
    for name, f in (("Averaged factor", lambda x, v: lse(x ** 2 * v / (2 * (1 + v)), 1)), ("Largest score", lambda x, v: np.abs(x).max(1)), ("Sum of squares", lambda x, v: (x ** 2).sum(1))):
        rows += ["\\addlinespace"] if rows else []
        for N in (100, 1000, 10000):
            rng = np.random.default_rng(5); v = np.log(N); null, alt = [], [[] for _ in ratios]
            for _ in range(sets // chunk):
                x = rng.standard_normal((chunk, N)); null.append(f(x, v)); z = x[:, 0].copy()
                for a, r in zip(alt, ratios): x[:, 0] = z + np.sqrt(2 * r * v); a.append(f(x, v))
            crit = np.quantile(np.concatenate(null), .95); p = [(np.concatenate(a) >= crit).mean() for a in alt]; rows.append([name if N == 100 else "", f"{N:,}".replace(",", "{,}")] + [f3(q) for q in p]); print(name, N, np.round(p, 3), flush=True)
            if N == 10000: M["Search" + {"A": "Average", "L": "Largest", "S": "Squares"}[name[0]] + "Two"] = f3(p[4])
    return rows, dict(M, SearchSets=f"{sets:,}".replace(",", "{,}")), [f"{r:g}" for r in ratios]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tex", default=BASE + "/paper"); ap.add_argument("--sets", type=int, default=200000); ap.add_argument("--search", type=int, default=20000); a = ap.parse_args()
    r1, m1 = lost_power(a.sets); table(a.tex + "/tables/bf_loss.tex", ["Statistic", "Excess loss", "Bound", "Largest", "At 5\\%"], r1, "lcccc", "& & & \\multicolumn{2}{c}{Lost power} \\\\ \\cmidrule(lr){4-5}")
    print("\n".join(" | ".join(r) for r in r1))
    r2, m2, h = unknown_place(a.search); table(a.tex + "/tables/bf_search.tex", ["Statistic", "$N$"] + h, r2, "lr" + "c" * len(h), f"& & \\multicolumn{{{len(h)}}}{{c}}{{Noncentrality divided by $2 \\log N$}} \\\\ \\cmidrule(lr){{3-{2 + len(h)}}}")
    macros(a, "theory", {**m1, **m2}); print(m1, m2)


if __name__ == "__main__":
    main()
