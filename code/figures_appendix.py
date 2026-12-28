"""figures_appendix.py -- Figures S1 to S8 of Online Appendix 1, from the p-values of the evaluation.

Usage: python figures_appendix.py [--p ../results/evaluation] [--out ../paper/figures/atlas] [--numbers ../results/evaluation/figures.json]
                                         [--reps 300] [--draw] [--png FOLDER]

First step: reads p_values_<pool>.csv.gz and writes the numbers of the figures. With --draw this step is left out and the stored numbers
are used. Every data set with a misfit counts alike. The critical value of a test is that of its pool, model and sample size: the value
that rejects 5% of the data sets without misfit, with ties broken by chance. Standard errors come from bootstrap samples of the data
sets, drawn within pool, sample size and type of misfit; the critical values are computed again in each sample. BAGofT is left out,
because it ran on a sample of the data sets only.

Second step: prints the drawings of figures_appendix.html as PDF files, one for binary (bin) and one for ordinal models (ord).
It needs the packages playwright (with its Chromium) and pypdf, and loads the font Alexandria from Google Fonts.
"""
import argparse, json, os
import numpy as np
import pandas as pd

from names import NS, SUBS
from report import cut

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
POOLS = ["basic", "broad", "held_out", "textbook"]
PUB = {"bin": ["projp", "proj", "grp", "gtps", "gtks", "gtli", "stukel", "giviti", "sz", "szp", "lecessie", "mccg", "hl", "spark", "ygn", "rst", "rstc", "het", "imt", "osr"], "ord": ["po", "brant", "lipsitz", "hlord", "ygn", "rst", "rstc", "het", "asy", "imt", "osr"]}
KIND = ["quad", "log", "sqrt", "step", "hinge", "sine", "int", "catint", "int3", "probit", "cloglog", "loglog", "cauchit", "aranda", "flip", "npo", "npom", "scale", "mixture"]      # order of the panels
BANDS = [(1, 1), (2, 3), (4, 7), (8, 99)]
LEVELS = [.01, .02, .03, .04, .05, .06, .08, .1, .12, .15, .2]                                  # right part of Figure S5
RATES = [.005, .01, .02, .03, .05, .075, .1, .15, .2, .3, .4, .5]                               # Figure S8
SIZE = {"kind_n": 76, "kind_strength": 57, "columns": 15, "columns_n": 16}
FIGS = ["size", "strength", "alarm", "columns", "who", "cutoff"]
thousandths = lambda v: None if v is None or not np.isfinite(v) else int(round(1000 * float(v)))


def hits(nul, mis):
    """Rejections (0 to 1) of the data sets in mis at the 5% critical values of nul, test by test."""
    w = np.full(mis.shape, np.nan)
    for k in range(mis.shape[1]):
        z = nul[:, k]; z = z[np.isfinite(z)]
        if len(z) >= 20:
            c, g = cut(z); ok = np.isfinite(mis[:, k]); w[ok, k] = (mis[ok, k] < c) + g * (mis[ok, k] == c)
    return w


def at_rate(nul, mis, a):
    """Power at the critical values that reject the share a of the data sets without misfit."""
    out = np.full(mis.shape[1], np.nan)
    for k in range(mis.shape[1]):
        z, x = nul[:, k], mis[:, k]; z, x = np.sort(z[np.isfinite(z)]), x[np.isfinite(x)]
        if len(z) >= 20 and len(x):
            c = z[int(np.ceil(a * len(z))) - 1]; lo, hi = np.searchsorted(z, c, "left"), np.searchsorted(z, c, "right")
            out[k] = np.mean(x < c) + (a * len(z) - lo) / (hi - lo) * np.mean(x == c)
    return out


def numbers(D, model, reps, rng):
    tests = ["pretrained"] + PUB[model]; T = len(tests); cols = ["p_" + t for t in tests]; G = []                # G: one entry for every pool and sample size
    for (_, n), g in D[(D.K == 2) == (model == "bin")].groupby(["pool", "n"]):
        a, b = g[g.type == 0], g[g.type > 0]; k = np.array([KIND.index(SUBS[int(v)]) for v in b.kind]); ni = NS.index(n)
        third = b.groupby("kind")["strength"].transform(lambda v: np.ceil(3 * v.rank(method="first") / len(v)).astype(int) - 1).to_numpy(); band = np.array([next(i for i, (l, h) in enumerate(BANDS) if l <= p <= h) for p in b.p])
        G.append(dict(n=n, nul=a[cols].to_numpy(float), mis=b[cols].to_numpy(float), type=b.type.to_numpy(int), code=dict(kind_n=k * 4 + ni, kind_strength=k * 3 + third, columns=b.p.to_numpy(int) - 1, columns_n=band * 4 + ni)))

    def shares(draw):
        S = {c: np.zeros((m, T)) for c, m in SIZE.items()}; C = {c: np.zeros((m, T)) for c, m in SIZE.items()}
        for e in G:
            nul, i = e["nul"], np.arange(len(e["mis"]))
            if draw:
                nul = nul[rng.integers(0, len(nul), len(nul))]; i = np.concatenate([j[rng.integers(0, len(j), len(j))] for j in (np.flatnonzero(e["type"] == t) for t in np.unique(e["type"]))])
            w = hits(nul, e["mis"][i]); ok = np.isfinite(w); w = np.where(ok, w, 0)
            for c, m in SIZE.items():
                z = e["code"][c][i]
                for k in range(T):
                    S[c][:, k] += np.bincount(z, w[:, k], m); C[c][:, k] += np.bincount(z, ok[:, k], m)
        with np.errstate(invalid="ignore", divide="ignore"):
            return {c: np.where(C[c] >= .5 * C[c][:, :1].clip(1), S[c] / C[c], np.nan) for c in SIZE}, C             # a test that failed on more than half of a cell is left out there

    E, C = shares(False); B = [shares(True)[0] for _ in range(reps)]; out = {"tests": tests}
    for c, m in SIZE.items():
        b = np.stack([x[c] for x in B]); own, dif = np.nanstd(b[..., 0], 0, ddof=1), np.nanstd(b[..., :1] - b, 0, ddof=1)
        out[c] = [[int(C[c][i, 0]), thousandths(own[i]), [thousandths(x) for x in E[c][i]], [thousandths(x) for x in dif[i]]] if C[c][i, 0] >= 15 else None for i in range(m)]     # data sets, SE, powers, SE of the leads

    # which data sets are found by which test: shares by type, first over all types; the last entry is "at least one published test"
    w = np.concatenate([np.nan_to_num(hits(e["nul"], e["mis"])) for e in G]); t = np.concatenate([e["type"] for e in G]); out["who"] = []
    for u in range(7):
        x = w[t == u] if u else w
        if len(x) < 15:
            out["who"].append(None); continue
        n, y = x[:, :1], np.column_stack([x[:, 1:], 1 - np.prod(1 - x[:, 1:], 1)]); out["who"].append(dict(m=len(x), **{k: [thousandths(v) for v in q.mean(0)] for k, q in (("both", n * y), ("own", n * (1 - y)), ("pub", (1 - n) * y))}))

    # data sets without misfit: rejections at p <= a, and by "at least one published test rejects at its own 5% critical value"
    z = np.concatenate([e["nul"] for e in G]); s = np.concatenate([np.full(len(e["nul"]), e["n"]) for e in G]); rate = lambda x, a: [thousandths(np.mean(v[np.isfinite(v)] <= a)) if np.isfinite(v).sum() >= 50 else None for v in x.T]
    out["level"] = dict(n=[dict(m=int((s == v).sum()), v=rate(z[s == v], .05)) for v in NS], all=dict(m=len(z), v=rate(z, .05)), at=[dict(a=a, v=rate(z, a)) for a in LEVELS],
                        any=thousandths(np.mean(np.concatenate([1 - np.prod(1 - np.nan_to_num(hits(e["nul"], e["nul"])[:, 1:]), 1) for e in G]))))
    m = np.array([len(e["mis"]) for e in G], float)[:, None]; out["rates"] = []
    for a in RATES:
        P = np.array([at_rate(e["nul"], e["mis"], a) for e in G]); out["rates"].append(dict(a=a, v=[thousandths(v) for v in np.nansum(P * m, 0) / (np.isfinite(P) * m).sum(0)]))
    return out


def draw(J, out, png):
    from playwright.sync_api import sync_playwright
    from pypdf import PdfReader
    page = os.path.join(out, "figures.html"); s = open(HERE + "/figures_appendix.html", encoding="utf-8").read().replace("/*NUMBERS*/", json.dumps(J)); os.makedirs(out, exist_ok=True)
    with open(page, "w", encoding="utf-8", newline="\n") as h:
        h.write(s)
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_context(viewport=dict(width=980, height=3400)).new_page(); errors = []; pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto("file:///" + os.path.abspath(page).replace("\\", "/")); pg.wait_for_load_state("networkidle"); pg.emulate_media(media="screen")
        for f in FIGS:
            for model in ("bin", "ord"):
                pg.evaluate("([f, m]) => { document.querySelectorAll('section').forEach(s => s.classList.toggle('on', s.id === f)); draw(m); }", [f, model]); pg.evaluate("document.fonts.ready"); pg.wait_for_timeout(150)
                h = pg.evaluate("f => Math.ceil(document.getElementById(f).getBoundingClientRect().bottom)", f); to = f"{out}/{f}_{model}.pdf"
                pg.pdf(path=to, width="980px", height=f"{h + 2}px", print_background=True, margin=dict(top="0", right="0", bottom="0", left="0"))
                if png:
                    os.makedirs(png, exist_ok=True); pg.locator("#" + f).screenshot(path=f"{png}/{f}_{model}.png")
                if len(PdfReader(to).pages) != 1:
                    errors.append(to + " has more than one page")
        b.close()
    os.remove(page)
    if errors:
        raise SystemExit("; ".join(errors))
    print(2 * len(FIGS), "figures written to", out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--p", default=BASE + "/results/evaluation"); ap.add_argument("--out", default=BASE + "/paper/figures/atlas"); ap.add_argument("--numbers"); ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--draw", action="store_true", help="use the stored numbers"); ap.add_argument("--png"); a = ap.parse_args(); f = a.numbers or a.p + "/figures.json"
    if not a.draw:
        D = pd.concat([pd.read_csv(f"{a.p}/p_values_{p}.csv.gz").assign(pool=p) for p in POOLS], ignore_index=True)
        J = {m: numbers(D, m, a.reps, np.random.default_rng(s)) for m, s in (("bin", 41), ("ord", 42))}; J.update(kind=KIND, n=list(NS))
        with open(f, "w", encoding="utf-8", newline="\n") as h:
            json.dump(J, h, separators=(",", ":"), allow_nan=False)
        print("numbers written to", f)
    draw(json.load(open(f, encoding="utf-8")), a.out, a.png)


if __name__ == "__main__":
    main()
