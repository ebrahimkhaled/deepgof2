"""tables_new_kinds.py -- the test and the published tests on kinds of misfit that are not in the training data.

Usage: python tables_new_kinds.py [--base data/fixed] [--out ../results/fixed_places] [--reps 400] [--tex FOLDER]
Pools: conf1, the six kinds of the confirmation, and new1, the thirteen kinds of the development. p-values: fx_sealed/conf1.csv and fx/new1.csv
(fixed_places.py), rivals/<pool>/{binary,ordinal,bagoft}/c*.csv (published_tests_new_kinds.R), joined by packs/<pool>/index.csv.
Measure: size-adjusted power at 5%, critical values from the data sets without misfit of the same pool, model and n; a kind is the mean over its
data sets, a pool the mean over its kinds. Strong: noncentrality of the best test that knows the function of 25 or more (the range is 10 to 60).
Standard errors from bootstrap samples of the data sets within pool, model, n and kind, critical values computed again.
BAGofT ran on a random part of the binary data sets of conf1; it is not in the tables and is compared with the test on that part (new kinds, BAGofT.csv)."""
import argparse, glob, os, sys
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
from simulate_new_kinds import KINDS
from fixed_places_table import Cells

OURS = {"p_F": "N", "p_N": "A", "p_G": "G", "p_H": "H", "p_HF": "HF"}
BIN = ["projp", "proj", "szp", "sz", "ygn", "grp", "spark", "gtps", "gtks", "gtli", "stukel", "giviti", "lecessie", "mccg", "hl", "rst", "rstc", "het", "imt", "osr"]; ORD = ["po", "brant", "lipsitz", "hlord", "ygn", "rst", "rstc", "het", "asy", "imt", "osr"]


def read(base, pool, fam, more=""):
    D = pd.read_csv(f"{base}/{'fx_sealed' if pool == 'conf1' else 'fx'}/{pool}.csv"); D["file"] = D.file.astype(str); D = D.drop_duplicates("file"); D = D[(D.K == 2) == (fam == "bin")]
    I = pd.read_csv(f"{base}/packs/{pool}/index.csv")[["i", "file"]]; I["file"] = I.file.astype(str); D = D.merge(I.drop_duplicates("file"), on="file", how="left")
    R = pd.concat([pd.read_csv(f) for f in glob.glob(f"{base}/rivals/{pool}/{'binary' if fam == 'bin' else 'ordinal'}/c*.csv")], ignore_index=True).drop_duplicates("i"); R = R[["i"] + [c for c in R if c.startswith("p_")]]
    n0 = len(D); D = D.merge(R, on="i", how="left")
    if more:                                                                # the tests of study d1o; the global test with interactions on scaled covariates
        D = D.drop(columns=[c for c in ("p_gtli",) if c in D]).merge(pd.read_csv(f"{more}/{pool}.csv")[["i", "p_gtli", "p_rst", "p_rstc", "p_het", "p_asy", "p_imt", "p_osr"]], on="i", how="left"); assert D.p_rst.notna().mean() > .95
    assert len(D) == n0; b = glob.glob(f"{base}/rivals/{pool}/bagoft/c*.csv")
    if fam == "bin" and b:
        D = D.merge(pd.concat([pd.read_csv(f) for f in b], ignore_index=True).drop_duplicates("i")[["i", "p_bagoft"]], on="i", how="left")
    D["fam"] = fam; D["pool"] = pool; return D


def power(D, tests, rng=None):
    """{(kind, strong or all): rejection rate of every test}; tests without a value on a data set are left out of its mean."""
    out = {}
    for n, g in D.groupby("n"):
        a, b = g[g.label == 0], g[g.label == 1]
        if rng is not None:
            a = a.iloc[rng.integers(0, len(a), len(a))]; b = pd.concat([x.iloc[rng.integers(0, len(x), len(x))] for _, x in b.groupby("type")])
        H = np.full((len(b), len(tests)), np.nan)
        for k, t in enumerate(tests):
            z = np.sort(a[t].dropna().to_numpy(float)); m = len(z)
            if m < 20:
                continue
            c = z[int(np.ceil(.05 * m)) - 1]; lo, hi = np.searchsorted(z, c, "left"), np.searchsorted(z, c, "right"); g0 = (.05 * m - lo) / (hi - lo); x = b[t].to_numpy(float); H[:, k] = np.where(np.isfinite(x), (x < c) + g0 * (x == c), np.nan)
        for kind in b.type.unique():
            w = (b.type == kind).to_numpy(); s = (b.s >= 25).to_numpy(); out.setdefault((kind, "all"), []).append(H[w]); out.setdefault((kind, "strong"), []).append(H[w & s])
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore"); r = {k: np.nanmean(np.concatenate(v), 0) for k, v in out.items()}
    for w in ("all", "strong"):
        r[("mean", w)] = np.nanmean([v for k, v in r.items() if k[1] == w and k[0] != "mean"], 0)
    return r


TITLE = {"ridge": "Zigzag", "sawtooth": "Sawtooth", "step2": "Two steps", "xor": "Exclusive or", "corner3": "Corner of three", "bumpcut": "Bump, categories", "wave5": "Wave, frequency 5", "wave8": "Wave, frequency 8", "bump": "Bump", "tenths": "Levels by tenths", "notch": "Notch",
         "corner": "Corner of two", "ring": "Ring", "oblique": "Oblique wave", "checker": "Checkerboard", "product3": "Product of three", "product4": "Product of four", "wave5cut": "Wave, categories", "cornercut": "Corner, categories", "mean": "Mean"}


def bagoft(base, reps):
    """The test, the GRP test and BAGofT on the binary data sets of conf1 on which BAGofT ran."""
    D = read(base, "conf1", "bin"); D = D[D.p_bagoft.notna()].reset_index(drop=True); T = ["p_F", "p_bagoft", "p_grp"]; rng = np.random.default_rng(5); e = power(D, T)[("mean", "all")]; B = np.array([power(D, T, rng)[("mean", "all")] for _ in range(reps)])
    return dict(sets=len(D), misfit=int((D.label == 1).sum()), test=e[0], bagoft=e[1], grp=e[2], se=float(np.std(B[:, 0] - B[:, 1], ddof=1)), se_grp=float(np.std(B[:, 0] - B[:, 2], ddof=1)), level=float((D.p_bagoft[D.label == 0] <= .05).mean()))


def write(D, tex, bag):
    """Tables of the two pools and the number macros of the text (all strengths)."""
    from tables_main import NAME, TEXT, f2, f3, table
    M = {}; word = lambda v: ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen"][v]; num = lambda v: f"{int(v):,}".replace(",", "{,}")
    for pool, nm in (("conf1", ""), ("new1", "_dev")):
        q = D[(D.pool == pool) & (D.strength == "all")]; kinds = [k for k in TITLE if k in set(q.kind)]; rows = []
        for k in kinds:
            if k == "mean":
                rows.append("\\midrule")
            r = [TITLE[k]]
            for f in ("bin", "ord"):
                x = q[(q.kind == k) & (q.fam == f)].set_index("test")
                if not len(x):
                    r += ["--"] * (5 if nm else 4); continue
                b = x[x.best == 1].iloc[0]; r += [f2(x.power["N"]), f2(x.power["A"])] + ([NAME[b.name].replace("Global, smoothing", "Smoothing").replace("Information matrix", "Inf. matrix")] if nm else []) + [f2(b.power), f"{f2(b.lead)} ({f2(b.se)})"]
            rows.append(r)
        h = ["Kind"] + (["Test", "Networks", "Published", "Power", "Lead (SE)"] if nm else ["Test", "Networks", "Published", "Lead (SE)"]) * 2; c = 5 if nm else 4
        table(f"{tex}/tables/bf_newkinds{nm}.tex", h, rows, "l" + ("@{\\hspace{9pt}}" if nm else "@{\\hspace{13pt}}").join(["cclcc" if nm else "cccc"] * 2), f"& \\multicolumn{{{c}}}{{c}}{{Binary}} & \\multicolumn{{{c}}}{{c}}{{Ordinal}} \\\\ \\cmidrule(lr){{2-{1 + c}}} \\cmidrule(lr){{{2 + c}-{1 + 2 * c}}}")
        for f, fn in (("bin", "Bin"), ("ord", "Ord")):
            pre = ("NewDev" if nm else "New") + "{}" + fn; x = q[(q.kind == "mean") & (q.fam == f)].set_index("test"); b = x[x.best == 1].iloc[0]; z = q[(q.fam == f) & (q.kind != "mean") & (q.best == 1)]
            M.update({pre.format("Pow"): f3(x.power["N"]), pre.format("Alone"): f3(x.power["A"]), pre.format("Pub"): f3(b.power), pre.format("Best"): TEXT[b.name], pre.format("Lead"): f3(b.lead), pre.format("LeadSE"): f3(b.se), pre.format("AloneLead"): f3(b.alone_lead), pre.format("AloneLeadSE"): f3(b.alone_se),
                      pre.format("Kinds"): word(len(z)), pre.format("Ahead"): word(int((z.lead > 2 * z.se).sum())), pre.format("Behind"): word(int((z.lead < -2 * z.se).sum())), pre.format("Sets"): num(x.sets.iloc[0]), pre.format("Lev"): f3(x.level["N"])})
            if "H" in x.index:
                M.update({pre.format("Hand"): f3(x.power["H"]), pre.format("HandF"): f3(x.power["HF"]), pre.format("Fixed"): f3(x.power["G"])})
            y = D[(D.pool == pool) & (D.strength == "strong") & (D.kind == "mean") & (D.fam == f)].set_index("test"); b = y[y.best == 1].iloc[0]; M.update({pre.format("StrongPow"): f3(y.power["N"]), pre.format("StrongAlone"): f3(y.power["A"]), pre.format("StrongPub"): f3(b.power), pre.format("StrongLead"): f3(b.lead), pre.format("StrongLeadSE"): f3(b.se)})
    M.update(NewBagSets=num(bag["sets"]), NewBagPow=f3(bag["bagoft"]), NewBagOurs=f3(bag["test"]), NewBagSE=f3(bag["se"]))
    with open(f"{tex}/tables/numbers_bf_newkinds.tex", "w", encoding="utf-8", newline="\n") as h:
        h.write("% written by code/tables_new_kinds.py -- do not edit by hand\n" + "".join(f"\\newcommand{{\\bf{k}}}{{{v}}}\n" for k, v in M.items()))
    print(len(M), "macros")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default="data/fixed"); ap.add_argument("--out", default="../results/fixed_places"); ap.add_argument("--reps", type=int, default=400); ap.add_argument("--tex", default=""); ap.add_argument("--more", default="", help="folder with conf1.csv and new1.csv of collect_added_tests.py: the added published tests"); a = ap.parse_args(); keep = []
    for pool in ("conf1", "new1"):
        for fam, pub in (("bin", BIN), ("ord", ORD)):
            D = read(a.base, pool, fam, a.more); ours = [c for c in OURS if c in D]; tests = ours + ["p_" + t for t in pub if "p_" + t in D and D["p_" + t].notna().sum() > 50]; e = power(D, tests); rng = np.random.default_rng(3); B = [power(D, tests, rng) for _ in range(a.reps)]
            lev = {t: float((D.loc[D.label == 0, t].dropna() <= .05).mean()) for t in tests}; k0 = len(ours); print(f"\n{pool} {fam}: {int((D.label == 1).sum())} sets with a misfit, {int((D.label == 0).sum())} without; type I error rates", {t[2:]: round(v, 3) for t, v in lev.items()})
            for (kind, w), v in sorted(e.items(), key=lambda q: (q[0][1], str(q[0][0]))):
                j = k0 + int(np.nanargmax(v[k0:])); se = np.nanstd([b[(kind, w)][0] - b[(kind, w)][j] for b in B], ddof=1); sa = float(np.nanstd([b[(kind, w)][1] - b[(kind, w)][j] for b in B], ddof=1)); sn = np.nanstd([b[(kind, w)][0] - b[(kind, w)][1] for b in B], ddof=1); m = int(((D.label == 1) & ((D.type == kind) | (kind == "mean")) & ((D.s >= 25) | (w == "all"))).sum())
                keep += [dict(pool=pool, fam=fam, kind=KINDS.get(kind, kind), strength=w, sets=m, test=t[2:] if t not in OURS else OURS[t], power=v[i], lead=v[0] - v[i], se=float(np.nanstd([b[(kind, w)][0] - b[(kind, w)][i] for b in B], ddof=1)), best=int(i == j), level=lev[t], alone_lead=v[1] - v[j], alone_se=sa, gain=v[0] - v[1], gain_se=float(sn)) for i, t in enumerate(tests)]
                print(f"  {w:6s} {KINDS.get(kind, kind):10s} {m:5d}  {"  ".join(f"{OURS[c]} {v[i]:.3f}" for i, c in enumerate(ours))} | best published {tests[j][2:]:8s} {v[j]:.3f}  lead {v[0] - v[j]:+.3f} ({se:.3f})")
    D = pd.DataFrame(keep); D.round(5).to_csv(a.out + "/new kinds and published tests.csv", index=False)
    bag = bagoft(a.base, a.reps); pd.DataFrame([bag]).round(5).to_csv(a.out + "/new kinds, BAGofT.csv", index=False); print(bag)
    if a.tex:
        write(D, a.tex, bag)


if __name__ == "__main__":
    main()
