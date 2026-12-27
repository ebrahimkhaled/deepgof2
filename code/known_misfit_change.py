"""known_misfit_change.py -- what the fixed places cost on the real data sets with a known missing term.

Usage: python known_misfit_change.py [--tex FOLDER] [--out ../results/fixed_places/more]

The test and the networks alone were run on the same subsamples, so their rejections are compared in pairs. The change is taken in every
cell (data set and sample size) and averaged with equal weight, as in the table of the paper; standard errors are over the random subsamples.
Writes known_change.csv, and with --tex the macros tables/numbers_bf_knownchange.tex. It stops when the averaged rates of the two tests
are not those of MEANS_known.csv, from which the table is made."""
import argparse
import numpy as np, pandas as pd
import known_misfit_report as K

ap = argparse.ArgumentParser(); ap.add_argument("--tex", default=""); ap.add_argument("--out", default="../results/fixed_places/more"); a = ap.parse_args()
IN, S = "../results/known_misfit/", "data/fixed/final/scores/known_misfit/"
sets = pd.read_csv(IN + "SETS_known.csv", keep_default_na=False, na_values=["NA"])
sets["corrected_adequate"] = sets.corrected_adequate.map({"TRUE": True, "FALSE": False, True: True, False: False})

cells = []
for pool in ("L1", "L2"):
    d = pd.read_csv(f"{IN}ROWS_{pool}.csv", low_memory=False)
    for v in ("N", "A"):                                                       # N the test, A the networks alone
        q = pd.read_csv(f"{S}{pool}_{v}/rows_0.csv")[["file", "p_net"]].rename(columns={"p_net": "new"})
        d["p_" + v] = d[["file"]].merge(q, on="file", how="left").new.to_numpy()
    for (st, fam, n), g in d[(d.full == 0) & d.done].groupby(["set", "fam", "n"], sort=False):
        h = g.loc[g.fit_ok == 1, ["p_N", "p_A"]].dropna() <= .05; x = h.p_N.astype(float) - h.p_A.astype(float)
        cells.append(dict(pool=pool, set=st, fam=fam, n=n, fit_share=len(h) / len(g), m=len(h), test=h.p_N.mean(), networks=h.p_A.mean(), change=x.mean(), se=x.std(ddof=1) / np.sqrt(len(h))))
cells = pd.DataFrame(cells); blocks = K.blocks(K.grouped(cells, sets), sets)

mean = lambda g: dict(cells=len(g), test=g.test.mean(), networks=g.networks.mean(), change=g.change.mean(), se=np.sqrt((g.se ** 2).sum()) / len(g))
out = []
for block, name in ((K.DETECT, "detection"), (K.ALARM, "false alarm")):
    b = blocks[block]
    out += [dict(what=name, group=gr, set="all", **mean(g)) for gr, g in b.groupby("grp", sort=False)]
    out += [dict(what=name, group=g.grp.iloc[0], set=st, **mean(g)) for st, g in b.groupby("set", sort=False)]
T = pd.DataFrame(out); print(T.round(4).to_string(index=False))

ref = pd.read_csv("../results/fixed_places/real/MEANS_known.csv"); ref = ref[ref.n.astype(str) == "all"]
for r in T[T.set == "all"].itertuples():
    for v, got in (("N", r.test), ("A", r.networks)):
        want = ref[(ref.block == (K.DETECT if r.what == "detection" else K.ALARM)) & (ref.group == r.group) & (ref.method == v)].rate
        assert len(want) == 1 and abs(want.iloc[0] - got) < 2e-5, (r.what, r.group, v, got, want.tolist())
print("rates agree with the table of the paper")
T.to_csv(a.out + "/known_change.csv", index=False, float_format="%.5f")

if a.tex:
    f3 = lambda v: f"{v + 1e-9:.3f}"; one = lambda w, g, s="all": T[(T.what == w) & (T.group == g) & (T.set == s)].iloc[0]; M = {}
    for nm, g in (("Bin", "bin"), ("Single", "bin1"), ("Ord", "ord")):
        r = one("detection", g); assert r.change < 0; M["KnownLoss" + nm], M["KnownLoss" + nm + "SE"] = f3(-r.change), f3(r.se)
    D = T[(T.what == "detection") & (T.set != "all")].sort_values("change"); print(D.head(3).to_string(index=False)); two = D.head(2)
    assert set(two.set) == {"burn", "evans"}, two.set.tolist()                 # the text names these two data sets
    for s, nm in (("burn", "Burn"), ("evans", "Evans")):
        r = D[D.set == s].iloc[0]; M["KnownLoss" + nm] = f3(-r.change)
    r = D.iloc[-1]; assert r.set == "wells", r.set; M["KnownGainWells"], M["KnownGainWellsSE"] = f3(r.change), f3(r.se)
    M["KnownLossSetSE"] = f3(two.se.max()); v = T[(T.what == "detection") & (T.set == "all")].change; M["KnownLossMin"], M["KnownLossMax"] = f3(-v.max()), f3(-v.min())
    with open(a.tex + "/tables/numbers_bf_knownchange.tex", "w", encoding="utf-8", newline="\n") as h:
        h.write("% written by code/known_misfit_change.py -- do not edit by hand\n" + "".join(f"\\newcommand{{\\bf{k}}}{{{x}}}\n" for k, x in M.items()))
    print(M)
