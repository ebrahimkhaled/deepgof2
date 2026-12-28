"""tables_more.py -- the further tables and number macros of the evaluation section; the main tables come from
tables_main.py.

Usage: python tables_more.py [--main N] [--tex paper] [--out results/further] [--reps 400] PART=PATH ...
  hard=DIR      folder with null_N, null_L, null_B, each with {a,b,c}_{p2,p3}/{meta,F}: sets without misfit that are hard for the test
                (a all slopes zero, b small slopes, c one slope zero); the direct network is read from results/hard_direct
  parts=FILE    spec (JSON) of the pools for the versions with replaced parts and for the networks that miss one type of misfit: list of
                {"pool", "meta", "arms": {name: folder}, "rivals": [folders]}; names end in _1, _2, _3 for the repeats of one version
  places=FILE   csv of places.py; placesp=DIR the scores (rows_*.csv with file and p_net) of the test on the same pool
  known=FILE    MEANS_known.csv
Each part that is named is written as <tex>/tables/bf_<part>.tex; all macros go into <tex>/tables/numbers_bf_<part>.tex, and the numbers
behind a table into <out>/<part>.csv.
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

from report import Pool, cut, rd
from tables_main import BASE, BIN, NAME, ORD, TEXT, TYPE, f2, f3, table

FAM = dict(bin="Binary", ord="Ordinal"); TY = {1: "smooth", 2: "interaction", 3: "link", 4: "npo", 5: "scale", 6: "mixture"}
VERSION = dict(N="Draws", L="Leverage", B="Refits", A="Networks")
num = lambda v: f"{int(v):,}".replace(",", "{,}")


def macros(a, part, M):
    with open(f"{a.tex}/tables/numbers_bf_{part}.tex", "w", encoding="utf-8", newline="\n") as h:
        h.write("% written by code/tables_more.py\n" + "".join(f"\\newcommand{{\\bf{k}}}{{{v}}}\n" for k, v in M.items()))
    print(part, len(M), "macros")


def hard(a, d):
    """Type I error rate on the hard sets without misfit, by design and by the number of parameters for each observation."""
    M = {}; parts = []
    for w in "abc":
        for q in ("p2", "p3"):
            t = None
            for v in a.versions.split(","):
                f = f"{d}/null_{v}/{w}_{q}"
                if not os.path.isdir(f):
                    continue
                if t is None:
                    t = rd(f + "/meta"); t = t[t.fit_ok == 1][["file", "n", "K", "p"]]
                t = t.merge(rd(f + "/F")[["file", "p_net"]].rename(columns={"p_net": v}), on="file")
            t["key"] = f"{w}/{q}/" + t.file; t["design"] = w; parts.append(t)
    D = pd.concat(parts, ignore_index=True)
    r = pd.read_csv("results/hard_direct/rows.csv", usecols=["file", "R_p"]).rename(columns={"file": "key", "R_p": "R"})
    D = D.merge(r, on="key", how="left"); D["load"] = (D.p + D.K - 1) / D.n; D["fam"] = np.where(D.K == 2, "bin", "ord")
    vs = [a.main] + [v for v in a.versions.split(",") if v != a.main and v in D] + ["R"]; rows, keep = [], []
    cuts = [(0, .02, "Below 0.02"), (.02, .04, "0.02 to 0.04"), (.04, .06, "0.04 to 0.06"), (.06, 1, "Above 0.06")]
    sel = [(n, D.design == w) for w, n in (("a", "All slopes zero"), ("b", "Small slopes"), ("c", "One slope zero"))] + ["\\midrule"]
    sel += [(n, (D.load > lo) & (D.load <= hi)) for lo, hi, n in cuts]
    for s in sel:
        if isinstance(s, str):
            rows.append(s); continue
        out = [s[0]]
        for f in FAM:
            g = D[s[1] & (D.fam == f)]; out.append(num(len(g)) if len(g) else "--")
            for v in vs:
                p = g[v].dropna(); x = float((p <= .05).mean()) if len(p) else np.nan; out.append(f3(x))
                keep.append(dict(row=s[0], fam=f, test=v, sets=len(p), level=x, se=np.sqrt(.05 * .95 / len(p)) if len(p) else np.nan, level01=float((p <= .01).mean()) if len(p) else np.nan, level10=float((p <= .1).mean()) if len(p) else np.nan))
        rows.append(out)
    names = dict(VERSION, R="Direct"); head = [""] + (["Sets"] + [names[v] for v in vs]) * 2; k = 1 + len(vs)
    table(f"{a.tex}/tables/bf_hard.tex", head, rows, "l" + ("r" + "c" * len(vs)) * 2,
          f"& \\multicolumn{{{k}}}{{c}}{{Binary}} & \\multicolumn{{{k}}}{{c}}{{Ordinal}} \\\\ \\cmidrule(lr){{2-{1 + k}}} \\cmidrule(lr){{{2 + k}-{1 + 2 * k}}}")
    K = pd.DataFrame(keep); K.to_csv(a.out + "/hard.csv", index=False); M["HardSets"] = num(len(D))
    for w, nm in (("a", "Zero"), ("b", "Small"), ("c", "One")):
        for v in vs:
            p = D.loc[D.design == w, v].dropna()
            for c, t in (("", .05), ("Ten", .10), ("OnePct", .01)):
                M[f"Hard{nm}V{v}{c}"] = f3(float((p <= t).mean()))
            M[f"Hard{nm}SE"] = f3(np.sqrt(.05 * .95 / len(p))); M[f"Hard{nm}SETen"] = f3(np.sqrt(.1 * .9 / len(p)))
    for v in vs:
        q = K[(K.test == v) & (K.sets >= 100)]; M[f"HardMinV{v}"], M[f"HardMaxV{v}"] = f3(q.level.min()), f3(q.level.max())
    macros(a, "hard", M); print(K.pivot_table(index=["fam", "row"], columns="test", values="level", sort=False).round(3).to_string())


def frames(spec):
    """[(pool, data frame)] with p_<arm> for every arm and published test."""
    for q in json.load(open(spec, encoding="utf-8")):
        M = rd(q["meta"]); M = M[M.fit_ok == 1]
        for nm, f in q["arms"].items():
            M = M.merge(rd(f)[["file", "p_net"]].rename(columns={"p_net": "p_" + nm}), on="file", how="inner")
        for f in q.get("rivals", []):
            r = pd.concat([pd.read_csv(g) for g in glob.glob(os.path.join(f, "*.csv"))], ignore_index=True).drop_duplicates("file")
            M = M.merge(r[["file"] + [c for c in r if c.startswith("p_") and c not in M]], on="file", how="left")
        yield q["pool"], M.reset_index(drop=True), list(q["arms"])


ROWS = [("fixed", "Fixed places alone"), ("hand", "Nothing learned"), ("handf", "\\quad and fixed places"), ("fix", "Learned combinations"), ("allfix", "\\quad all training data"), ("own", "Hidden layers, no means"), ("ref", "Network"),
        ("allref", "\\quad all training data"), ("full", "\\quad networks of the test"),
        ("nets", "Five networks"), ("dg", "\\quad and fixed places"),
        ("dir", "Direct network"), ("dirw", "\\quad twice the width")]


def parts(a, spec):
    """Size-adjusted power when parts are replaced (mean of the repeats, SE of the difference from 'ref'), and power on each type of misfit
    for networks that never saw it. Standard errors from bootstrap samples of the data sets, the same for all versions."""
    T, H, E, G, one = [], [], [], [], []
    for pool, D, arms in frames(spec):
        stem = {}
        for x in arms:
            stem.setdefault(x.rsplit("_", 1)[0] if x[-2:] in ("_1", "_2", "_3") else x, []).append(x)
        riv = [c[2:] for c in D if c.startswith("p_") and c[2:] in NAME and D[c].notna().sum() > 50]
        for f, g in (("bin", D[D.K == 2]), ("ord", D[D.K > 2])):
            tests = arms + [r for r in riv if g["p_" + r].notna().sum() > 50]; P = Pool(g, tests); types = sorted({c[1] for c in P.cells})
            def stats(rng):
                s = rng.integers(1 << 31) if rng is not None else None
                out = {}
                for t in [0] + types:
                    e = P.adj(np.random.default_rng(s) if s is not None else None, (lambda n, u, t=t: u == t) if t else None)
                    for nm, xs in stem.items():
                        out[(nm, t)] = np.mean([e[x] for x in xs])
                    out.update({(r, t): e[r] for r in tests if r not in arms})
                return out
            one.append({k: v for k, v in P.adj(None).items() if k in arms}); est = stats(None); rng = np.random.default_rng(5); bs = pd.DataFrame([stats(rng) for _ in range(a.reps)]); hand = max((x for x in stem if x.startswith("hand") and x != "handf"), key=lambda x: est[(x, 0)], default=None)
            for nm in stem:
                if nm.startswith("no_"):
                    continue
                T.append(dict(pool=pool, fam=f, arm=nm, adj=est[(nm, 0)], lead=est[("ref", 0)] - est[(nm, 0)], se=float((bs[[("ref", 0)]].iloc[:, 0] - bs[[(nm, 0)]].iloc[:, 0]).std()), besthand=int(nm == hand)))
            if "allfix" in stem:                                               # gain from the hidden layers, and from more training data without them
                d = lambda x, y: (est[(x, 0)] - est[(y, 0)], float((bs[[(x, 0)]].iloc[:, 0] - bs[[(y, 0)]].iloc[:, 0]).std()))
                G.append(dict(pool=pool, **{k: v for nm, (x, y) in dict(LayersAll=("allref", "allfix"), DataFix=("allfix", "fix"), DataRef=("allref", "ref")).items()
                                            for k, v in zip((nm, nm + "SE"), d(x, y))}))
            pub = [r for r in tests if r not in arms]
            for t in types:
                x = "no_" + TY[t]
                if x in stem:
                    b = max(pub, key=lambda r: np.nan_to_num(est[(r, t)], nan=-1)) if pub else None
                    H.append(dict(pool=pool, fam=f, type=TY[t], all=est[("ref", t)], without=est[(x, t)], loss_se=float((bs[[("ref", t)]].iloc[:, 0] - bs[[(x, t)]].iloc[:, 0]).std()),
                                  best=b, pub=est[(b, t)] if b else np.nan, over_se=float((bs[[(x, t)]].iloc[:, 0] - bs[[(b, t)]].iloc[:, 0]).std()) if b else np.nan))
            b = max(pub, key=lambda r: np.nan_to_num(est[(r, 0)], nan=-1)); E.append(dict(pool=pool, fam=f, sets=len(g), best=b, adj=est[(b, 0)]))
    T, H = pd.DataFrame(T), pd.DataFrame(H); M = {}; T.to_csv(a.out + "/parts.csv", index=False)
    pools = list(dict.fromkeys(T.pool)); TT = dict(p2="Basic", p3="Broad", p5="Held-out", PE="Textbook", PL="Textbook")
    rows = []
    for nm, title in ROWS:
        if nm in a.leave.split(","):
            continue
        q = T[T.besthand == 1] if nm == "hand" else T[T.arm == nm]
        if not len(q):
            continue
        r = [title]
        for p in pools:
            for f in FAM:
                v = q[(q.pool == p) & (q.fam == f)]; r.append(f3(v.adj.iloc[0]) if len(v) else "--")
        k = len(q); r += [f3(q.adj.mean()), "" if nm == "ref" else f3(-q.lead.mean()) + " (" + f3(np.sqrt((q.se ** 2).sum()) / k) + ")"]; rows.append(r)
        s = dict(fixed="Fixed", handf="HandF", nets="Nets", dg="Dg", hand="Hand", fix="Fix", own="Own", ref="Ref", full="Full", dir="Dir", dirw="DirW", allfix="AllFix", allref="AllRef")[nm]
        M[f"Part{s}"], M[f"PartLoss{s}"], M[f"PartLossSE{s}"] = f3(q.adj.mean()), f3(q.lead.mean()), f3(np.sqrt((q.se ** 2).sum()) / k)
        if nm in ("hand", "ref"):
            v = q[(q.pool == "PE") & (q.fam == "bin")]
            if len(v):
                M[f"Part{s}TextBin"] = f3(v.adj.iloc[0])
        for nmset, ps in (("Sim", ("p2", "p3")), ("Real", ("p5", "PE", "PL"))):
            v = q[q.pool.isin(ps)]
            if len(v):
                M[f"PartLoss{s}{nmset}"], M[f"PartLossSE{s}{nmset}"] = f3(v.lead.mean()), f3(np.sqrt((v.se ** 2).sum()) / len(v))
    one = pd.DataFrame(one).mean(); rep = [one[[f"{x}_{i}" for i in (1, 2, 3)]] for x in ("fix", "own", "ref", "full") if f"{x}_3" in one]
    M["PartRepeat"] = f3(max(v.max() - v.min() for v in rep)) if rep else ""
    if G:
        G = pd.DataFrame(G)
        for nm in ("LayersAll", "DataFix", "DataRef"):
            for nmset, ps in (("", pools), ("Sim", ("p2", "p3")), ("Real", ("p5", "PE", "PL"))):
                v = G[G.pool.isin(ps)]; M[f"Part{nm}{nmset}"], M[f"Part{nm}SE{nmset}"] = f3(v[nm].mean()), f3(np.sqrt((v[nm + "SE"] ** 2).sum()) / len(v))
    E = pd.DataFrame(E); M["PartPub"] = f3(E.adj.mean()); rows += ["\\midrule", ["Best published test"] + [f3(E[(E.pool == p) & (E.fam == f)].adj.iloc[0]) for p in pools for f in FAM] + [f3(E.adj.mean()), ""]]
    g = "& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{TT[p]}}}" for p in pools) + " & & \\\\ " + " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(pools)))
    table(f"{a.tex}/tables/bf_parts.tex", ["Version"] + ["Binary", "Ordinal"] * len(pools) + ["Mean", "Change (SE)"], rows, "l" + "c" * (2 * len(pools) + 2), g); macros(a, "parts", M)
    print(T.pivot_table(index="arm", columns=["pool", "fam"], values="adj", sort=False).round(3).to_string()); print("\n".join(" | ".join(r) for r in rows))
    if len(H):
        H.to_csv(a.out + "/heldout.csv", index=False); rows, M = [], {}; losses, overs = [], []
        for t, tt in TYPE.items():
            r = [tt]
            for f in FAM:
                q = H[(H.type == t) & (H.fam == f)]
                if not len(q):
                    r += ["--"] * 4; continue
                k = len(q); se = lambda c: np.sqrt((q[c] ** 2).sum()) / k; loss, over = (q["without"] - q["all"]).mean(), (q["without"] - q["pub"]).mean()
                losses.append(-loss); overs.append(over / se("over_se"))
                r += [f2(q["all"].mean()), f2(q["without"].mean()), f2(q["pub"].mean()), f2(over) + " (" + f2(se("over_se")) + ")"]
                s = dict(bin="Bin", ord="Ord")[f] + t.capitalize()
                M[f"HeldAll{s}"], M[f"HeldOut{s}"], M[f"HeldPub{s}"], M[f"HeldLoss{s}"], M[f"HeldLossSE{s}"], M[f"HeldOver{s}"], M[f"HeldOverSE{s}"] = (f3(v) for v in (q["all"].mean(), q["without"].mean(), q["pub"].mean(), loss, se("loss_se"), over, se("over_se")))
            rows.append(r)
        table(f"{a.tex}/tables/bf_heldout.tex", ["Type"] + ["All types", "Without", "Published", "Lead (SE)"] * 2, rows, "l" + "cccc" * 2,
              "& \\multicolumn{4}{c}{Binary} & \\multicolumn{4}{c}{Ordinal} \\\\ \\cmidrule(lr){2-5} \\cmidrule(lr){6-9}")
        w = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"]; M["HeldLossMin"], M["HeldLossMax"] = f3(min(losses)), f3(max(losses))
        M["HeldCells"], M["HeldAhead"], M["HeldBehind"] = w[len(overs)], w[sum(v > 2 for v in overs)], w[sum(v < -2 for v in overs)]
        macros(a, "heldout", M); print("\n".join(" | ".join(r) for r in rows))


def places(a, f, scores):
    """How often the covariate or pair that carries the misfit comes first, over all data sets with a misfit and over the rejected ones."""
    D = pd.read_csv(f).merge(rd(scores)[["file", "p_net"]], on="file", how="inner"); D["fam"] = np.where(D.K == 2, "bin", "ord"); D = D[D.m > 1]; M, rows, keep = {}, [], []
    for t, tt, need in ((1, "Smooth", 1), (4, "Non-proportional", 1), (5, "Scale", 1), (2, "Interaction", 0)):
        r = [tt]
        for fam in FAM:
            g = D[(D.type == t) & (D.fam == fam)]; g = g[g.r_net.notna()]; q = g[g.p_net <= .05]
            if len(q) < 10:
                r += ["--"] * 5; continue
            x = dict(all=len(g), rejected=len(q), first=(q.r_net == 1).mean(), two=(q.r_net <= 2).mean(), term=(q.r_term == 1).mean() if q.r_term.notna().any() else np.nan, chance=(1 / q.m).mean(), first_all=(g.r_net == 1).mean())
            r += [num(len(q)), f2(x["first"]), f2(x["two"]), f2(x["term"]), f2(x["chance"])]; keep.append(dict(type=TY[t], fam=fam, **x))
            s = dict(bin="Bin", ord="Ord")[fam] + TY[t].capitalize(); M["Place" + s], M["PlaceTwo" + s], M["PlaceTerm" + s], M["PlaceChance" + s] = r[-4:]
        rows.append(r)
    pd.DataFrame(keep).to_csv(a.out + "/places.csv", index=False)
    table(f"{a.tex}/tables/bf_places.tex", ["Misfit"] + ["Sets", "First", "Top two", "One term", "Chance"] * 2, rows, "l" + "rcccc" * 2,
          "& \\multicolumn{5}{c}{Binary} & \\multicolumn{5}{c}{Ordinal} \\\\ \\cmidrule(lr){2-6} \\cmidrule(lr){7-11}")
    v = [float(M[f"Place{k}"]) for k in ("BinSmooth", "OrdSmooth", "OrdNpo", "BinInteraction", "OrdInteraction")]; w = [float(M[f"PlaceTerm{k}"]) for k in ("BinSmooth", "OrdSmooth", "OrdNpo", "BinInteraction", "OrdInteraction")]
    M["PlaceMin"], M["PlaceMax"], M["PlaceTermMin"], M["PlaceTermMax"] = f2(min(v)), f2(max(v)), f2(min(w)), f2(max(w)); macros(a, "places", M); print("\n".join(" | ".join(r) for r in rows))


def known(a, f):
    """Real data sets with a missing term that a published analysis names: detection and false alarms."""
    D = pd.read_csv(f); D = D[D.n.astype(str) == "all"]; blocks = ("detection, simple model", "false alarms, adequate model"); M = {}
    g = lambda b, gr, m: D[(D.block == b) & (D.group == gr) & (D.method == m)]
    order = [("N", "DeepGOF-2"), *((("L", "\\quad leverage factor"), ("A", "\\quad networks alone"), ("HF", "\\quad nothing learned")) if a.short else ()), ("R", "Direct network"), *((t, NAME[t]) for t in BIN), ("asy", NAME["asy"]), ("po", NAME["po"]), ("brant", NAME["brant"]), ("lipsitz", NAME["lipsitz"]), ("hlord", NAME["hlord"]), ("term", "Told the term")]
    rows = []
    for m, nm in order:
        r = [nm]
        for b in blocks:
            for gr in ("bin", "bin1", "ord"):
                q = g(b, gr, m); r.append(f2(q.rate.iloc[0]) + " (" + f"{q.se.iloc[0]:.3f}" + ")" if len(q) else "--")
                if len(q):
                    M[("Known" if b == blocks[0] else "Alarm") + dict(bin="Bin", bin1="Single", ord="Ord")[gr] + m.capitalize()] = f3(q.rate.iloc[0])
        if any(v != "--" for v in r[1:]):
            rows += (["\\midrule"] if m == "term" else []) + [r]; label = globals().setdefault("LABEL", {}); label[nm] = m
    if a.short:
        keep = set(a.short.split(",")); table(f"{a.tex}/tables/bf_known.tex", ["Test", "Binary", "Binary, $p = 1$", "Ordinal", "Binary", "Binary, $p = 1$", "Ordinal"], [r for r in rows if isinstance(r, str) or label[r[0]] in keep], "lcccccc",
              "& \\multicolumn{3}{c}{Detection} & \\multicolumn{3}{c}{False alarm} \\\\ \\cmidrule(lr){2-4} \\cmidrule(lr){5-7}")
    table(f"{a.tex}/tables/bf_known{'_full' if a.short else ''}.tex", ["Test", "Binary", "Binary, $p = 1$", "Ordinal", "Binary", "Binary, $p = 1$", "Ordinal"], rows, "lcccccc",
          "& \\multicolumn{3}{c}{Detection} & \\multicolumn{3}{c}{False alarm} \\\\ \\cmidrule(lr){2-4} \\cmidrule(lr){5-7}")
    # the false alarms of the binary models with two or more covariates, for the coronary data by sample size and for the other sets
    import known_misfit_report as K
    d = os.path.dirname(os.path.abspath(f)); S = pd.read_csv(d + "/SETS_known.csv"); A = K.blocks(K.grouped(pd.read_csv(d + "/RATES_known.csv"), S), S)[K.ALARM]; A = A[A.grp == "bin"]
    u = D[(D.block == "detection, simple model, sets not used to choose the network") & (D.group == "bin")].set_index("method").rate
    M["KnownBinNewN"], M["KnownBinNewProj"] = f3(u[a.main]), f3(u[["proj", "projp"]].max())
    pub = [t for t in dict.fromkeys(BIN + ORD) if t != "gtlir"]                                                    # the published tests with the highest detection rate, by name
    for gr, nm in (("bin", "Bin"), ("bin1", "Single"), ("ord", "Ord")):
        v = D[(D.block == blocks[0]) & (D.group == gr) & D.method.isin(pub)].set_index("method").rate; M["KnownBest" + nm], M["KnownBestRate" + nm] = TEXT[v.idxmax()], f3(v.max())
    v = u[[t for t in pub if t in u.index]]; M["KnownNewBest"], M["KnownNewBestRate"] = TEXT[v.idxmax()], f3(v.max())
    for n, c in ((100, "A"), (200, "B"), (400, "C"), (800, "D")):
        q = A[(A.set == "cath") & (A.n == n) & (A.method == a.main)]; M["AlarmCath" + c] = f2(q.rate.iloc[0])
    for m, nm in ((a.main, ""), ("L", "Lev"), ("projp", "Proj"), ("proj", "Raw")):
        q = A[(A.set != "cath") & (A.method == m)]
        if len(q):
            M["AlarmOther" + nm], M["AlarmOther" + nm + "SE"] = f2(q.rate.mean()), f3(np.sqrt((q.se ** 2).sum()) / len(q))
    # the ordinal sets one by one, and the table of all data sets for the online appendix
    A = K.grouped(pd.read_csv(d + "/RATES_known.csv"), S); A = A[(A.pool == "L1") & (A.set != "mental")]; mean = lambda s, m: A[A.set.isin(s) & (A.method == m)].rate.mean()          # every data set and sample size counts alike, as in the table
    for m, nm in ((a.main, "N"), ("po", "Po"), ("term", "Term")):
        if nm != "Term":
            M["KnownWomen" + nm] = f2(mean(["womenlf"], m))
        M["KnownWvs" + nm], M["KnownNamed" + nm] = f2(mean(["wvs"], m)), f2(mean(["pneumo", "housing"], m))
    print({k: v for k, v in M.items() if k.startswith(("AlarmCath", "AlarmOther", "KnownWvs", "KnownNamed"))}); bysets(a, K.grouped(pd.read_csv(d + "/RATES_known.csv"), S), S)
    macros(a, "known", M); print("\n".join(r if isinstance(r, str) else " | ".join(r) for r in rows))


def bysets(a, A, S):
    """Detection and false alarms of the main tests for every data set and sample size."""
    good = set(S[S.corrected_adequate.astype(str).str.upper() == "TRUE"].set); NM = dict(cowles="\\texttt{Cowles}", wells="\\texttt{Wells}", mroz="\\texttt{PSID1976}", beetles="Beetles", burn="Burn injury", evans="\\texttt{Evans}", cath="Coronary disease",
              duration="Coronary disease, duration", womenlf="\\texttt{Womenlf}", wvs="\\texttt{WVS}", pneumo="\\texttt{pneumo}", housing="\\texttt{housing}", mental="Mental health"); ns = (100, 200, 400, 800)
    val = lambda pool, s, m, n: (lambda q: f2(q.rate.iloc[0]) if len(q) else "")(A[(A.pool == pool) & (A.set == s) & (A.method == m) & (A.n == n)])
    T = [("bin", "Binary models", "proj", "Projection, raw"), ("ord", "Ordinal models", "po", "PO score")]; rows = []
    for fam, title, riv, rn in T:
        rows += (["\\midrule"] if rows else []) + [f"\\multicolumn{{10}}{{l}}{{\\emph{{{title}}}}} \\\\"]
        for s in [s for s in S.set if S.set_index("set").fam[s] == fam]:
            first = NM[s]
            for m, nm in ((a.main, "DeepGOF-2"), (riv, rn), ("term", "Told the term")):
                det = [val("L1", s, m, n) if s != "mental" else "" for n in ns]
                al = [val("L1" if s == "mental" else "L2", s, m, n) if (s in good or s == "mental") and m != "term" else "" for n in ns]
                if any(det + al):
                    rows.append([first, nm] + det + al); first = ""
    table(f"{a.tex}/tables/bf_knownbyset.tex", ["Data set", "Test"] + [str(n) for n in ns] * 2, rows, "ll" + "c" * 8, "& & \\multicolumn{4}{c}{Detection, $n$} & \\multicolumn{4}{c}{False alarm, $n$} \\\\ \\cmidrule(lr){3-6} \\cmidrule(lr){7-10}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what", nargs="+"); ap.add_argument("--main", default="N"); ap.add_argument("--tex", default=BASE + "/paper")
    ap.add_argument("--out", default=BASE + "/results/further"); ap.add_argument("--reps", type=int, default=400); ap.add_argument("--leave", default="", help="rows left out of the table of the parts"); ap.add_argument("--short", default="", help="tests in the short table of the real data; the full one is then bf_known_full.tex"); ap.add_argument("--versions", default="N,L,B", help="versions in the table of the hard data sets"); a = ap.parse_args()
    q = dict(v.split("=", 1) for v in a.what); os.makedirs(a.out, exist_ok=True); os.makedirs(a.tex + "/tables", exist_ok=True)
    if "hard" in q:
        hard(a, q["hard"])
    if "parts" in q:
        parts(a, q["parts"])
    if "places" in q:
        places(a, q["places"], q["placesp"])
    if "known" in q:
        known(a, q["known"])


if __name__ == "__main__":
    main()
