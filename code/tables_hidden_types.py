"""tables_hidden_types.py -- power on a type of misfit that was missing from the training data, with and without the fixed places.

Usage: python tables_hidden_types.py [--reps 400] [--tex FOLDER] [--out ../results/fixed_places/more]
The networks no_<type> (trained without one type) and ref_1 to ref_3 (all types), small budget, scored by fixed_places.py --odd --arm on every
second data set of the four pools (data/fixed/eval/odd); the published tests come from the store of the evaluation. Measures and
standard errors as in tables_more.py (part 'parts'). Writes tables/bf_heldout.tex, numbers_bf_heldout.tex and heldout.csv."""
import argparse, json, os
import numpy as np, pandas as pd
from report import BIN, ORD, Pool, load
from tables_more import TY, macros
from tables_main import BASE, TEXT, TYPE, f2, f3, table

PARTS = {"p2": ["p2"], "p3": ["p3"], "p5": ["p5_2", "p5_ord"], "PE": ["PE"]}; E = "data/fixed/eval/odd/"; FAM = dict(bin="Binary", ord="Ordinal")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=400); ap.add_argument("--tex", default=""); ap.add_argument("--out", default="../results/fixed_places/more"); ap.add_argument("--spec", default="data/fixed/final/spec_conf_no.json"); a = ap.parse_args(); H = []
    for q in json.load(open(a.spec, encoding="utf-8")):
        fs = [E + p + ".csv" for p in PARTS[q["pool"]]]
        if not all(os.path.exists(f) for f in fs):
            print(q["pool"], "not ready"); continue
        D = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True); M = load(dict(q, arms={"N": q["arms"]["N"]})).merge(D[["file"] + [c for c in D if c.startswith(("p_no_", "p_ref_"))]], on="file", how="inner"); print(q["pool"], len(M), "data sets")
        for fam, riv in (("bin", BIN), ("ord", ORD)):
            g = M[M.fam == fam]; pub = [r for r in riv if "p_" + r in g and g["p_" + r].notna().sum() > 50]; arms = [c[2:] for c in g if c.startswith(("p_no_", "p_ref_"))]; P = Pool(g, arms + pub); rng = np.random.default_rng(5)
            for t in sorted({c[1] for c in P.cells}):
                pick = lambda n, u, t=t: u == t; x = "no_" + TY[t]
                def stats(r):
                    e = P.adj(r, pick); return {"all": np.mean([e[f"ref_{k}F"] for k in (1, 2, 3)]), "without": e[x + "F"], "all_alone": np.mean([e[f"ref_{k}"] for k in (1, 2, 3)]), "without_alone": e[x], **{p: e[p] for p in pub}}
                e = stats(None); B = pd.DataFrame([stats(np.random.default_rng(rng.integers(1 << 31))) for _ in range(a.reps)]); b = max(pub, key=lambda r: np.nan_to_num(e[r], nan=-1)); se = lambda x, y: float((B[x] - B[y]).std())
                H.append(dict(pool=q["pool"], fam=fam, type=TY[t], best=b, pub=e[b], **{k: e[k] for k in ("all", "without", "all_alone", "without_alone")}, loss_se=se("without", "all"), loss_alone_se=se("without_alone", "all_alone"), over_se=se("without", b), over_alone_se=se("without_alone", b), gain_se=se("without", "without_alone")))
    H = pd.DataFrame(H); os.makedirs(a.out, exist_ok=True); H.to_csv(a.out + "/heldout.csv", index=False); M, rows = {}, []; w = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"]; S = []
    for t, tt in TYPE.items():
        r = [tt]
        for f in FAM:
            q = H[(H.type == t) & (H.fam == f)]
            if not len(q):
                r += ["--"] * 5; continue
            k = len(q); sd = lambda c: np.sqrt((q[c] ** 2).sum()) / k; m = q[["all", "without", "all_alone", "without_alone", "pub"]].mean(); over, over_a = m["without"] - m["pub"], m["without_alone"] - m["pub"]
            r += [f2(m["all"]), f2(m["without"]), f2(m["without_alone"]), f2(m["pub"]), f"{f2(over)} ({f2(sd('over_se'))})"]; n = dict(bin="Bin", ord="Ord")[f] + t.capitalize()
            S.append(dict(cell=n, loss=m["all"] - m["without"], loss_alone=m["all_alone"] - m["without_alone"], over=over / sd("over_se"), over_alone=over_a / sd("over_alone_se"), gain=m["without"] - m["without_alone"], gain_se=sd("gain_se")))
            M.update({f"HeldAll{n}": f3(m["all"]), f"HeldOut{n}": f3(m["without"]), f"HeldAlone{n}": f3(m["without_alone"]), f"HeldPub{n}": f3(m["pub"]), f"HeldOver{n}": f3(over), f"HeldOverSE{n}": f3(sd("over_se"))})
        rows.append(r)
    S = pd.DataFrame(S); print(S.round(3).to_string()); M.update(HeldLossMin=f3(S.loss.min()), HeldLossMax=f3(S.loss.max()), HeldLossAloneMin=f3(S.loss_alone.min()), HeldLossAloneMax=f3(S.loss_alone.max()), HeldLossMean=f3(S.loss.mean()), HeldLossAloneMean=f3(S.loss_alone.mean()), HeldGainMean=f3(S.gain.mean()),
        HeldCells=w[len(S)], HeldAhead=w[int((S.over > 2).sum())], HeldBehind=w[int((S.over < -2).sum())], HeldAheadAlone=w[int((S.over_alone > 2).sum())], HeldBehindAlone=w[int((S.over_alone < -2).sum())], HeldLow=f3(min(float(M["HeldOut" + c].replace("$-$", "-")) for c in S.cell)))
    print("behind:", list(S.cell[S.over < -2]), "| alone:", list(S.cell[S.over_alone < -2])); print("\n".join(" | ".join(r) for r in rows))
    if a.tex:
        table(f"{a.tex}/tables/bf_heldout.tex", ["Type"] + ["All", "Without", "Alone", "Published", "Lead (SE)"] * 2, rows, "lccccc@{\\hspace{9pt}}ccccc", "& \\multicolumn{5}{c}{Binary} & \\multicolumn{5}{c}{Ordinal} \\\\ \\cmidrule(lr){2-6} \\cmidrule(lr){7-11}"); macros(a, "heldout", M)


if __name__ == "__main__":
    main()
