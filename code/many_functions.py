"""many_functions.py -- type I error rate when the place of all covariates has many functions (check of the lemma on a growing number of functions).

Usage: python many_functions.py --out FOLDER [--sets 1000] [--ns 100,400] [--many 60,240,960] [--Ks 2,4] [--rows 6000] [--budget 6e6]
       python many_functions.py --out FOLDER --tex FOLDER      number macros from the finished cells
Data sets: the design of consistency.py (five covariates, random slopes) without a misfit. The place of all covariates gets the products of
cosines with the smallest sums of squares, --many of them whatever n is (the test stops at min(60, n/3)); everything else is the test. The same
data sets and the same draws are used for every number of functions, so the rates can be compared in pairs. One csv a cell; a finished cell is skipped."""
import argparse, os, sys, time
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
import torch
import consistency as C
import fixed_places as F

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--sets", type=int, default=1000); ap.add_argument("--ns", default="100,400"); ap.add_argument("--many", default="60,240,960"); ap.add_argument("--Ks", default="2,4")
ap.add_argument("--rows", type=int, default=6000); ap.add_argument("--budget", type=float, default=6e6); ap.add_argument("--tex", default=""); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
ns, many, Ks = ([int(v) for v in x.split(",")] for x in (a.ns, a.many, a.Ks))

if a.tex:
    D = pd.concat([pd.read_csv(f"{a.out}/{f}") for f in sorted(os.listdir(a.out)) if f.endswith(".csv")]); f3 = lambda v: f"{v + 1e-9:.3f}"; num = lambda v: f"{int(v):,}".replace(",", "{,}")
    r = D.groupby(["K", "n", "functions"]).p_F.agg(lambda v: (v <= .05).mean()); print(r.unstack().round(4).to_string()); P = D.pivot_table(index=["K", "n", "file"], columns="functions", values="p_F"); c = sorted(P); M = dict(ManyFew=num(c[0]), ManyMid=num(c[1]), ManyTop=num(c[2]))
    for nm, k in (("Mid", c[1]), ("Top", c[2])):                                 # the same data sets with the smallest number of functions and with k functions
        q = P[[c[0], k]].dropna(); x = (q[k] <= .05).astype(float) - (q[c[0]] <= .05).astype(float); d = (q[k] - q[c[0]]).abs().max()
        print(k, "functions:", len(q), "sets, rate", (q[k] <= .05).mean(), "against", (q[c[0]] <= .05).mean(), "change", round(x.mean(), 4), "SE", round(x.std() / np.sqrt(len(x)), 4), "largest change of a p-value", d, "models", sorted(set(q.index.get_level_values("K"))))
        M.update({f"Many{nm}Sets": num(len(q)), f"Many{nm}Level": f3((q[k] <= .05).mean()), f"Many{nm}Low": f3((q[c[0]] <= .05).mean()), f"Many{nm}Change": f3(d)})
    M["ManySE"] = f3(np.sqrt(.05 * .95 / len(P[[c[0], c[1]]].dropna())))
    open(a.tex + "/tables/numbers_bf_many.tex", "w", encoding="utf-8", newline="\n").write("% written by code/many_functions.py -- do not edit by hand\n" + "".join(f"\\newcommand{{\\bf{k}}}{{{v}}}\n" for k, v in M.items())); print(M); sys.exit()

C.SIZE["none"] = 0.0                                                             # no misfit, seeds of their own
real_orders = F.orders
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(2)
if dev.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(.35)
nets = [F.load_m(F.MODELS + f"s{k}", dev) for k in range(1, 6)]
for n in ns:
    for K in Ks:
        S = None
        for m in many:
            f = f"{a.out}/none_{K}_{n}_{m}.csv"
            if os.path.exists(f):
                continue
            t0 = time.time(); S = S or [C.one("none", K, n, r) for r in range(a.sets)]; t1 = time.time()
            F.orders = lambda p, most, m=m: real_orders(p, m)                    # m functions, also for small n
            made = len(real_orders(S[0]["p"], m)); rows = max(n, int(a.rows * min(1, (300 / (made * (K - 1 if K > 2 else 1))) ** 2)))      # smaller batches for large matrices
            res = F.run(S, nets, None, dev, rows, a.budget)[0]; d = pd.DataFrame(F.rows_of([dict(file=s["file"], n=n, K=K, p=s["p"], label=0, type=0, sub=0, s=0.0) for s in S], res)); d["functions"] = made
            d.to_csv(f + ".tmp", index=False); os.replace(f + ".tmp", f)
            print(K, n, made, "functions: test", (d.p_F <= .05).mean(), "fixed places alone", (d.p_G <= .05).mean(), f"made {t1 - t0:.0f} s, scored {time.time() - t1:.0f} s", flush=True)
