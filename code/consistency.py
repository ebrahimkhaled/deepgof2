"""consistency.py -- power against fixed misfits that the networks do not know, as the sample grows (check of the theorem on fixed misfits).

Usage: python consistency.py --out FOLDER [--sets 400] [--ns 100,200,400,800,1600,3200] [--rows 20000] [--budget 1.5e7]
       python consistency.py --out FOLDER --tex FOLDER      table and number macros from the finished cells
Data sets: the design of theory_check.py (two normal, one gamma, one uniform and one binary covariate, slopes +-(.3, 1) for standardized
covariates, K = 2 or 4 with equal shares at the center). One function is added to the linear predictor with standard deviation SIZE, the same for every n:
  wave      sin(8 z + phase) of the first covariate          product   product of four standardized covariates, each cut at 2.5
Columns: p_F the test, p_N the networks alone, p_G the fixed places alone. One csv a cell; a finished cell is skipped."""
import argparse, os, sys, time
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
from data_files import JMAX, binary_flags
from theory_check import design
from simulate_new_kinds import fit

SIZE = {"wave": .40, "product": .35}


def one(kind, K, n, r):
    rng = np.random.default_rng([2712, list(SIZE).index(kind), K, n, r]); J = K - 1
    while True:
        X = design(rng, n); m, s = X.mean(0), X.std(0, ddof=1); Z = (X - m) / s; p = X.shape[1]; b = rng.uniform(.3, 1, p) * rng.choice([-1, 1], p); q = np.arange(1, K) / K; th = np.log(q / (1 - q))
        f = np.sin(8 * Z[:, 0] + rng.uniform(0, 2 * np.pi)) if kind == "wave" else np.prod(np.clip(Z[:, rng.choice(p, 4, replace=False)], -2.5, 2.5), 1); f = (f - f.mean()) / f.std() * SIZE[kind]
        C = 1 / (1 + np.exp(-(th[None] - (Z @ b)[:, None] - f[:, None]))); y = 1 + (rng.random(n)[:, None] > C).sum(1)
        if len(np.unique(y)) < K:
            continue
        g = fit(Z, y, K, (th, b))
        if g is not None:
            break
    be = g[1] / s; t = np.full(JMAX, np.inf); t[:J] = g[0] + m @ be; ds = 10 ** 9 + 10 ** 7 * (list(SIZE).index(kind) * 10 + K) + 1000 * n + r
    return dict(file=f"{ds}", n=n, K=K, p=p, B=199, X=X, y=y[None].astype(np.int8), th=t[None], be=be[None], binf=binary_flags(X), dseed=ds)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--sets", type=int, default=400); ap.add_argument("--ns", default="100,200,400,800,1600,3200"); ap.add_argument("--rows", type=int, default=20000); ap.add_argument("--budget", type=float, default=1.5e7); ap.add_argument("--tex", default=""); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); ns = [int(v) for v in a.ns.split(",")]
    if a.tex:
        from tables_main import f3, table
        D = pd.concat([pd.read_csv(f"{a.out}/{k}_{K}_{n}.csv").assign(kind=k, K=K, n=n) for k in SIZE for K in (2, 4) for n in ns if os.path.exists(f"{a.out}/{k}_{K}_{n}.csv")]); r = D.groupby(["kind", "K", "n"])[["p_F", "p_N"]].agg(lambda v: (v <= .05).mean()); have = sorted(D.n.unique()); rows = []
        for k, t in (("wave", "Fast wave"), ("product", "Product of four")):
            for K in (2, 4):
                rows.append([f"{t}, $K = {K}$"] + [f3(r.p_F[(k, K, n)]) for n in have] + [f3(r.p_N[(k, K, n)]) for n in have])
        c = len(have); num = lambda v: f"{v:,}".replace(",", "{,}")
        table(a.tex + "/tables/bf_consistency.tex", ["Misfit"] + [num(n) for n in have] * 2, rows, "l" + "c" * c + "@{\\hspace{8pt}}" + "c" * c, f"& \\multicolumn{{{c}}}{{c}}{{Test, $n$}} & \\multicolumn{{{c}}}{{c}}{{Networks alone, $n$}} \\\\ \\cmidrule(lr){{2-{c + 1}}} \\cmidrule(lr){{{c + 2}-{2 * c + 1}}}")
        m = int(D.groupby(["kind", "K", "n"]).size().min()); top = r.xs(have[-1], level="n"); M = dict(ConsSets=num(m), ConsSE=f3(.5 / np.sqrt(m)), ConsTestMin=f3(top.p_F.min()), ConsAloneMin=f3(top.p_N.min()), ConsAloneMax=f3(top.p_N.max()), ConsNMax=num(have[-1]), ConsWaveSmall=f3(r.p_F[("wave", 2, 200)]), ConsWaveMid=f3(r.p_F[("wave", 2, 800)]), ConsWaveLarge=f3(r.p_F[("wave", 2, 1600)]), ConsWaveAlone=f3(r.p_N[("wave", 2, 1600)]))
        open(a.tex + "/tables/numbers_bf_consistency.tex", "w", encoding="utf-8", newline="\n").write("% written by code/consistency.py -- do not edit by hand\n" + "".join(f"\\newcommand{{\\bf{k}}}{{{v}}}\n" for k, v in M.items())); print(r.round(3).unstack("n").to_string(), M); return
    import torch, fixed_places as F
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.cuda.set_per_process_memory_fraction(.5) if dev.type == "cuda" else None; nets = [F.load_m(F.MODELS + f"s{k}", dev) for k in range(1, 6)]
    for n in ns:
        for kind in SIZE:
            for K in (2, 4):
                f = f"{a.out}/{kind}_{K}_{n}.csv"
                if os.path.exists(f):
                    continue
                t0 = time.time(); S = [one(kind, K, n, r) for r in range(a.sets)]; t1 = time.time(); res = F.run(S, nets, None, dev, a.rows, a.budget)[0]; d = F.rows_of([dict(file=s["file"], n=n, K=K, p=s["p"], label=1, type=0, sub=0, s=0.0) for s in S], res); pd.DataFrame(d).to_csv(f, index=False)
                D = pd.read_csv(f); print(kind, K, n, "test", (D.p_F <= .05).mean(), "networks", (D.p_N <= .05).mean(), "fixed", (D.p_G <= .05).mean(), f"made {t1 - t0:.0f} s, scored {time.time() - t1:.0f} s", flush=True)


if __name__ == "__main__":
    main()
