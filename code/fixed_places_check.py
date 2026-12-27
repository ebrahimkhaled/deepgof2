"""fixed_places_check.py -- loss on the trained kinds, gain on the new kinds and type I error rate from the files of fixed_places.py.

Usage: python fixed_places_check.py --dir FOLDER [--trained PL,W2,W3] [--new new1] [--nulls null2] [--boot 200] [--csv FILE]
Size-adjusted power at 5%, critical values from the sets without misfit of the same pool, family and n; bootstrap standard errors as in fixed_places_table.py."""
import argparse, os
import numpy as np, pandas as pd
from simulate_new_kinds import KINDS
from fixed_places_table import Cells, new, trained

NAMES = {"p_F": "with fixed places", "p_N": "networks alone", "p_G": "fixed places alone", "p_HF": "nothing learned + fixed", "p_H": "nothing learned"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--trained", default="PL,W2,W3"); ap.add_argument("--new", default="new1"); ap.add_argument("--nulls", default=""); ap.add_argument("--boot", type=int, default=200); ap.add_argument("--csv", default=""); a = ap.parse_args()
    names = [p for p in dict.fromkeys(",".join((a.trained, a.new, a.nulls)).split(",")) if p and os.path.exists(f"{a.dir}/{p}.csv")]; M = pd.concat([pd.read_csv(f"{a.dir}/{p}.csv") for p in names], ignore_index=True); M["file"] = M.file.astype(str); M = M.drop_duplicates(["pool", "file"]).copy(); M["fam"] = np.where(M.K == 2, "bin", "ord")
    print({p: int((M.pool == p).sum()) for p in names}); rng = np.random.default_rng(12); out = []
    if a.trained and any(p in names for p in a.trained.split(",")):
        t = [c for c in NAMES if c in M and M[M.pool.isin(a.trained.split(","))][c].notna().mean() > .9 or c in ("p_F", "p_N")]; C = Cells(M.assign(**{c: M[c].fillna(1.0) for c in t}), t, a.trained.split(",")); T = trained(C.hits()); cells = sorted(T); X = np.array([T[c] for c in cells]); B = np.array([[v[c] for c in cells] for v in (trained(C.hits(rng)) for _ in range(a.boot))]); i = t.index("p_N")
        print("trained kinds, size-adjusted power:", {f"{c[0]} {c[1]}": {n[2:]: round(float(X[j, k]), 3) for k, n in enumerate(t)} for j, c in enumerate(cells)})
        for k, n in enumerate(t):
            d, b = X[:, k] - X[:, i], B[:, :, k] - B[:, :, i]; print(f"  {NAMES[n]:26s} {X[:, k].mean():.3f}   change {d.mean():+.4f} (SE {b.mean(1).std(ddof=1):.4f}), worst cell {d.min():+.3f}"); out.append(dict(what="trained", test=n, value=X[:, k].mean(), change=d.mean(), se=b.mean(1).std(ddof=1), worst=d.min()))
    if a.new and a.new in names:
        t = [c for c in NAMES if c in M and M[M.pool == a.new][c].notna().mean() > .9]; C = Cells(M.assign(**{c: M[c].fillna(1.0) for c in t}), t, [a.new]); h = C.hits(); H = [C.hits(rng) for _ in range(a.boot)]; i = t.index("p_N")
        for lab, lo, hi in (("all new kinds", 0, 1e9), ("usual strength", 0, 25), ("strong", 25, 1e9)):
            v, by = new(h, lo, hi); b = np.array([new(x, lo, hi)[0] for x in H]); print(f"{lab}: " + "; ".join(f"{NAMES[n]} {v[k]:.3f} (gain {v[k] - v[i]:+.3f}, SE {(b[:, k] - b[:, i]).std(ddof=1):.3f})" for k, n in enumerate(t))); out += [dict(what=lab, test=n, value=v[k], change=v[k] - v[i], se=(b[:, k] - b[:, i]).std(ddof=1)) for k, n in enumerate(t)]
        by = new(h)[1]; print(pd.DataFrame({KINDS[k]: v for k, v in by.items()}, index=[NAMES[n] for n in t]).round(2).to_string())
    N = M[M.label == 0]; g = N.groupby(["fam", "n"]); q = pd.DataFrame({n[2:]: g[n].apply(lambda v: (v <= .05).mean()) for n in ("p_F", "p_N", "p_G")}); q["sets"] = g.size(); q["SE"] = np.sqrt(.05 * .95 / q.sets); print("type I error rate at 5%, all pools together"); print(q.round(4).T.to_string()); print("all:", {n: round(float((N[n] <= .05).mean()), 4) for n in ("p_F", "p_N", "p_G")}, "at 1%:", round(float((N.p_F <= .01).mean()), 4), "at 10%:", round(float((N.p_F <= .10).mean()), 4), len(N), "sets")
    if a.csv:
        pd.DataFrame(out).round(5).to_csv(a.csv, index=False); q.round(5).to_csv(a.csv.replace(".csv", "_level.csv"))


if __name__ == "__main__":
    main()
