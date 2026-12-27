"""new_kinds_for_r.py -- the data sets of simulate_new_kinds.py as compact files for R.   Usage: python new_kinds_for_r.py FROM TO      (TO/index.csv: number i, file, and the kind of the set)"""
import glob, os, pickle, struct, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, HERE)
from data_files import META
src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True); seen, rows, i = set(), [], 0
for b, f in enumerate(sorted(glob.glob(src + "/sets_*.pkl"))):
    meta, sets = pickle.load(open(f, "rb"))
    with open(f"{dst}/b{b:05d}.pack", "wb") as w:
        for m, s in zip(meta, sets):
            if s["file"] in seen:
                continue
            seen.add(s["file"]); i += 1; n, K, p = s["n"], s["K"], s["p"]; q = K - 1 + p; v = np.zeros(len(META)); v[META.index("dseed")] = s["dseed"] % 10 ** 12; v[META.index("n")], v[META.index("K")], v[META.index("p")] = n, K, p
            w.write(struct.pack("<11i", i, 20261211, 2, n, K, p, q, 0, 0, len(META), 0)); w.write(v.astype("<f8").tobytes()); w.write(np.asfortranarray(s["X"]).astype("<f8").tobytes("F")); w.write(np.asarray(s["y"][0], "i1").tobytes()); w.write(np.r_[s["th"][0][:K - 1], s["be"][0]].astype("<f8").tobytes())
            rows.append(dict(i=i, file=s["file"], n=n, K=K, p=p, label=m["label"], type=m["type"], s=m["s"]))
pd.DataFrame(rows).to_csv(dst + "/index.csv", index=False); print(src, i, "sets")
