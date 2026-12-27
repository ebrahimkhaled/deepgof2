"""compact_files.py -- stored data sets (.bin with refits) as compact files without refits, in the form of compact_files.R.

Usage: python compact_files.py FROM TO [first every]"""
import glob, os, struct, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, HERE)
from data_files import HDR

src, dst = sys.argv[1:3]; lo, ev = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1, 1); os.makedirs(dst, exist_ok=True)
num = lambda f: int(os.path.basename(f)[1:9]); fs = [f for f in sorted(glob.glob(src + "/*.bin")) if num(f) >= lo and (num(f) - lo) % ev == 0]
for b in range(0, len(fs), 400):
    o = f"{dst}/b{b // 400:05d}.pack"
    if os.path.exists(o):
        continue
    with open(o + ".part", "wb") as w:
        for f in fs[b:b + 400]:
            with open(f, "rb") as g:
                h = np.frombuffer(g.read(4 * HDR), "<i4").copy(); n, K, p, q, _, status, nm, _ = (int(v) for v in h[2:10]); body = g.read(8 * nm + (8 * n * p + n + 8 * q if status == 0 else 0)); h[6] = 0
            w.write(struct.pack("<i", num(f))); w.write(h.astype("<i4").tobytes()); w.write(body)
    os.replace(o + ".part", o)
print(src, len(fs), "sets")
