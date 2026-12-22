"""make_cache.py -- pack a pool of .bin files into memory-mapped arrays, one group per n, so every training run maps the
same files (the page cache is shared between processes) instead of holding its own copy of the pool.

Usage: python make_cache.py --data <GOF_DATA> --part 1 --pool T [--pmax 6] [--u0] [--limit N] [--workers W]
       [--from I --to J --name NAME [--delete-src]]
Output: <data>/cache/p<part>/<pool>/n<n>/<array>.npy and <pool>/index.json, built in <pool>.part and renamed when
complete (a rerun skips a finished cache). Only status-0 sets are kept, in file order.
--from/--to keep only the files with index I..J (dNNNNNNNN.bin) and --name gives the cache its own folder name; used
for the chunks of the fresh pool F. --delete-src removes those .bin files once the cache is complete.
Arrays per n (N sets): X (N, n, PMAX) float32 zero-padded, y (N, n) int8, theta (N, 4) float64 (+inf beyond K - 1),
beta (N, PMAX) float64, K, p, label, type, sub int8 , dseed int64, fileno int32, slots (N, PMAX) int8 (slot of each column
for the slots layout, -1 when absent or when PMAX > 6), binf (N, PMAX) uint8 (binary-column flag);
with --u0 also u0 (N, n) float64, the fixed uniforms (dseed, 0) for the checkpoint-selection loss;
for a pool with training copies also yc (N, M, n) int8, thetac (N, M, 4), betac (N, M, PMAX) float64, okc (N, M) uint8.
"""
import argparse, json, os, shutil, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from data_files import JMAX, NSLOT, binary_flags, list_pool, padded, read_header, read_set, slot_map, uniforms


def arrays_for(n, N, pmax, M, u0):
    a = dict(X=((N, n, pmax), np.float32), y=((N, n), np.int8), theta=((N, JMAX), np.float64), beta=((N, pmax), np.float64),
             K=((N,), np.int8), p=((N,), np.int8), label=((N,), np.int8), type=((N,), np.int8), sub=((N,), np.int8),
             dseed=((N,), np.int64), fileno=((N,), np.int32), slots=((N, pmax), np.int8), binf=((N, pmax), np.uint8))
    if u0:
        a["u0"] = ((N, n), np.float64)
    if M:
        a.update(yc=((N, M, n), np.int8), thetac=((N, M, JMAX), np.float64), betac=((N, M, pmax), np.float64),
                 okc=((N, M), np.uint8))
    return a


def fill(job):
    """Worker: read the files of one job and write their rows into the open arrays."""
    folder, n, pmax, M, u0, items = job
    A = {k: np.load(os.path.join(folder, f"n{n}", k + ".npy"), mmap_mode="r+") for k in
         arrays_for(n, 1, pmax, M, u0)}
    for path, r in items:
        d = read_set(path, boot=M > 0); m = d["meta"]; K, p = d["K"], d["p"]
        Xp, th, be = padded(d["X"], d["psi"], K, pmax)
        A["X"][r] = Xp; A["y"][r] = d["y"]; A["theta"][r] = th; A["beta"][r] = be
        A["K"][r] = K; A["p"][r] = p; A["label"][r] = int(m["label"]); A["type"][r] = int(m["type"])
        A["sub"][r] = int(m["sub"])
        A["dseed"][r] = int(m["dseed"]); A["fileno"][r] = int(os.path.basename(path)[1:9])
        sl = np.full(pmax, -1, np.int8)
        if pmax <= NSLOT:
            sl[:p] = slot_map(m["dseed"], p)
        A["slots"][r] = sl
        bf = np.zeros(pmax, np.uint8); bf[:p] = binary_flags(d["X"]); A["binf"][r] = bf
        if u0:
            A["u0"][r] = uniforms(m["dseed"], 0, d["n"])
        if M:
            for c in range(min(M, d["B"])):
                ok = bool(d["boot_ok"][c])
                A["okc"][r, c] = ok
                if ok:
                    _, th_c, be_c = padded(d["X"], d["boot_psi"][c], K, pmax)
                    A["yc"][r, c] = d["boot_y"][c]; A["thetac"][r, c] = th_c; A["betac"][r, c] = be_c
    for a in A.values():
        a.flush()
    return len(items)


def file_index(path):
    return int(os.path.basename(path)[1:9])


def build(data, part, pool, pmax, u0=False, limit=None, workers=1, lo=None, hi=None, name=None, delete_src=False):
    src = os.path.join(data, f"p{part}", pool)
    out = os.path.join(data, "cache", f"p{part}", name or pool)
    if os.path.exists(os.path.join(out, "index.json")):
        print("exists", out, flush=True); return out
    t0 = time.time()
    files = list_pool(src)
    if lo is not None or hi is not None:
        files = [f for f in files if (lo is None or file_index(f) >= lo) and (hi is None or file_index(f) <= hi)]
    files = files[:limit]
    if not files:
        raise SystemExit(f"no files to cache in {src} (range {lo}..{hi})")
    heads = [read_header(f) for f in files]
    keep = [h for h in heads if h["status"] == 0]
    if any(h["p"] > pmax for h in keep):
        raise ValueError(f"a data set has p > pmax = {pmax}")
    M = max([h["B"] for h in keep if h["kind"] == 2], default=0)
    tmp = out + ".part"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    groups = {}
    for h in keep:
        groups.setdefault(h["n"], []).append(h["path"])
    for n, g in groups.items():
        os.makedirs(os.path.join(tmp, f"n{n}"))
        for k, (shape, dt) in arrays_for(n, len(g), pmax, M, u0).items():
            a = np.lib.format.open_memmap(os.path.join(tmp, f"n{n}", k + ".npy"), mode="w+", dtype=dt, shape=shape)
            if k in ("theta", "thetac"):
                a[:] = np.inf
            del a
    print(f"{pool}: {len(keep)} of {len(files)} files kept, groups {dict((n, len(g)) for n, g in groups.items())}, "
          f"copies {M}; headers {time.time() - t0:.0f} s", flush=True)
    jobs = []
    for n, g in groups.items():
        items = list(zip(g, range(len(g))))
        for k in range(0, len(items), 2000):
            jobs.append((tmp, n, pmax, M, u0, items[k:k + 2000]))
    done = 0
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            for c in ex.map(fill, jobs):
                done += c
    else:
        for j in jobs:
            done += fill(j)
    idx = dict(part=part, pool=pool, pmax=pmax, copies=M, u0=u0, files=len(files), kept=len(keep),
               groups={str(n): len(g) for n, g in groups.items()}, seconds=round(time.time() - t0, 1),
               first=file_index(files[0]), last=file_index(files[-1]))
    with open(os.path.join(tmp, "index.json"), "w") as f:
        json.dump(idx, f, indent=1)
    os.replace(tmp, out)
    print(f"done {out}: {done} sets, {time.time() - t0:.0f} s", flush=True)
    if delete_src:                       # the cache is complete; the files can be made again from their seeds
        for f in files:
            os.remove(f)
        print(f"removed {len(files)} source files", flush=True)
    return out


class Cache:
    """A cached pool: per n, a dict of memory-mapped arrays (copy-on-write, so torch can wrap them without a copy),
    or arrays read into RAM with in_ram=True."""

    def __init__(self, folder, in_ram=False):
        with open(os.path.join(folder, "index.json")) as f:
            self.index = json.load(f)
        self.pmax, self.M = self.index["pmax"], self.index["copies"]
        self.groups = {}
        for n in sorted(int(k) for k in self.index["groups"]):
            g = {}
            for fn in os.listdir(os.path.join(folder, f"n{n}")):
                a = np.load(os.path.join(folder, f"n{n}", fn), mmap_mode=None if in_ram else "c")
                g[fn[:-4]] = a
            self.groups[n] = g

    def __len__(self):
        return sum(len(g["K"]) for g in self.groups.values())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("GOF_DATA")); ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--pool", required=True); ap.add_argument("--pmax", type=int, default=None)
    ap.add_argument("--u0", action="store_true"); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--low", action="store_true")
    ap.add_argument("--from", dest="lo", type=int, default=None); ap.add_argument("--to", dest="hi", type=int, default=None)
    ap.add_argument("--name", default=None); ap.add_argument("--delete-src", action="store_true")
    a = ap.parse_args()
    if a.low:
        from data_files import set_low_priority
        set_low_priority(1)
    build(a.data, a.part, a.pool, a.pmax or (6 if a.part == 1 else 15), a.u0, a.limit, a.workers, a.lo, a.hi, a.name,
          a.delete_src)
