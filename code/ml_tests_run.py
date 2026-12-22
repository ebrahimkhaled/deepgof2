"""ml_tests_run.py -- the baseline statistics and their rank p-values on a pool of data sets with refits.

Usage: python ml_tests_run.py --data <folder of .bin files> --out <folder> --stats mmd,skce|c2st --workers W
       [--list <file with one file name per line>] [--max-sets N] [--order-seed 1]

One row per data set goes to <out>/rows.csv as soon as the set is done (append, flush): file, dseed, n, K, p, B and,
per statistic, T, B_ok, the p-value, the seconds and the statistic of every replicate (observed first, then refits
1..B, ';'-separated, empty for a missing refit). A set that fails gets a row with its error. A rerun skips every set
that has a row (a partial last line is cut first). <out>/LOCK holds the PID of the running owner; a second run on
the same folder stops at once. <out>/STATUS.txt is rewritten every minute. Without --list, every set of the folder
with a good fit and refits is done. The sets are done in an order shuffled with --order-seed, so partial results are a
random part of the pool.
"""
import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"

import argparse
import csv
import functools
import io
import multiprocessing as mp
import time

import numpy as np
import psutil

import ml_tests as S
from data_files import list_pool, read_header, read_set, set_low_priority

BASE = ["file", "dseed", "n", "K", "p", "B", "status", "error", "pid", "finished"]


def expand(stats):
    out = []
    for s in stats:
        out += ["c2st", "c2stl"] if s == "c2st" else [s]
    return out


def columns(stats):
    cols = list(BASE)
    for s in expand(stats):
        cols += [f"{s}_T", f"{s}_Bok", f"{s}_p", f"{s}_sec", f"{s}_reps"]
    return cols


def fmt(x):
    return repr(float(x)) if np.isfinite(x) else ""


def work(path, stats):
    row = dict(file=os.path.basename(path))
    try:
        d = read_set(path)
        row.update(dseed=int(d["meta"]["dseed"]), n=d["n"], K=d["K"], p=d["p"], B=d["B"])
        if d["status"] != 0 or d["B"] == 0:
            row.update(status="no_refits")
        else:
            vals, secs = S.set_stats(d, stats)
            for s, v in vals.items():
                T, B_ok, p = S.rank_p(v)
                row.update({f"{s}_T": fmt(T), f"{s}_Bok": B_ok, f"{s}_p": fmt(p),
                            f"{s}_sec": round(secs["c2st" if s == "c2stl" else s], 4),
                            f"{s}_reps": ";".join(fmt(x) for x in v)})
            row.update(status="ok")
    except Exception as e:
        row.update(status="error", error=f"{type(e).__name__}: {e}"[:300].replace("\n", " "))
    row.update(pid=os.getpid(), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    return row


def init_worker():
    set_low_priority(1)


def owner_alive(lock):
    try:
        pid = int(open(lock).read().split()[0])
        return psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower(), pid
    except (OSError, ValueError, IndexError, psutil.Error):
        return False, None


def finished_rows(path):
    """Files that already have a row; a partial last line (a run stopped while writing) is cut off first."""
    if not os.path.exists(path):
        return {}
    with open(path, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            cut = data.rfind(b"\n") + 1
            f.truncate(cut)
            data = data[:cut]
            print(f"cut a partial last line of {path}", flush=True)
    csv.field_size_limit(2 ** 30)
    return {r["file"]: r["status"] for r in csv.DictReader(io.StringIO(data.decode("utf-8")))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", required=True, help="mmd,skce or c2st")
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--list")
    ap.add_argument("--max-sets", type=int, default=0)
    ap.add_argument("--order-seed", type=int, default=1)
    a = ap.parse_args()
    stats = a.stats.split(",")
    if not set(stats) <= {"mmd", "skce", "c2st"}:
        raise SystemExit("unknown statistic")
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    os.makedirs(a.out, exist_ok=True)
    lock = os.path.join(a.out, "LOCK")
    alive, pid = owner_alive(lock)
    if alive:
        raise SystemExit(f"{a.out} is owned by the running process {pid}")
    with open(lock, "w") as f:
        f.write(f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')} workers {a.workers}\n")
    try:
        run(a, stats)
    finally:
        os.remove(lock)


def good_sets(folder):
    out = []
    for f in list_pool(folder):
        h = read_header(f)
        if h["status"] == 0 and h["B"] > 0:
            out.append(f)
    return out


def run(a, stats):
    t_start = time.time()
    if a.list:
        paths = [os.path.join(a.data, x.strip()) for x in open(a.list) if x.strip()]
    else:
        paths = good_sets(a.data)
    rows_path = os.path.join(a.out, "rows.csv")
    done = finished_rows(rows_path)
    todo = [f for f in paths if os.path.basename(f) not in done]
    todo = [todo[i] for i in np.random.default_rng(a.order_seed).permutation(len(todo))]
    if a.max_sets:
        todo = todo[:a.max_sets]
    total = len(paths)
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {a.data} -> {rows_path}: stats {stats}, {total} sets, "
          f"{len(done)} done before, {len(todo)} to do, {a.workers} workers", flush=True)
    if not todo:
        return
    cols = columns(stats)
    new_file = not os.path.exists(rows_path) or os.path.getsize(rows_path) == 0
    n_done = n_err = 0
    last = 0.0
    with open(rows_path, "a", newline="", encoding="utf-8") as h, \
            mp.get_context("spawn").Pool(a.workers, initializer=init_worker) as pool:
        w = csv.DictWriter(h, fieldnames=cols, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for row in pool.imap_unordered(functools.partial(work, stats=stats), todo, chunksize=1):
            w.writerow(row)
            h.flush()
            n_done += 1
            n_err += row["status"] == "error"
            if row["status"] == "error":
                print(f"error in {row['file']}: {row['error']}", flush=True)
            now = time.time()
            if now - last > 60 or n_done == len(todo):
                last = now
                rate = n_done / (now - t_start)
                msg = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} {len(done) + n_done}/{total} sets, {n_err} errors this run, "
                       f"{rate * 60:.1f} sets/min, about {(len(todo) - n_done) / max(rate, 1e-9) / 3600:.2f} h left")
                print(msg, flush=True)
                with open(os.path.join(a.out, "STATUS.txt"), "w") as f:
                    f.write(msg + f"\npid {os.getpid()} workers {a.workers} stats {','.join(stats)}\n")
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} finished {n_done} sets in {(time.time() - t_start) / 60:.1f} min",
          flush=True)


if __name__ == "__main__":
    main()
