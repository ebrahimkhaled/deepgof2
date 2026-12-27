"""fixed_places_products.py -- places for products of three and of four columns, added to the files of fixed_places_kernels.py.

Usage: python fixed_places_products.py --pool FOLDER --out DIR --name NAME [--from 1 --to N --every k] [--block 400]      (same selection as fixed_places_kernels.py)
Writes <out>/<name>_<block>.prod.npz with G3, G4 (sets, sizes, 200): log of the mean Bayes factor over all subsets of three / four columns.
"""
import argparse, glob, math, os, pickle, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, HERE)
from network import common_parts, feats_m
from score import read_one
from fixed_places_kernels import SIZES


def products(X, x, p, order, chunk=300):
    B, n, P = X.shape; dev = X.device; R = x["rs"].shape[-1]
    if P < order:
        return torch.full((B, len(SIZES), R), float("nan"), device=dev)
    Xt = X.transpose(1, 2).contiguous(); S = torch.sort(Xt, -1).values; q = (((torch.searchsorted(S, Xt) + torch.searchsorted(S, Xt, right=True)).double() / n - 1.0)).transpose(1, 2)
    sd = q.std(1, keepdim=True); q = (q / torch.where(sd > 1e-9, sd, torch.ones_like(sd))).float(); cm = x["cmask"] > 0; idx = torch.combinations(torch.arange(P, device=dev), order); tot = None; cnt = torch.zeros(B, device=dev)
    for a in range(0, len(idx), chunk):
        c = idx[a:a + chunk]; f = q[:, :, c[:, 0]]; ok = cm[:, c[:, 0]]
        for k in range(1, order):
            f = f * q[:, :, c[:, k]]; ok = ok & cm[:, c[:, k]]
        r, U, E = common_parts(f, x); w = x["w"][..., None]; v = (r.square() * w).sum(1) - E.square().sum(1); raw = (f.square() * w).sum(1); ok = ok & (v > 1e-3 * raw) & (v > 1e-6)
        z = U.square() / v.clamp(min=1e-6)[..., None]; l = torch.stack([0.5 * S / (1 + S) * z - 0.5 * math.log1p(S) for S in SIZES], 2).masked_fill(~ok[..., None, None], -1e4); l = torch.logsumexp(l, 1)
        tot = l if tot is None else torch.logaddexp(tot, l); cnt += ok.sum(1)
    return torch.where((cnt > 0)[:, None, None], tot - torch.log(cnt.clamp(min=1))[:, None, None], torch.full_like(tot, float("nan")))


@torch.no_grad()
def run(sets, dev, rows):
    res = [None] * len(sets)
    for n in sorted({s["n"] for s in sets}):
        grp = sorted([i for i, s in enumerate(sets) if s["n"] == n], key=lambda i: (sets[i]["p"], sets[i]["K"])); k0 = 0
        while k0 < len(grp):
            p0 = sets[grp[min(k0 + 7, len(grp) - 1)]]["p"]; bs = max(1, int(rows / n / (1 + p0 / 5))); part = [sets[i] for i in grp[k0:k0 + bs]]; P = max(s["p"] for s in part)
            f = lambda a: torch.from_numpy(np.ascontiguousarray(np.stack(a))).to(dev)
            pad = lambda a: np.concatenate([a, np.zeros(a.shape[:-1] + (P - a.shape[-1],), a.dtype)], -1) if a.shape[-1] < P else a
            K = torch.tensor([s["K"] for s in part], device=dev); p = torch.tensor([s["p"] for s in part], device=dev); X = f([pad(s["X"]) for s in part])
            x = feats_m(X=X, y=f([s["y"][0] for s in part]).long(), theta=f([s["th"][0] for s in part]), beta=f([pad(s["be"][0]) for s in part]), K=K, p=p,
                        binf=f([pad(s["binf"]) for s in part]), draws=f([s["ud"] for s in part]))
            a, b = products(X, x, p, 3).cpu().numpy(), products(X, x, p, 4).cpu().numpy()
            for j, i in enumerate(grp[k0:k0 + bs]):
                res[i] = (a[j], b[j])
            k0 += bs
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pool", required=True); ap.add_argument("--out", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--from", dest="lo", type=int, default=1); ap.add_argument("--to", dest="hi", type=int, default=10 ** 9); ap.add_argument("--every", type=int, default=1); ap.add_argument("--block", type=int, default=400); ap.add_argument("--rows", type=int, default=24000); a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(2); files = sorted(glob.glob(a.pool + "/*.bin")); made = sorted(glob.glob(a.pool + "/sets_*.pkl"))
    if files:
        num = lambda f: int(os.path.basename(f)[1:9]); files = [f for f in files if a.lo <= num(f) <= a.hi and (num(f) - a.lo) % a.every == 0]; blocks = [files[k:k + a.block] for k in range(0, len(files), a.block)]
    else:
        blocks = [[f] for f in made]
    t0 = time.time(); done = 0
    for b, fs in enumerate(blocks):
        o = f"{a.out}/{a.name}_{b:03d}.prod.npz"
        if os.path.exists(o):
            continue
        if files:
            sets = [s for _, s in (read_one((f, False, 199, "no")) for f in fs) if s is not None]
        else:
            _, sets = pickle.load(open(fs[0], "rb"))
            for s in sets:
                s["ud"] = np.random.default_rng([int(s["dseed"]), 1000003]).random((s["n"], 199))
        res = run(sets, dev, a.rows)
        with open(o + ".part", "wb") as h:
            np.savez(h, files=np.array([s["file"] for s in sets]), G3=np.stack([r[0] for r in res]).astype(np.float32), G4=np.stack([r[1] for r in res]).astype(np.float32))
        os.replace(o + ".part", o); done += len(sets)
    print(f"{a.name}: done, {done} sets, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
