"""data_files.py -- read the files written by simulate_basic.R and build the network inputs.

Binary layout v2 (little-endian), one file per data set:
    int32[10]      magic 20261211, version 2, n, K, p, q, Bwritten, status (0 ok, 1 fit_fail, 2 error), nmeta, kind
                   (kind: 0 none, 1 evaluation refits, 2 training copies)
    float64[nmeta] meta, names META below
    if ok:         float64 X[n*p] (column-major, columns already permuted), int8 y[n], float64 psi[q]
    Bwritten x     int8 ok, int8 ys[n], float64 psi_b[q]
Fitted model (engine convention): P(Y <= j | x) = logistic(theta_j - x'b), psi = (theta_1..theta_J, b_1..b_p).
K = 2 is binary logistic regression.

Two input layouts.
  slots (DeepSets, ISAB; not used in the paper): 34 row columns with 6 covariate slots. The p covariates go to p of the 6 slots in an
    order fixed per data set (slot_map, seeded from dseed), so no slot is tied to a family or to a misfit.
      0-5 covariates standardised in the data set, 6-11 slot mask, 12 fitted x'b standardised, 13-17 fitted category
      probabilities, 18-22 observed category one-hot, 23-27 Pearson residuals, 28 randomised quantile residual,
      29-33 category mask
  tokens (EqNet): per (row, covariate) the standardised x_ij and a binary-column flag; per row the 22 non-covariate
    columns (12-33 above); a column mask when p < PMAX.
Set features: log(n) / log(800), one-hot K over kset, and p / 15 for EqNet.
Randomised quantile residual: u ~ U(F(y - 1), F(y)) with F the fitted cumulative probabilities. The uniforms come from
numpy's generator seeded with (dseed, b): b = 0 for the observed data set, b = 1..B for the evaluation refits. In
training they are fresh every epoch.

The torch builder (feats) is the one used for training and scoring, on any device; it works in float64 and returns
float32. row_features_np is the numpy reference used by the tests.
"""
import os
import numpy as np
from scipy.special import ndtri

MAGIC, VERSION, HDR = 20261211, 2, 10
RIV = ["po", "brant", "brant_gofcat", "lipsitz", "hlord", "hl", "lecessie"]
PMAX_META = 15
META = (["dseed", "part", "pool", "label", "type", "sub", "s", "n", "K", "p", "fp_y", "fp_x", "fp_rng",
         "car1", "car2", "forced", "nbin", "boot_kind", "boot_missing", "boot_redraws", "nclamp",
         "t_data_fit", "t_boot", "t_rivals", "fit_ok"] + [f"p_{r}" for r in RIV] + [f"t_{r}" for r in RIV]
        + [f"fam_{j}" for j in range(1, PMAX_META + 1)] + [f"perm_{j}" for j in range(1, PMAX_META + 1)])
TYPES = ["null", "smooth", "interaction", "link", "npo", "scale", "mixture"]
FAMS = ["", "gamma", "lognormal", "beta", "mixnorm", "bernoulli", "count", "factor"]   # count and factor in the broad family only
KMAX, JMAX, NSLOT = 5, 4, 6
D_ROW, D_RTOK, D_TOK = 34, 22, 2


def read_header(path):
    with open(path, "rb") as f:
        h = np.frombuffer(f.read(4 * HDR), "<i4")
        if h[0] != MAGIC or h[1] != VERSION:
            raise ValueError(f"bad magic or version in {path}")
        nm = int(h[8])
        if nm != len(META):
            raise ValueError(f"{path}: {nm} meta fields, expected {len(META)}")
        meta = dict(zip(META, np.frombuffer(f.read(8 * nm), "<f8").tolist()))
    meta.update(q=int(h[5]), B=int(h[6]), status=int(h[7]), kind=int(h[9]), path=path)
    if h[7] == 0:                                   # a failed set keeps n, K and p of its spec (the header has zeros)
        meta.update(n=int(h[2]), K=int(h[3]), p=int(h[4]))
    return meta


def read_set(path, boot=True):
    with open(path, "rb") as f:
        buf = f.read()
    h = np.frombuffer(buf, "<i4", HDR, 0)
    if h[0] != MAGIC or h[1] != VERSION or int(h[8]) != len(META):
        raise ValueError(f"bad header in {path}")
    n, K, p, q, Bw, status, nm, kind = (int(v) for v in h[2:10])
    off = 4 * HDR
    meta = dict(zip(META, np.frombuffer(buf, "<f8", nm, off).tolist()))
    off += 8 * nm
    d = dict(meta=meta, n=n, K=K, p=p, q=q, B=Bw, status=status, kind=kind, file=os.path.basename(path))
    if status != 0:
        return d
    d["X"] = np.frombuffer(buf, "<f8", n * p, off).reshape(p, n).T.copy(); off += 8 * n * p
    d["y"] = np.frombuffer(buf, "i1", n, off).astype(np.int64); off += n
    d["psi"] = np.frombuffer(buf, "<f8", q, off).copy(); off += 8 * q
    if boot and Bw > 0:
        dt = np.dtype([("ok", "i1"), ("ys", "i1", (n,)), ("psi", "<f8", (q,))])
        blk = np.frombuffer(buf, dt, Bw, off)
        d["boot_ok"] = blk["ok"].astype(bool)
        d["boot_y"] = blk["ys"].astype(np.int64)
        d["boot_psi"] = blk["psi"].copy()
    return d


def list_pool(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".bin"))


def slot_map(dseed, p, nslot=NSLOT):
    """Slot of each covariate column for the slot layout, fixed per data set."""
    return np.random.default_rng([int(dseed), 7]).permutation(nslot)[:p]


def uniforms(dseed, b, n):
    return np.random.default_rng([int(dseed), int(b)]).random(n)


def binary_flags(X):
    return np.array([len(np.unique(X[:, j])) <= 2 for j in range(X.shape[1])], dtype=bool)


def fitted(psi, X, K):
    """Category probabilities and linear predictor of the fitted cumulative logit model."""
    J = K - 1
    eta = X @ psi[J:]
    G = 1.0 / (1.0 + np.exp(-(psi[None, :J] - eta[:, None])))
    n = X.shape[0]
    P = np.diff(np.concatenate([np.zeros((n, 1)), G, np.ones((n, 1))], axis=1), axis=1)
    return np.clip(P, 1e-12, 1.0), eta


def standardise(X):
    sd = X.std(axis=0, ddof=1); sd[sd == 0] = 1.0
    return (X - X.mean(axis=0)) / sd


def row_features_np(X, y, psi, K, u, slots=None):
    """The row features with the covariates in the given slots (none with slots=None); u = the uniforms of the
    quantile residual."""
    n, p = X.shape
    P, eta = fitted(psi, X, K)
    F = np.zeros((n, D_ROW), dtype=np.float32)
    if slots is not None:
        F[:, slots] = standardise(X)
        F[:, 6 + slots] = 1.0
    se = eta.std(ddof=1)
    F[:, 12] = (eta - eta.mean()) / (se if se > 0 else 1.0)
    F[:, 13:13 + K] = P
    Yh = np.zeros((n, K)); Yh[np.arange(n), y - 1] = 1.0
    F[:, 18:18 + K] = Yh
    F[:, 23:23 + K] = (Yh - P) / np.sqrt(P)
    C = np.concatenate([np.zeros((n, 1)), np.cumsum(P, axis=1)], axis=1)
    lo, hi = C[np.arange(n), y - 1], C[np.arange(n), y]
    F[:, 28] = ndtri(np.clip(lo + u * (hi - lo), 1e-10, 1 - 1e-10))
    F[:, 29:29 + K] = 1.0
    return F


def set_features_np(n, K, p, kset, with_p):
    v = [np.log(n) / np.log(800.0)] + [float(K == k) for k in kset] + ([p / 15.0] if with_p else [])
    return np.array(v, dtype=np.float32)


def padded(X, psi, K, pmax):
    """One set as fixed-width arrays: X (n, pmax) zero-padded, theta (4,) with +inf beyond K - 1, beta (pmax,)."""
    n, p = X.shape
    Xp = np.zeros((n, pmax)); Xp[:, :p] = X
    th = np.full(JMAX, np.inf); th[:K - 1] = psi[:K - 1]
    be = np.zeros(pmax); be[:p] = psi[K - 1:]
    return Xp, th, be


# ---------------------------------------------------------------- torch builder
def feats(X, y, theta, beta, K, p, u, layout, slots=None, binf=None, kset=(3, 4, 5), with_p=False):
    """Network inputs for a batch of data sets with the same n, computed on X's device.

    X (B, n, P) covariates, zero beyond column p; y (B, n) categories 1..K; theta (B, 4) cut points, +inf beyond K - 1;
    beta (B, P) slopes, zero beyond p; K, p (B,); u (B, n) uniforms; slots (B, P) slot of each column (slots layout);
    binf (B, P) binary-column flags (tokens layout).
    Returns (rows, sets) for 'slots', (tok, rowf, cmask, sets) for 'tokens'; float32.
    """
    import torch
    dev = X.device
    X = X.double(); theta = theta.double(); beta = beta.double(); u = u.double()
    B, n, P = X.shape
    cm = (torch.arange(P, device=dev)[None, :] < p[:, None])                       # (B, P) real columns
    sd = X.std(1, keepdim=True)
    sd = torch.where(sd > 0, sd, torch.ones_like(sd))
    Z = (X - X.mean(1, keepdim=True)) / sd * cm[:, None, :]
    eta = torch.bmm(X, beta[:, :, None]).squeeze(-1)                                 # (B, n)
    se = eta.std(1, keepdim=True)
    se = torch.where(se > 0, se, torch.ones_like(se))
    etas = (eta - eta.mean(1, keepdim=True)) / se
    G = torch.sigmoid(theta[:, None, :] - eta[:, :, None])                           # (B, n, 4); 1 beyond K - 1
    zero = torch.zeros(B, n, 1, dtype=X.dtype, device=dev)
    Pr = torch.diff(torch.cat([zero, G, zero + 1.0], -1), dim=-1)                    # (B, n, 5)
    catm = (torch.arange(KMAX, device=dev)[None, :] < K[:, None]).double()[:, None, :]
    Pr = torch.where(catm > 0, Pr.clamp(1e-12, 1.0), torch.zeros_like(Pr))
    Yh = torch.nn.functional.one_hot(y.long() - 1, KMAX).double()
    pear = (Yh - Pr) / torch.sqrt(torch.where(catm > 0, Pr, torch.ones_like(Pr))) * catm
    C = torch.cat([zero, torch.cumsum(Pr, -1)], -1)                                  # (B, n, 6)
    yi = y.long()[..., None]
    lo, hi = C.gather(-1, yi - 1).squeeze(-1), C.gather(-1, yi).squeeze(-1)
    rqr = torch.special.ndtri((lo + u * (hi - lo)).clamp(1e-10, 1 - 1e-10))
    rowf = torch.cat([etas[..., None], Pr, Yh, pear, rqr[..., None], catm.expand(B, n, KMAX)], -1)   # (B, n, 22)
    sv = [torch.log(n * torch.ones(B, 1, dtype=X.dtype, device=dev)) / np.log(800.0)]
    sv += [(K[:, None] == k).double() for k in kset]
    if with_p:
        sv.append(p[:, None].double() / 15.0)
    sets = torch.cat(sv, -1).float()
    if layout == "slots":
        S = torch.nn.functional.one_hot(slots.long().clamp(min=0), NSLOT).double() * cm[:, :, None]   # (B, P, 6)
        cov = torch.bmm(Z, S)                                                        # (B, n, 6)
        smask = torch.bmm(cm[:, None, :].double(), S).expand(B, n, NSLOT)
        return torch.cat([cov, smask, rowf], -1).float(), sets
    tok = torch.stack([Z, (binf.double() * cm)[:, None, :].expand(B, n, P)], -1)      # (B, n, P, 2)
    return tok.float(), rowf.float(), cm.float(), sets


def set_low_priority(threads):
    """At most `threads` torch threads; below-normal priority on Windows (the local machine)."""
    import torch
    torch.set_num_threads(threads)
    if os.name == "nt":
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
