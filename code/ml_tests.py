"""ml_tests.py -- three published machine-learning tests used as baselines for the learned test. Each
statistic is computed on the observed data set and on every parametric-bootstrap refit of it, and gets the network's
rank p-value.

  mmd    MMD model criticism (Lloyd and Ghahramani 2015) in closed form: with a Gaussian kernel on the standardised
         covariates and the delta kernel on the category, sum over i != j of k(z_i, z_j) r_i'r_j / (n (n - 1)); the
         bandwidth is the median distance between the observed rows (X is the same for every refit)
  skce   the unbiased SKCE of Widmann, Lindsten and Zachariah (2019): mean over pairs i < j of
         exp(-TV(p_i, p_j) / nu) r_i'r_j, nu = median of the n x n matrix of TV distances of the replicate's fit
  c2st   the classifier two-sample test of Lopez-Paz and Oquab (2017) between the replicate and one companion response
         drawn from the replicate's own fit (same X); gives the test accuracy and the mean test logit difference
r_i = e(y_i) - p_i: the one-hot observed category minus the fitted category probabilities.

The functions take all replicates of one data set at once: Y (R, n) with categories 1..K, P (R, n, K) the fitted
probabilities of each replicate, Z (n, p) the standardised covariates. A large value always means misfit.
"""
import math
import time

import numba
import numpy as np
import torch

from data_files import fitted, standardise

SEED_TAG = 20261214
HIDDEN, EPOCHS, BATCH, LR = 20, 100, 64, 1e-3
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
STATS = ("mmd", "skce", "c2st", "c2stl")


def onehot(Y, K):
    return np.eye(K)[Y - 1]


def fitted_all(X, psis, K):
    return np.stack([fitted(np.asarray(psi, float), X, K)[0] for psi in psis])


def positive_median(v):
    """Median of v; if it is 0, the median of the positive values (1 if there are none)."""
    m = float(np.median(v))
    if m > 0:
        return m
    pos = v[v > 0]
    return float(np.median(pos)) if len(pos) else 1.0


def rank_p(stats):
    """T, B_ok and the rank p-value from the statistics of the observed set (first) and the refits (NaN = missing)."""
    T, Tb = stats[0], stats[1:]
    Tb = Tb[np.isfinite(Tb)]
    if not np.isfinite(T):
        return np.nan, len(Tb), np.nan
    return float(T), len(Tb), (1 + int(np.sum(Tb >= T - 1e-12))) / (len(Tb) + 1)


# ---------------------------------------------------------------- MMD
def sq_dists(Z):
    s = (Z ** 2).sum(1)
    return np.maximum(s[:, None] + s[None, :] - 2 * Z @ Z.T, 0.0)


def mmd_bandwidth(Z):
    D = np.sqrt(sq_dists(Z))
    return positive_median(D[np.triu_indices(len(Z), 1)])


def mmd_stats(Z, Y, P, sigma=None):
    R, n, K = P.shape
    if sigma is None:
        sigma = mmd_bandwidth(Z)
    Kx = np.exp(-sq_dists(Z) / (2 * sigma ** 2))
    np.fill_diagonal(Kx, 0.0)
    A = (onehot(Y, K) - P).transpose(1, 0, 2).reshape(n, R * K)
    return (A * (Kx @ A)).reshape(n, R, K).sum(axis=(0, 2)) / (n * (n - 1))


# ---------------------------------------------------------------- SKCE
@numba.njit(cache=False)
def tv_upper(P):
    """Total variation distances between the rows of P (n, K) for the pairs i < j, in row order."""
    n, K = P.shape
    out = np.empty(n * (n - 1) // 2)
    m = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = 0.0
            for k in range(K):
                s += abs(P[i, k] - P[j, k])
            out[m] = 0.5 * s
            m += 1
    return out


@numba.njit(cache=False)
def skce_sum(D, Rr, nu):
    """Mean over pairs i < j of exp(-D_ij / nu) r_i'r_j; D from tv_upper."""
    n, K = Rr.shape
    tot = 0.0
    m = 0
    for i in range(n):
        for j in range(i + 1, n):
            g = 0.0
            for k in range(K):
                g += Rr[i, k] * Rr[j, k]
            tot += math.exp(-D[m] / nu) * g
            m += 1
    return tot / m


def full_median(D, n):
    """Median of the full n x n distance matrix (zero diagonal, both triangles), as np.median of that matrix, from the
    n (n - 1) / 2 distances of the pairs i < j. Sorted, the full matrix is n zeros and then every pair distance twice,
    so its k-th smallest entry (k > n) is the ceil((k - n) / 2)-th smallest pair distance. If the median is 0, the
    median of the positive entries."""
    m = n * n
    ks = [m // 2, m // 2 + 1] if m % 2 == 0 else [(m + 1) // 2]
    ranks = sorted({-(-(k - n) // 2) - 1 for k in ks if k > n})
    part = np.partition(D, ranks) if ranks else D
    vals = [0.0 if k <= n else part[-(-(k - n) // 2) - 1] for k in ks]
    med = float(np.mean(vals))
    if med <= 0:
        pos = D[D > 0]
        med = float(np.median(pos)) if len(pos) else 1.0
    return med


def skce_stats(Y, P):
    R, n, K = P.shape
    Rr = onehot(Y, K) - P
    out = np.empty(R)
    for r in range(R):
        D = tv_upper(np.ascontiguousarray(P[r]))
        out[r] = skce_sum(D, np.ascontiguousarray(Rr[r]), full_median(D, n))
    return out


# ---------------------------------------------------------------- C2ST
def c2st_data(Z, y, P, g):
    """Companion, split and initial weights of one replicate, drawn from its own generator g in the planned order."""
    n, K = P.shape
    h = n // 2
    cum = np.cumsum(P, 1)[:, :-1]
    yc = 1 + (g.random(n)[:, None] > cum).sum(1)
    perm = g.permutation(n)
    tr, te = perm[:h], perm[h:]
    E = np.eye(K)
    obs, sim = np.hstack([Z, E[y - 1]]), np.hstack([Z, E[yc - 1]])
    d = Z.shape[1] + K
    a, c = 1 / np.sqrt(d), 1 / np.sqrt(HIDDEN)
    w = np.concatenate([g.uniform(-a, a, (d, HIDDEN)).ravel(), g.uniform(-a, a, HIDDEN), g.uniform(-c, c, HIDDEN),
                        g.uniform(-c, c, 1)])
    return (np.vstack([obs[tr], sim[tr]]), np.r_[np.ones(h), np.zeros(h)],
            np.vstack([obs[te], sim[te]]), np.r_[np.ones(n - h), np.zeros(n - h)], w)


def unpack(w, d):
    """Views of a flat parameter tensor w (R, d*H + 2H + 1): W1 (R, d, H), b1 (R, H), W2 (R, H), b2 (R, 1)."""
    R, H = w.shape[0], HIDDEN
    return (w[:, :d * H].view(R, d, H), w[:, d * H:d * H + H], w[:, d * H + H:d * H + 2 * H], w[:, d * H + 2 * H:])


def mlp_logits(w, x):
    W1, b1, W2, b2 = unpack(w, x.shape[2])
    h = torch.relu(torch.baddbmm(b1[:, None, :], x, W1))
    return torch.bmm(h, W2[:, :, None]).squeeze(-1) + b2


def mlp_grads(w, xb, yb):
    """Gradient of each replicate's mean binary cross-entropy on its minibatch, as a flat tensor like w (written out;
    checked against autograd in a separate test)."""
    W1, b1, W2, b2 = unpack(w, xb.shape[2])
    a = torch.baddbmm(b1[:, None, :], xb, W1)
    h = torch.relu(a)
    out = torch.bmm(h, W2[:, :, None]).squeeze(-1) + b2
    go = (torch.sigmoid(out) - yb) / yb.shape[1]
    gh = (go[:, :, None] * W2[:, None, :]).mul_(a > 0)
    R = w.shape[0]
    return torch.cat([torch.bmm(xb.transpose(1, 2), gh).reshape(R, -1), gh.sum(1),
                      torch.bmm(h.transpose(1, 2), go[:, :, None]).reshape(R, -1), go.sum(1, keepdim=True)], 1)


def adam_step(w, g, m1, m2, t):
    """Adam as written in the paper's efficient form and in Torch7's optim.adam, the optimizer of the reference code:
    w -= lr sqrt(1 - b2^t) / (1 - b1^t) m / (sqrt(v) + eps)."""
    step = LR * np.sqrt(1 - BETA2 ** t) / (1 - BETA1 ** t)
    m1.mul_(BETA1).add_(g, alpha=1 - BETA1)
    m2.mul_(BETA2).addcmul_(g, g, value=1 - BETA2)
    w.addcdiv_(m1, m2.sqrt().add_(EPS), value=-step)


def c2st_stats(Z, Y, P, dseed, bs, epochs=EPOCHS, batch=BATCH):
    """Test accuracy and mean test logit difference (observed minus companion) of each replicate; bs are the replicate
    numbers (0 = observed). The networks of all replicates are trained side by side, each on its own rows."""
    R, n, K = P.shape
    gens = [np.random.default_rng([int(dseed), int(b), SEED_TAG]) for b in bs]
    parts = [c2st_data(Z, Y[r], P[r], gens[r]) for r in range(R)]
    f32 = lambda k: torch.from_numpy(np.stack([q[k] for q in parts]).astype(np.float32))
    Xtr, Ltr, Xte, Lte, w = f32(0), f32(1), f32(2), f32(3), f32(4)
    m1, m2 = torch.zeros_like(w), torch.zeros_like(w)
    ntr = Xtr.shape[1]
    t = 0
    for _ in range(epochs):
        order = torch.from_numpy(np.stack([g.permutation(ntr) for g in gens]))
        Xe = torch.take_along_dim(Xtr, order[:, :, None], dim=1)          # this epoch's row order
        Le = torch.take_along_dim(Ltr, order, dim=1)
        for s in range(0, ntr, batch):
            t += 1
            adam_step(w, mlp_grads(w, Xe[:, s:s + batch], Le[:, s:s + batch]), m1, m2, t)
    logit = mlp_logits(w, Xte).double()
    one = Lte > 0.5
    acc = ((logit >= 0) == one).sum(1).double() / Lte.shape[1]
    diff = (logit * one).sum(1) / one.sum(1) - (logit * ~one).sum(1) / (~one).sum(1)
    return np.c_[acc.numpy(), diff.numpy()]


# ---------------------------------------------------------------- one data set
def replicates(d):
    """Responses, fitted probabilities and replicate numbers of one data set: the observed set and its good refits."""
    bs = [0] + [b + 1 for b in range(d["B"]) if d["boot_ok"][b]]
    Y = np.stack([d["y"]] + [d["boot_y"][b - 1] for b in bs[1:]])
    P = fitted_all(d["X"], [d["psi"]] + [d["boot_psi"][b - 1] for b in bs[1:]], d["K"])
    return Y, P, np.array(bs)


def set_stats(d, which):
    """Statistics of every replicate of one data set (read by data_files.read_set with its refits): {name: array of
    length B + 1}, NaN for a missing refit, and the seconds each took. which: a subset of ('mmd', 'skce', 'c2st');
    c2st gives the accuracy (c2st) and the logit difference (c2stl)."""
    Y, P, bs = replicates(d)
    Z = standardise(d["X"])

    def full(v):
        x = np.full(d["B"] + 1, np.nan)
        x[bs] = v
        return x

    out, secs = {}, {}
    if "mmd" in which:
        t0 = time.perf_counter()
        out["mmd"] = full(mmd_stats(Z, Y, P))
        secs["mmd"] = time.perf_counter() - t0
    if "skce" in which:
        t0 = time.perf_counter()
        out["skce"] = full(skce_stats(Y, P))
        secs["skce"] = time.perf_counter() - t0
    if "c2st" in which:
        t0 = time.perf_counter()
        v = c2st_stats(Z, Y, P, d["meta"]["dseed"], bs)
        out["c2st"], out["c2stl"] = full(v[:, 0]), full(v[:, 1])
        secs["c2st"] = time.perf_counter() - t0
    return out, secs
