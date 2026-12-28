"""published_score_tests.py -- published score tests of fitted binary logistic and proportional-odds models on every stored data set.

Model: P(Y <= j | x) = F(eta_j) with eta_j = theta_j - x'b, j = 1, ..., K - 1, and F the logistic function; K = 2 is binary logistic regression.
A direction of misfit changes the cumulative probability of row i at cut point j by c D_ij. Its score is the derivative of the log-likelihood at c = 0,
and its variance is the expected information after the part that the parameters of the model explain has been taken out. Tests:

    reset1, reset2   RESET, Ramalho and Ramalho (2012); ordered logit: Murphy (1996). Square, or square and cube, of the linear predictor
    scale            the scale is exp(z'gamma), z all covariates. Davidson and MacKinnon (1984); ordered logit: Murphy (1996), Weiss (1997)
    asym             F is replaced by F^alpha (three or more categories). Murphy (1996), Weiss (1997)
    im               information matrix test, all different elements, covariance with expected values. Orme (1988); ordered logit: Weiss (1997)
    or               Pearson statistic of the single rows, standardised, two-sided. Osius and Rojek (1992)

Each test has two p-values: p_<name> from the chi-squared (or normal) limit, p_<name>_b from the rank of the statistic among 999 outcomes drawn from the fit.

    python published_score_tests.py --pool FOLDER --out FILE.csv [--parts 8 --part 0] [--every 1]        FOLDER holds *.pack (compact_files.R, new_kinds_for_r.py)
    python published_score_tests.py --merge FILE.csv --parts 8

A run writes blocks of 200 rows to FILE.csv.part<k> and leaves out the data sets that are already there."""
import argparse
import glob
import os
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
import pandas as pd
from scipy.linalg import svd
from scipy.special import expit
from scipy.stats import chi2, norm

MAGIC, HDR, DRAWS = 20261211, 10, 999
TESTS = ("reset1", "reset2", "scale", "asym", "im", "or")
COLUMNS = ["file", "i", "n", "K", "p"] + [f"p_{t}{s}" for t in TESTS for s in ("", "_b")] + ["df_im", "sec"]


# ------------------------------------------------------------------------------------------------------------------------------ data
def records(path):
    """(number of the set, seed, X, y in 0..K-1, theta, b) for every data set with a fit in a .pack file"""
    buf = open(path, "rb").read()
    at = 0
    while at < len(buf):
        number = int(np.frombuffer(buf, "<i4", 1, at)[0])
        head = np.frombuffer(buf, "<i4", HDR, at + 4)
        assert head[0] == MAGIC, "bad record in " + path
        n, K, p, q, status, fields = (int(head[k]) for k in (2, 3, 4, 5, 7, 8))
        at += 4 + 4 * HDR
        seed = int(np.frombuffer(buf, "<f8", 1, at)[0])
        at += 8 * fields
        if status:
            continue
        X = np.frombuffer(buf, "<f8", n * p, at).reshape(p, n).T.copy()
        at += 8 * n * p
        y = np.frombuffer(buf, "i1", n, at).astype(np.int64) - 1
        at += n
        psi = np.frombuffer(buf, "<f8", q, at).copy()
        at += 8 * q
        yield number, seed, X, y, psi[: K - 1], psi[K - 1 :]


# ----------------------------------------------------------------------------------------------------------------------------- the fit
class Fit:
    """A fitted model. Directions are arrays (n, K - 1, S) of changes of the cumulative probabilities. weighted() turns them into columns with n K rows,
    [D_ij - D_i(j-1)] / P_ij^(1/2), whose cross product is their expected information."""

    def __init__(self, X, y, theta, b):
        self.n, self.p = X.shape
        self.K, self.y = len(theta) + 1, y
        spread = X.std(0)
        self.Z = (X - X.mean(0)) / np.where(spread > 0, spread, 1.0)
        self.index = X @ b
        self.eta = theta[None, :] - self.index[:, None]
        self.F, upper = expit(self.eta), expit(-self.eta)
        self.f = self.F * upper
        P = np.empty((self.n, self.K))
        P[:, 0], P[:, -1] = self.F[:, 0], upper[:, -1]
        for j in range(1, self.K - 1):                                       # F(a) - F(b) = F(a) F(-b) (1 - exp(b - a)), without loss of digits
            P[:, j] = self.F[:, j] * upper[:, j - 1] * -np.expm1(theta[j - 1] - theta[j])
        self.P = P
        self.root = np.sqrt(np.maximum(P, 1e-300))
        cuts = np.einsum("ij,jk->ijk", self.f, np.eye(self.K - 1))
        slopes = self.f[:, :, None] * self.Z[:, None, :]
        self.basis = np.linalg.qr(self.weighted(np.concatenate([cuts, slopes], 2)))[0]
        self.tolerance = np.finfo(float).eps * self.n * self.K               # zero for a singular value: precision times the number of rows

    def weighted(self, D):
        full = np.zeros((self.n, self.K + 1, D.shape[2]))
        full[:, 1 : self.K] = D
        return (np.diff(full, axis=1) / self.root[:, :, None]).transpose(1, 0, 2).reshape(self.n * self.K, -1)

    def outside(self, R):
        """directions of length one without the part that the parameters of the model explain; projected twice against rounding error"""
        size = np.sqrt(np.sum(R**2, 0))
        R = R[:, size > 1e-12] / size[size > 1e-12]
        for _ in range(2):
            R = R - self.basis @ (self.basis.T @ R)
        return R

    def draw(self, rng, number):
        u = rng.random((self.n, number))
        return (u[:, :, None] > np.cumsum(self.P, 1)[:, None, : self.K - 1]).sum(2)

    def scores(self, R, Y):
        """scores of the weighted directions R (orthogonal to the model) for every column of Y"""
        n = self.n
        return sum((R[k * n : (k + 1) * n] / self.root[:, [k]]).T @ (Y == k) for k in range(self.K))


def rank_p(statistic):
    """share of the outcomes with a statistic at least as large as the observed one, which comes first and is counted, too"""
    t = statistic[0]
    return np.mean(statistic >= t - 1e-9 * max(1.0, abs(t)))


def joint(fit, R, Y):
    """score test of all directions together: chi-squared p-value, rank among the drawn outcomes, degrees of freedom"""
    R = fit.outside(R)
    if not R.shape[1]:
        return np.nan, np.nan, 0
    W, left, _ = svd(R, full_matrices=False, check_finite=False, lapack_driver="gesdd")
    W = W[:, left > fit.tolerance]
    if not W.shape[1]:
        return np.nan, np.nan, 0
    W = W - fit.basis @ (fit.basis.T @ W)
    statistic = np.sum(fit.scores(W, Y) ** 2, 0)
    return chi2.sf(statistic[0], W.shape[1]), rank_p(statistic), W.shape[1]


# ------------------------------------------------------------------------------------------------------------------------------ directions
def reset(fit, power):
    """powers 2 to `power` of the linear predictor, added to it at every cut point"""
    v = fit.index - fit.index.mean()
    v = v / max(np.abs(v).max(), 1e-12)
    return fit.f[:, :, None] * np.stack([v**k for k in range(2, power + 1)], 1)[:, None, :]


def scale(fit):
    """eta_j exp(-z'gamma): the derivative with respect to gamma is -eta_j z"""
    return (fit.f * fit.eta)[:, :, None] * fit.Z[:, None, :]


def asymmetry(fit):
    """F^alpha: the derivative at alpha = 1 is F log F"""
    return (fit.F * -np.logaddexp(0, -fit.eta))[:, :, None]


def information_matrix(fit):
    """Second derivatives of the category probabilities over the probabilities. For two cut points they vanish; for a cut point with itself or with a slope
    only this cut point changes, by f'(eta_j) times 1 or x; for two slopes every cut point changes, by f'(eta_j) x_a x_b."""
    slope = fit.f * (1 - 2 * fit.F)
    ones = np.column_stack([np.ones(fit.n), fit.Z])
    single = np.einsum("ij,jk,ia->ijka", slope, np.eye(fit.K - 1), ones).reshape(fit.n, fit.K - 1, -1)
    a, b = np.triu_indices(fit.p)
    return np.concatenate([single, slope[:, :, None] * (fit.Z[:, a] * fit.Z[:, b])[:, None, :]], 2)


def pearson(fit, Y):
    """sum of 1 / P_i(y_i): a score of the direction 1 / P_ij on the scale of log P_ij"""
    g = 1 / np.maximum(fit.P, 1e-100)
    R = (fit.root * (g - fit.K)).T.reshape(-1, 1)                            # the mean of 1 / P over the categories is K
    R = R / np.sqrt(np.sum(R**2))
    for _ in range(2):
        R = R - fit.basis @ (fit.basis.T @ R)
    left = np.sqrt(np.sum(R**2))
    if left <= fit.tolerance:
        return np.nan, np.nan
    z = np.abs(fit.scores(R / left, Y)[0])
    return 2 * norm.sf(z[0]), rank_p(z)


def all_tests(X, y, theta, b, seed, draws=DRAWS):
    fit = Fit(X, y, theta, b)
    Y = np.column_stack([y, fit.draw(np.random.default_rng([seed, 999]), draws)])
    out = {}
    for name, D in (("reset1", reset(fit, 2)), ("reset2", reset(fit, 3)), ("scale", scale(fit)), ("asym", asymmetry(fit) if fit.K > 2 else None), ("im", information_matrix(fit))):
        if D is None:
            continue
        p, q, df = joint(fit, fit.weighted(D), Y)
        out[f"p_{name}"], out[f"p_{name}_b"] = p, q
        if name == "im":
            out["df_im"] = df
    out["p_or"], out["p_or_b"] = pearson(fit, Y)
    return out


# ------------------------------------------------------------------------------------------------------------------------------ the runs
def run(pool, out, part, parts, every, block=200):
    name, rows, start = f"{out}.part{part}", [], time.time()
    done = set(pd.read_csv(name)["i"]) if os.path.exists(name) else set()

    def write():
        pd.DataFrame(rows).reindex(columns=COLUMNS).to_csv(name, mode="a", header=not os.path.exists(name), index=False, float_format="%.6g")
        rows.clear()

    count = 0
    for path in sorted(glob.glob(pool + "/*.pack"))[part::parts]:
        for number, seed, X, y, theta, b in records(path):
            count += 1
            if number in done or count % every:
                continue
            t0 = time.time()
            row = dict(file=f"d{number:08d}.bin", i=number, n=len(y), K=len(theta) + 1, p=X.shape[1])
            try:
                row.update(all_tests(X, y, theta, b, seed % 2**32))
            except np.linalg.LinAlgError:
                pass
            row["sec"] = time.time() - t0
            rows.append(row)
            if len(rows) == block:
                write()
    if rows or not os.path.exists(name):                                      # a part without data sets leaves a file with the header
        write()
    print(f"part {part}: finished, {count} data sets, {time.time() - start:.0f} s", flush=True)


def merge(out, parts):
    D = pd.concat([pd.read_csv(f"{out}.part{k}") for k in range(parts)], ignore_index=True)
    assert not D["i"].duplicated().any(), "a data set occurs twice"
    D.sort_values("i").to_csv(out, index=False)
    print(f"{out}: {len(D)} data sets, {D['sec'].mean():.3f} s each; without a value: " + ", ".join(f"{c} {int(D[c].isna().sum())}" for c in D if c.startswith("p_")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool")
    ap.add_argument("--out")
    ap.add_argument("--merge")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--every", type=int, default=1, help="only every m-th data set")
    a = ap.parse_args()
    if a.merge:
        merge(a.merge, a.parts)
    else:
        run(a.pool, a.out, a.part, a.parts, a.every)
