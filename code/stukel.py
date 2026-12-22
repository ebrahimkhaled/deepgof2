"""stukel.py -- the score test of Stukel (1988) for two further parameters of the logit link, on stored binary data sets.

Usage: python stukel.py POOL_DIR OUT.csv [workers]
The two added columns are eta^2 / 2 where the fitted linear predictor eta is not negative, and -eta^2 / 2 where it is negative. Their
scores at the fit are tested together, after the projection on the columns of the model: a chi-square distribution with two degrees
of freedom, or with one if eta has the same sign in all rows. The column `saturated` marks data sets whose covariates take no more
different values than the model has parameters; there no test of fit is possible. One row for each binary data set with a fit.
"""
import csv, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import chi2

from data_files import list_pool, read_set


def stukel(X, y, psi):
    """p-value and degrees of freedom; y is True for the second category, psi = (cut point, slopes)."""
    eta = X @ psi[1:] - psi[0]; pr = 1.0 / (1.0 + np.exp(-eta)); w = pr * (1.0 - pr); Xi = np.column_stack([np.ones(len(X)), X])
    Z = np.column_stack([0.5 * eta ** 2 * (eta >= 0), -0.5 * eta ** 2 * (eta < 0)]); Z = Z[:, (Z != 0).any(0)]
    U = Z.T @ (y - pr); ZX = (Z * w[:, None]).T @ Xi
    V = (Z * w[:, None]).T @ Z - ZX @ np.linalg.solve((Xi * w[:, None]).T @ Xi, ZX.T); s = np.sqrt(np.diag(V))
    if not (s > 0).all() or (len(V) == 2 and 1.0 / np.linalg.cond(V / np.outer(s, s), 1) < 1e-10):
        return np.nan, Z.shape[1]
    return float(chi2.sf(U @ np.linalg.solve(V, U), len(V))), len(V)


def one(f):
    d = read_set(f, boot=False)
    if d["status"] != 0 or d["K"] != 2:
        return None
    sat = len(np.unique(d["X"], axis=0)) <= d["q"]
    try:
        p, df = stukel(d["X"], d["y"] == 2, d["psi"])
    except np.linalg.LinAlgError:
        p, df = np.nan, 2
    return d["file"], "" if np.isnan(p) else repr(p), df, int(sat)


def main():
    files = list_pool(sys.argv[1]); out = sys.argv[2]; os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 2) as ex, open(out, "w", newline="") as h:
        w = csv.writer(h); w.writerow(["file", "p_stukel", "df_stukel", "saturated"]); r = [q for q in ex.map(one, files, chunksize=50) if q]; w.writerows(r)
    print(sys.argv[1], len(files), "files,", len(r), "binary sets with a fit,", sum(q[1] == "" for q in r), "without p-value,", sum(q[3] for q in r), "saturated")


if __name__ == "__main__":
    main()
