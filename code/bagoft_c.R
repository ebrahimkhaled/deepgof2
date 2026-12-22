# bagoft_c.R -- the BAGofT test (Zhang, Ding and Yang 2023, JASA 118:1115) in C, with the p-values of the package BAGofT.
#
# The steps are those of bagoft.fast of the package ebrahim.gof, which repeats the package BAGofT 1.0.0 (GPL-3) call by call: 100
# random splits, a logistic fit and a regression forest of 60 trees for its Pearson residuals on one part, groups of rows by the
# predictions of the forest, a chi-square statistic for these groups on the other part, the mean of the 100 p-values, and the same
# for 100 responses drawn from the fitted model. The tree code follows regTree.c and regrf.c of the package randomForest
# (Breiman, Cutler, Liaw and Wiener, GPL-2 or later).
# Every random number is drawn by the same generator in the same order as in the packages, also the numbers that randomForest spends
# on the importance of the variables, although the importance itself is not computed. For the same seed the p-value is therefore the
# same. `exact = FALSE` sorts each variable once for every split instead of once for every node: the same forest, except that sums
# over tied covariate values are added in another order.
#
# Use: source it, dyn.load(build_bagoft(folder)), then bagoft_c(y01, X). Rscript bagoft_c.R test compares it with bagoft.fast.

BAGOFT_C <- r"(
#pragma GCC optimize("O3", "no-math-errno", "no-trapping-math")
#pragma GCC target("avx2,fma")
#include <R.h>
#include <Rinternals.h>
#include <Rmath.h>
#include <R_ext/Random.h>
#include <R_ext/Utils.h>
#include <R_ext/Applic.h>
#include <string.h>
#include <float.h>

#define TERMINAL -1
#define TOSPLIT -2
#define INTERIOR -3

/* ------------------------------------------------ logistic fit as in glm.fit: the same start, steps, QR and stopping rule */
static inline double linkinv(double e) { double t = e < -30 ? DBL_EPSILON : (e > 30 ? 1 / DBL_EPSILON : exp(e)); return t / (1 + t); }
static inline double mueta(double e) { if (e > 30 || e < -30) return DBL_EPSILON; double o = 1 + exp(e); return exp(e) / (o * o); }
static double deviance(const double *y, const double *mu, int n) { long double s = 0; for (int i = 0; i < n; i++) s += -2 * (y[i] > .5 ? log(mu[i]) : log(1 - mu[i])); return (double) s; }
typedef struct { double *A, *z, *b, *rsd, *qty, *qraux, *work, *eta; int *piv; } FIT;
static void glm_fit(const double *X, const double *y, int n, int q, double *coef, double *mu, FIT *f) {
  double tol = 1e-11, dev, old; int one = 1, k;
  for (int i = 0; i < n; i++) { double m = (y[i] + .5) / 2; f->eta[i] = log(m / (1 - m)); mu[i] = linkinv(f->eta[i]); }
  old = deviance(y, mu, n);
  for (int it = 0; it < 25; it++) {
    for (int i = 0; i < n; i++) { double d = mueta(f->eta[i]), w = sqrt(d * d / (mu[i] * (1 - mu[i]))); f->z[i] = (f->eta[i] + (y[i] - mu[i]) / d) * w; f->rsd[i] = w; }
    for (int j = 0; j < q; j++) for (int i = 0; i < n; i++) f->A[i + (size_t) n * j] = X[i + (size_t) n * j] * f->rsd[i];
    for (int j = 0; j < q; j++) { f->piv[j] = j + 1; f->b[j] = 0; }
    memcpy(f->rsd, f->z, 8 * n); memcpy(f->qty, f->z, 8 * n);
    F77_CALL(dqrls)(f->A, &n, &q, f->z, &one, &tol, f->b, f->rsd, f->qty, &k, f->piv, f->qraux, f->work);
    for (int j = 0; j < q; j++) coef[j] = 0;
    for (int j = 0; j < k; j++) coef[f->piv[j] - 1] = f->b[j];
    for (int i = 0; i < n; i++) f->eta[i] = 0;
    for (int j = 0; j < q; j++) if (coef[j] != 0) for (int i = 0; i < n; i++) f->eta[i] += X[i + (size_t) n * j] * coef[j];
    for (int i = 0; i < n; i++) mu[i] = linkinv(f->eta[i]);
    dev = deviance(y, mu, n);
    if (fabs(dev - old) / (fabs(dev) + .1) < 1e-8) break;
    old = dev;
  }
}

/* ------------------------------------------------ squared distance correlation up to a factor that does not depend on x */
typedef struct { double x, y; } XY;
static int by_x(const void *a, const void *b) { double u = ((const XY *) a)->x, v = ((const XY *) b)->x; return (u > v) - (u < v); }
/* mean of |x_i - x_j| |y_i - y_j| over all pairs, with Fenwick trees over the ranks of y; ry = rank of y (1..n), ties share a rank */
static double cross(const double *x, const double *y, const int *ry, const int *ox, int n, double *T) {
  memset(T, 0, 8 * 4 * (n + 1)); double s = 0, c0 = 0, cx = 0, cy = 0, cxy = 0;
  for (int a = 0; a < n; a++) {
    int i = ox[a]; double X = x[i], Y = y[i], l0 = 0, lx = 0, ly = 0, lxy = 0;
    for (int k = ry[i]; k > 0; k -= k & -k) { l0 += T[4 * k]; lx += T[4 * k + 1]; ly += T[4 * k + 2]; lxy += T[4 * k + 3]; }
    /* earlier points have x_j <= X: |X - x_j| = X - x_j; split by y_j <= Y */
    double low = X * Y * l0 - X * ly - Y * lx + lxy, h0 = c0 - l0, hx = cx - lx, hy = cy - ly, hxy = cxy - lxy, high = -(X * Y * h0 - X * hy - Y * hx + hxy);
    s += low + high; c0 += 1; cx += X; cy += Y; cxy += X * Y;
    for (int k = ry[i]; k <= n; k += k & -k) { T[4 * k] += 1; T[4 * k + 1] += X; T[4 * k + 2] += Y; T[4 * k + 3] += X * Y; }
  }
  return 2 * s / n / n;
}
static void row_means(const double *x, const int *ox, int n, double *a) {                 /* a_i = mean_j |x_i - x_j| */
  double tot = 0, run = 0; for (int i = 0; i < n; i++) tot += x[i];
  for (int k = 0; k < n; k++) { int i = ox[k]; a[i] = (x[i] * k - run + (tot - run) - x[i] * (n - k)) / n; run += x[i]; }
}
static void order_rank(const double *x, int n, int *o, int *r, double *tmp) {
  for (int i = 0; i < n; i++) { tmp[i] = x[i]; o[i] = i; }
  rsort_with_index(tmp, o, n); int k = 0; for (int i = 0; i < n; i++) { if (!i || tmp[i] > tmp[i - 1]) k++; r[o[i]] = k; }
}
static double dcov2(const double *x, const double *ax, const double *y, const double *ay, const int *ry, const int *ox, int n, double *T) {
  double s1 = cross(x, y, ry, ox, n, T), mx = 0, my = 0, s3 = 0; for (int i = 0; i < n; i++) { mx += ax[i]; my += ay[i]; s3 += ax[i] * ay[i]; }
  return s1 + mx / n * my / n - 2 * s3 / n;
}

/* ------------------------------------------------ one regression tree, the code of randomForest for numeric covariates and mtry = 1 */
typedef struct { int *L, *R, *st, *var, *start, *pop, *jdex, *ncase, *used; double *cut, *mean, *xt, *ut, *v, *yl, *cr, *cs, *inv; } TREE;
static void grow(const double *x, const double *y, int mdim, int n, int nodes, int nthsize, int *size, TREE *t, const int *so, int *pos, int *where, int exact) {
  memset(t->st, 0, sizeof(int) * nodes); memset(t->start, 0, sizeof(int) * nodes); memset(t->pop, 0, sizeof(int) * nodes); memset(t->mean, 0, 8 * nodes);
  for (int i = 0; i < n; i++) t->jdex[i] = i + 1;
  if (!exact) memset(where, 0, sizeof(int) * n);
  int cur = 0; t->pop[0] = n; t->st[0] = TOSPLIT; double av = 0; for (int i = 0; i < n; i++) av = (i * av + y[i]) / (i + 1); t->mean[0] = av;
  for (int k = 0; k < nodes - 2; k++) {
    if (k > cur || cur >= nodes - 2) break;
    if (t->st[k] != TOSPLIT) continue;
    int a = t->start[k], m = t->pop[k], e = a + m - 1, *jd = t->jdex, *nc = t->ncase; double sum = m * t->mean[k], *v = t->v, *yl = t->yl, *xt = t->xt;
    int kv = (int) (unif_rand() * mdim), found = 0; double best = 0, at = 0;
    for (int j = a; j <= e; j++) { v[j] = xt[j] = x[kv + (jd[j] - 1) * mdim]; yl[j] = y[jd[j] - 1]; }
    if (exact || m < 24) { for (int j = a; j <= e; j++) nc[j] = j + 1; R_qsort_I(v, nc, a + 1, e + 1); if (v[a] >= v[e]) { t->st[k] = TERMINAL; continue; } }
    else {                                            /* the rows of the node in the order of the presorted variable */
      double lo = v[a], hi = v[a]; for (int j = a + 1; j <= e; j++) { if (v[j] < lo) lo = v[j]; if (v[j] > hi) hi = v[j]; } if (lo >= hi) { t->st[k] = TERMINAL; continue; }
      for (int j = a; j <= e; j++) pos[jd[j] - 1] = j; const int *s = so + (size_t) n * kv; int j = a;
      for (int i = 0; i < n; i++) if (where[s[i]] == k) { v[j] = x[kv + s[i] * mdim]; nc[j++] = pos[s[i]] + 1; }
    }
    double parent = sum * sum / m, sl = 0, sr = sum; int nl = 0, nr = m, tie = 1;
    if (!exact) {
      double *cr = t->cr, *cs = t->cs, s = 0; for (int j = a; j < e; j++) { s += yl[nc[j] - 1]; cs[j - a] = s; }
      const double *iv = t->inv; int g = m - 1; for (int j = 0; j < g; j++) { double u = cs[j], w = sum - u; cr[j] = u * u * iv[j + 1] + w * w * iv[m - 1 - j] - parent; }
      for (int j = 0; j < g; j++) if (cr[j] >= best && v[a + j] < v[a + j + 1]) {
        if (cr[j] > best) { at = (v[a + j] + v[a + j + 1]) / 2.0; best = cr[j]; tie = 1; }
        if (cr[j] == best) { tie++; if (unif_rand() < 1.0 / tie) at = (v[a + j] + v[a + j + 1]) / 2.0; }
      }
    } else for (int j = a; j < e; j++) {
      double d = yl[nc[j] - 1]; sl += d; sr -= d; nl++; nr--;
      if (v[j] < v[j + 1]) {
        double crit = (sl * sl / nl) + (sr * sr / nr) - parent;
        if (crit > best) { at = (v[j] + v[j + 1]) / 2.0; best = crit; tie = 1; }
        if (crit == best) { tie++; if (unif_rand() < 1.0 / tie) { at = (v[j] + v[j + 1]) / 2.0; best = crit; } }
      }
    }
    if (best > 0) found = 1;
    if (unif_rand() < 1.0 / 2) found = 1;             /* the tie rule of the variables: with mtry = 1 the value is spent, and a split with no gain is taken in half of the cases */
    if (!found) { t->st[k] = TERMINAL; continue; }
    int l = a; for (int j = a; j <= e; j++) if (xt[j] <= at) nc[l++] = jd[j];
    int end = imax2(l - 1, a), r = end + 1; for (int j = a; j <= e; j++) if (xt[j] > at) { if (r >= n) break; nc[r++] = jd[j]; }
    if (end >= e) end = e - 1;
    for (int j = a; j <= e; j++) jd[j] = nc[j];
    t->var[k] = kv; t->used[kv] = 1; t->cut[k] = at; t->st[k] = INTERIOR;
    t->pop[cur + 1] = end - a + 1; t->pop[cur + 2] = e - end; t->start[cur + 1] = a; t->start[cur + 2] = end + 1;
    for (int c = 1; c <= 2; c++) {
      int s0 = t->start[cur + c], p = t->pop[cur + c]; av = 0; if (exact) for (int j = 0; j < p; j++) av = (j * av + y[jd[s0 + j] - 1]) / (j + 1); else { for (int j = 0; j < p; j++) av += y[jd[s0 + j] - 1]; av /= p; }
      t->mean[cur + c] = av; t->st[cur + c] = p <= nthsize ? TERMINAL : TOSPLIT; if (!exact) for (int j = 0; j < p; j++) where[jd[s0 + j] - 1] = cur + c;
    }
    t->L[k] = cur + 1; t->R[k] = cur + 2; cur += 2;
  }
  *size = cur + 1; for (int k = 0; k < nodes; k++) if (t->st[k] == TOSPLIT) t->st[k] = TERMINAL;
}

/* ------------------------------------------------ the forest: predictions for the training rows (pt) and the test rows (pe) */
static void forest(const double *xt, const double *y, int nt, const double *xe, int ne, int mdim, int ntree, int nodes, TREE *t, double *xb, double *yb, int *in, int *idx, double *pt, double *pe,
                   const int *so, int *sb, int *cnt, int *pos, int *where, int *leaf, int exact) {
  int size; memset(pt, 0, 8 * nt); memset(pe, 0, 8 * ne);
  for (int b = 0; b < ntree; b++) {
    memset(in, 0, sizeof(int) * nt); memset(t->used, 0, sizeof(int) * mdim);
    for (int i = 0; i < nt; i++) idx[i] = unif_rand() * nt;
    for (int i = 0; i < nt; i++) { int k = idx[i]; in[k]++; yb[i] = y[k]; for (int m = 0; m < mdim; m++) xb[m + i * mdim] = xt[m + k * mdim]; }
    if (!exact) {                                     /* order of the bootstrap rows for every variable, from the order of the training rows */
      cnt[0] = 0; for (int i = 0; i < nt; i++) cnt[i + 1] = cnt[i] + in[i]; int *fill = pos; memcpy(fill, cnt, sizeof(int) * nt); int *lst = where; for (int i = 0; i < nt; i++) lst[fill[idx[i]]++] = i;
      for (int m = 0; m < mdim; m++) { const int *s = so + (size_t) nt * m; int *d = sb + (size_t) nt * m, k = 0; for (int i = 0; i < nt; i++) for (int j = cnt[s[i]]; j < cnt[s[i] + 1]; j++) d[k++] = lst[j]; }
    }
    grow(xb, yb, mdim, nt, nodes, 5, &size, t, sb, pos, where, exact);
    int oob = 0, u = 0; for (int i = 0; i < nt; i++) oob += in[i] == 0; for (int m = 0; m < mdim; m++) u += t->used[m];
    for (int i = 0; i < oob * u; i++) unif_rand();   /* spent by randomForest on the importance of the variables */
    for (int w = 0; w < 2; w++) {
      const double *x = w ? xe : xt; double *p = w ? pe : pt; int n = w ? ne : nt;
      if (!exact && !w) { for (int i = 0; i < nt; i++) leaf[i] = -1; for (int i = 0; i < nt; i++) leaf[idx[i]] = where[i]; }
      for (int i = 0; i < n; i++) { if (!exact && !w && leaf[i] >= 0) { p[i] += t->mean[leaf[i]]; continue; } int k = 0; const double *r = x + (size_t) i * mdim; while (t->st[k] != TERMINAL) k = r[t->var[k]] <= t->cut[k] ? t->L[k] : t->R[k]; p[i] += t->mean[k]; }
    }
  }
  for (int i = 0; i < nt; i++) pt[i] /= ntree;
  for (int i = 0; i < ne; i++) pe[i] /= ntree;
}

/* ------------------------------------------------ groups */
static int distinct(double *v, int n) { R_rsort(v, n); int k = 0; for (int i = 0; i < n; i++) if (!i || v[i] != v[k - 1]) v[k++] = v[i]; return k; }
static double quant(const double *u, int n, double p) { double ix = 1 + (n - 1) * p, lo = floor(ix), hi = ceil(ix), q = u[(int) lo - 1]; if (ix > lo && u[(int) hi - 1] != q) { double h = ix - lo; q = (1 - h) * q + h * u[(int) hi - 1]; } return q; }
static int bin(double x, const double *b, int nb) {      /* .bincode(x, b, right = TRUE, include.lowest = TRUE), bins from 0; -1: outside */
  int lo = 0, hi = nb - 1; if (x < b[lo] || b[hi] < x || (x == b[lo] && 0)) return -1;
  while (hi - lo >= 2) { int m = (hi + lo) / 2; if (x > b[m]) lo = m; else hi = m; } return lo;
}

/* X (n x q) with the intercept, Z (n x p) the covariates for the forest. Returns the p-value and the three statistics of the data. */
SEXP bagoft_c(SEXP X_, SEXP Z_, SEXP y_, SEXP set_, SEXP exact_) {
  int n = nrows(X_), q = ncols(X_), p = ncols(Z_), *S = INTEGER(set_), exact = asLogical(exact_); const double *X = REAL(X_), *Z = REAL(Z_);
  int nsplit = S[0], nsim = S[1], ne = S[2], ntree = S[3], Kmax = S[4], nmin = S[5], maxn = S[6], nt = n - ne, sel = p > 5 ? 5 : p, nodes = imin2(2 * nt + 1, 2 * maxn - 1);
  #define D(k) ((double *) R_alloc((size_t) (k), 8))
  #define I(k) ((int *) R_alloc((size_t) (k), sizeof(int)))
  FIT f = {D((size_t) n * q), D(n), D(q), D(n), D(n), D(q), D(2 * q), D(n), I(q)};
  TREE t = {I(nodes + 2), I(nodes + 2), I(nodes + 2), I(nodes + 2), I(nodes + 2), I(nodes + 2), I(n), I(n), I(p), D(nodes + 2), D(nodes + 2), D(n), D(n), D(n), D(n), D(n + 1), D(n + 1), D(n + 2)}; for (int i = 1; i <= n + 1; i++) t.inv[i] = 1.0 / i;
  double *y = D(n), *prob = D(n), *coef = D(q), *mu = D(n), *XT = D((size_t) n * q), *yt = D(n), *ytest = D(n), *res = D(n), *zt = D((size_t) n * sel), *ze = D((size_t) n * sel), *xb = D((size_t) n * sel), *yb = D(n), *pt = D(n), *pe = D(n), *rt = D(n), *ur = D(n), *dT = D(n), *vT = D(n),
         *brk = D(Kmax + 4), *sd = D(Kmax + 4), *sv = D(Kmax + 4), *chi = D(Kmax + 1), *col = D(n), *am = D(n), *ay = D(n), *tmp = D(n), *T = D(4 * (n + 2)), *key = D(p), *stat = D(nsim + 1);
  int *perm = I(n), *isT = I(n), *rowT = I(n), *rowE = I(n), *in = I(n), *idx = I(n), *vs = I(p), *oo = I(n), *rk = I(n), *ory = I(n), *rky = I(n), *so = I((size_t) n * sel), *sb = I((size_t) n * sel), *cnt = I(n + 1), *pos = I(n + 1), *where = I(n + 1), *leaf = I(n + 1), *grp = I(n), *freq = I(Kmax + 4), *map = I(Kmax + 4);
  SEXP ans = PROTECT(allocVector(REALSXP, 4)); double med = 0, low = 0, *pv = D(nsplit);
  GetRNGstate(); memcpy(y, REAL(y_), 8 * n);
  for (int b = 0; b <= nsim; b++) {
    if (b == 1) glm_fit(X, REAL(y_), n, q, coef, prob, &f);
    if (b) for (int i = 0; i < n; i++) y[i] = rbinom(1, prob[i]);
    long double acc = 0;
    for (int s = 0; s < nsplit; s++) {
      /* sample(1:n, nt): the training rows in the order of the draw, the test rows in the order of the data */
      for (int i = 0; i < n; i++) { perm[i] = i; isT[i] = 0; } int m = n; for (int i = 0; i < nt; i++) { int j = (int) R_unif_index(m); rowT[i] = perm[j]; isT[rowT[i]] = 1; perm[j] = perm[--m]; } int c = 0; for (int i = 0; i < n; i++) if (!isT[i]) rowE[c++] = i;
      for (int j = 0; j < q; j++) for (int i = 0; i < nt; i++) XT[i + (size_t) nt * j] = X[rowT[i] + (size_t) n * j];
      for (int i = 0; i < nt; i++) yt[i] = y[rowT[i]];
      glm_fit(XT, yt, nt, q, coef, mu, &f); for (int i = 0; i < nt; i++) res[i] = (yt[i] - mu[i]) / sqrt(mu[i] * (1 - mu[i]));
      for (int j = 0; j < p; j++) vs[j] = j;
      if (p > 5) {                                    /* the five columns with the largest distance correlation with the residuals */
        order_rank(res, nt, ory, rky, tmp); row_means(res, ory, nt, ay);
        for (int j = 0; j < p; j++) {
          for (int i = 0; i < nt; i++) col[i] = Z[rowT[i] + (size_t) n * j]; order_rank(col, nt, oo, rk, tmp); row_means(col, oo, nt, am);
          double vx = dcov2(col, am, col, am, rk, oo, nt, T), cv = dcov2(col, am, res, ay, rky, oo, nt, T); key[j] = vx > 1e-300 ? -cv / sqrt(vx) : 0;
        }
        for (int i = 1; i < p; i++) { int v = vs[i], j = i - 1; while (j >= 0 && key[vs[j]] > key[v]) { vs[j + 1] = vs[j]; j--; } vs[j + 1] = v; }
      }
      for (int j = 0; j < sel; j++) { for (int i = 0; i < nt; i++) zt[j + i * sel] = Z[rowT[i] + (size_t) n * vs[j]]; for (int i = 0; i < ne; i++) ze[j + i * sel] = Z[rowE[i] + (size_t) n * vs[j]]; }
      if (!exact) for (int j = 0; j < sel; j++) { for (int i = 0; i < nt; i++) { tmp[i] = zt[j + i * sel]; so[i + (size_t) nt * j] = i; } rsort_with_index(tmp, so + (size_t) nt * j, nt); }
      forest(zt, res, nt, ze, ne, sel, ntree, nodes, &t, xb, yb, in, idx, pt, pe, so, sb, cnt, pos, where, leaf, exact);
      for (int i = 0; i < nt; i++) { rt[i] = fround(pt[i], 10); ur[i] = rt[i]; } int nu = distinct(ur, nt), G = 1;
      for (int i = 0; i < ne; i++) { double e = 0; for (int j = 0; j < q; j++) e += X[rowE[i] + (size_t) n * j] * coef[j]; ytest[i] = linkinv(e); }
      if (nu == 1) memset(grp, 0, sizeof(int) * ne);
      else {
        int K = imin2(Kmax, nu); for (int i = 0; i < nt; i++) { dT[i] = mu[i] - yt[i]; vT[i] = mu[i] * (1 - mu[i]); }
        for (int g = 1; g <= K; g++) {
          double by = 1.0 / g; for (int j = 0; j <= g; j++) { double u = j * by; brk[j] = quant(ur, nu, u > 1 ? 1 : u); sd[j] = sv[j] = 0; }
          for (int i = 0; i < nt; i++) { int k = bin(rt[i], brk, g + 1); if (k >= 0) { sd[k] += dT[i]; sv[k] += vT[i]; } }
          double h = 0; for (int j = 0; j < g; j++) h += sd[j] * sd[j] / sv[j]; chi[g] = ISNAN(h) ? chi[g - 1] : h;
        }
        int Ks = 2; double top = -INFINITY; for (int g = 2; g <= K; g++) if (chi[g] - chi[g - 1] > top) { top = chi[g] - chi[g - 1]; Ks = g; }
        double by = 1.0 / Ks; brk[0] = -INFINITY; for (int j = 0; j <= Ks; j++) { double u = j * by; brk[j + 1] = quant(ur, nu, u > 1 ? 1 : u); } brk[Ks + 2] = INFINITY; int B = Ks + 2;
        memset(freq, 0, sizeof(int) * (B + 1)); for (int i = 0; i < ne; i++) { grp[i] = bin(pe[i], brk, B + 1); freq[grp[i]]++; }
        G = 0; for (int j = 0; j < B; j++) if (freq[j]) { map[j] = G; freq[G++] = freq[j]; } for (int i = 0; i < ne; i++) grp[i] = map[grp[i]];
        for (;;) {                                    /* the smallest group joins the second smallest until all have nmin rows */
          int a = 0; for (int j = 1; j < G; j++) if (freq[j] < freq[a]) a = j; if (freq[a] >= nmin || G == 1) break;
          int d = -1; for (int j = 0; j < G; j++) if (j != a && (d < 0 || freq[j] < freq[d])) d = j;
          int keep = imin2(a, d), gone = imax2(a, d); freq[keep] += freq[gone]; for (int j = gone; j + 1 < G; j++) freq[j] = freq[j + 1]; G--;
          for (int i = 0; i < ne; i++) { if (grp[i] == gone) grp[i] = keep; else if (grp[i] > gone) grp[i]--; }
        }
      }
      for (int j = 0; j < G; j++) sd[j] = sv[j] = 0;
      for (int i = 0; i < ne; i++) { double m1 = ytest[i]; sd[grp[i]] += m1 - y[rowE[i]]; sv[grp[i]] += m1 * (1 - m1); }
      double h = 0; for (int j = 0; j < G; j++) h += sd[j] * sd[j] / sv[j]; pv[s] = 1 - pchisq(h, G, 1, 0); acc += pv[s];
    }
    stat[b] = (double) (acc / nsplit); if (!b) { R_rsort(pv, nsplit); low = pv[0]; med = nsplit % 2 ? pv[nsplit / 2] : (pv[nsplit / 2 - 1] + pv[nsplit / 2]) / 2; }
    R_CheckUserInterrupt();
  }
  PutRNGstate(); double k = 0; for (int b = 1; b <= nsim; b++) k += stat[0] > stat[b];
  REAL(ans)[0] = nsim ? k / nsim : NA_REAL; REAL(ans)[1] = stat[0]; REAL(ans)[2] = med; REAL(ans)[3] = low; UNPROTECT(1); return ans;
}
)"
build_bagoft <- function(out) {
  out <- normalizePath(out, winslash = "/", mustWork = FALSE); f <- file.path(out, "build", paste0("bagoft", .Platform$dynlib.ext)); if (file.exists(f)) return(f)
  dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE); s <- file.path(dirname(f), "bagoft.c"); writeLines(BAGOFT_C, s)
  r <- system2(file.path(R.home("bin"), "R"), c("CMD", "SHLIB", "-o", shQuote(f), shQuote(s)), stdout = TRUE, stderr = TRUE)
  if (!file.exists(f)) stop("the C code did not compile:\n", paste(tail(r, 30), collapse = "\n")); f
}
bagoft_c <- function(y01, X, nsplits = 100L, nsim = 100L, exact = TRUE) {
  X <- as.matrix(X); storage.mode(X) <- "double"; n <- length(y01); ne <- floor(5 * sqrt(n)); nmin <- ceiling(sqrt(ne))
  r <- .Call("bagoft_c", cbind(1, X), X, as.double(y01), as.integer(c(nsplits, nsim, ne, 60, floor(ne / nmin), nmin, min(n - ne, ceiling(5 * ncol(X))))), exact)
  setNames(r, c("p.value", "pmean", "pmedian", "pmin"))
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE); dyn.load(build_bagoft(if (length(args) > 1) args[2] else tempdir())); R <- NULL
  for (n in c(60, 100, 200, 400)) for (p in c(1, 3, 5, 8)) for (kind in c("normal", "mixed")) {
    set.seed(n + p); X <- matrix(rnorm(n * p), n); if (kind == "mixed" && p > 1) { X[, 1] <- rbinom(n, 1, .4); X[, 2] <- rpois(n, 3) }
    y <- rbinom(n, 1, plogis(X[, 1] - .3)); d <- data.frame(y = y, X); g <- glm(y ~ ., binomial, d)
    set.seed(9); t0 <- proc.time()[[3]]; a <- suppressWarnings(ebrahim.gof::bagoft.fast(g, nsplits = 20, nsim = 10)); t1 <- proc.time()[[3]]; set.seed(9); b <- bagoft_c(y, X, 20, 10); t2 <- proc.time()[[3]]; set.seed(9); z <- bagoft_c(y, X, 20, 10, FALSE); t3 <- proc.time()[[3]]
    R <- rbind(R, data.frame(n = n, p = p, kind = kind, package = a$pmean, exact = b[["pmean"]], fast = z[["pmean"]], p_package = a$p.value, p_exact = b[["p.value"]], p_fast = z[["p.value"]], s_package = t1 - t0, s_exact = t2 - t1, s_fast = t3 - t2))
  }
  options(width = 220); R$same <- abs(R$package - R$exact) < 1e-9; print(R, digits = 4); cat("equal statistics:", sum(R$same), "of", nrow(R), "\n")
}
