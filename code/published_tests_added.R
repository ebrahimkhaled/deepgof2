# published_tests_added.R -- five more published tests on every binary data set of the paper.
#
#   Stute-Zhu  Stute and Zhu (2002, Scand J Stat 29:535): cumulative sums of the residuals along the fitted linear predictor, sum
#              of their squares. As in Liu et al. (2024, Stat Comput 34:175) the p-value comes from the model-based bootstrap with
#              refits. p_sz raw residuals, p_szp Pearson residuals. The 1,000 refits use the random numbers of the projection test
#              (projection_pearson.R).
#   SPARK      Liu, Yang and Xu (2026, arXiv:2609.37705): the model is fitted on one part of the data, the residuals of the other
#              part enter a U-statistic with a Gaussian kernel of the covariates, centred with the first part; wild bootstrap with
#              500 sets of signs. p_spark one split with 85% for the fit, as in their study of binary responses; p_spark4 four
#              folds, each tested once; p_spark2 two halves; folds are joined by the Cauchy combination. Covariates standardized,
#              bandwidth: mean distance between two rows of the first part. design_spark.R repeats their own simulation.
#   GiViTI     Nattino, Finazzi and Bertolini (2016, Stat Med 35:709): polynomial of the logit of the fitted probability, degree 2
#              to 4 by forward selection; givitiR::givitiCalibrationTest with devel = "internal" (p_giviti).
#   McCullagh  McCullagh (1985, Int Stat Rev 53:61): Pearson's statistic, standardized by its conditional mean and variance given the
#              fitted coefficients, upper tail of the normal distribution. p_mccg on the covariate patterns (the classical form), p_mcc
#              on single rows; both are equal if no pattern occurs twice. Code of the package ebrahim.gof.
#   BAGofT     Zhang, Ding and Yang (2023, JASA 118:1115) with the defaults of its package: 100 splits, 5 sqrt(n) rows for testing,
#              forests of 60 trees, 100 simulated responses, p-value of the mean split p-value (p_bagoft). The code is bagoft_c.R,
#              a version in C that gives the p-values of the package for the same seed and also works with one covariate.
#
# Usage: Rscript published_tests_added.R <pool> what=quick|bagoft lists=<folder> out=<folder> [first=N] [from=M] [workers=4]
#        Rscript published_tests_added.R test        compares the compiled code with plain R code
#        Rscript published_tests_added.R <pool> what=same lists= out= first=N      BAGofT in C against bagoft.fast with 10 splits and 10 responses
#        Rscript published_tests_added.R <pool> what=save lists=<folder> file=<name.rds>      the data sets themselves (y, X, seed)
#   pool   p2, p3, p5, PE (evaluation), RS (textbook data with the observed responses), L1, L2 (known misfits),
#          EX (designs of other authors, other_designs.R)
#   lists  holds ids_<pool>.csv (column i) for p2, p3, p5, PE and RS, and TASKS_L1.csv, TASKS_L2.csv and sets_known.rds
#   first  only the first N data sets. Their order is random (p2, p3, p5, PE) or goes round the cells (L1, L2, EX), so that the
#          first N are a fair sample and N can grow later. from=M leaves out those before M (one pool on two machines)
# Every data set is made again from its seed. Columns fp_y and fp_x prove that it is the stored one. A finished file is skipped.

B_REFIT <- 1000L; B_WILD <- 500L
here <- function() { a <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) else getwd() }
if (!nzchar(Sys.getenv("GOF_CODE"))) Sys.setenv(GOF_CODE = here())
HOME_M <- Sys.getenv("GOF_CODE")

MORE_C <- r"(
#pragma GCC optimize("O3", "no-math-errno", "no-trapping-math")
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Utils.h>
#include <math.h>
#include <string.h>

static double predictor(const double *X, const double *b, const double *y, int n, int q, double *e) {
  double ll = 0;
  for (int i = 0; i < n; i++) e[i] = 0;
  for (int k = 0; k < q; k++) { double v = b[k]; const double *x = X + (size_t) n * k; for (int i = 0; i < n; i++) e[i] += v * x[i]; }
  for (int i = 0; i < n; i++) ll += y[i] * e[i] - (e[i] > 0 ? e[i] + log1p(exp(-e[i])) : log1p(exp(e[i])));
  return ll;
}
static int cholesky(double *H, double *g, int q) {
  for (int j = 0; j < q; j++) {
    double d = H[j + q * j]; for (int k = 0; k < j; k++) d -= H[j + q * k] * H[j + q * k];
    if (!(d > 1e-14)) return 0;
    d = sqrt(d); H[j + q * j] = d;
    for (int i = j + 1; i < q; i++) { double s = H[i + q * j]; for (int k = 0; k < j; k++) s -= H[i + q * k] * H[j + q * k]; H[i + q * j] = s / d; }
  }
  for (int i = 0; i < q; i++) { double s = g[i]; for (int k = 0; k < i; k++) s -= H[i + q * k] * g[k]; g[i] = s / H[i + q * i]; }
  for (int i = q - 1; i >= 0; i--) { double s = g[i]; for (int k = i + 1; k < q; k++) s -= H[k + q * i] * g[k]; g[i] = s / H[i + q * i]; }
  return 1;
}
/* logistic fit by Newton's method with step halving; b: start and result, e: linear predictor of the result */
static void fit(const double *X, const double *y, int n, int q, double *b, double *e, double *w) {
  double *nb = w, *g = nb + q, *H = g + q, *ne = H + q * q, *r = ne + n, *v = r + n, *u = v + n; double ll = predictor(X, b, y, n, q, e);
  for (int it = 0; it < 60; it++) {
    for (int i = 0; i < n; i++) { double p = 1 / (1 + exp(-e[i])); r[i] = y[i] - p; v[i] = p * (1 - p); }
    for (int k = 0; k < q; k++) {
      const double *x = X + (size_t) n * k; double a = 0; for (int i = 0; i < n; i++) { a += x[i] * r[i]; u[i] = x[i] * v[i]; } g[k] = a;
      for (int l = 0; l <= k; l++) { const double *z = X + (size_t) n * l; double c = 0; for (int i = 0; i < n; i++) c += u[i] * z[i]; H[k + q * l] = H[l + q * k] = c; }
    }
    if (!cholesky(H, g, q)) break;
    double h = 1, nl = 0; int ok = 0;
    for (int hh = 0; hh < 30; hh++, h /= 2) { for (int k = 0; k < q; k++) nb[k] = b[k] + h * g[k]; nl = predictor(X, nb, y, n, q, ne); if (nl >= ll - 1e-12 * fabs(ll)) { ok = 1; break; } }
    if (!ok) break;
    memcpy(b, nb, 8 * q); memcpy(e, ne, 8 * n); double d = nl - ll; ll = nl; if (d < 1e-10) break;
  }
}
#define WORK(n, q) ((size_t) 2 * (q) + (size_t) (q) * (q) + (size_t) 4 * (n))

/* Stute and Zhu: for every column of Y the refit, then the sum over the rows l of {sum of the residuals with eta_i <= eta_l}^2,
   divided by n^2; first column raw residuals, second column Pearson residuals */
SEXP sz_refits(SEXP X_, SEXP b0_, SEXP Y_) {
  int n = nrows(X_), q = ncols(X_), m = ncols(Y_); const double *X = REAL(X_);
  SEXP T_ = PROTECT(allocMatrix(REALSXP, m, 2)); double *T = REAL(T_);
  double *b = (double *) R_alloc(q, 8), *e = (double *) R_alloc(n, 8), *s = (double *) R_alloc(n, 8), *w = (double *) R_alloc(WORK(n, q), 8); int *o = (int *) R_alloc(n, sizeof(int));
  for (int c = 0; c < m; c++) {
    const double *y = REAL(Y_) + (size_t) n * c; memcpy(b, REAL(b0_), 8 * q); fit(X, y, n, q, b, e, w);
    for (int i = 0; i < n; i++) { s[i] = e[i]; o[i] = i; }
    rsort_with_index(s, o, n);
    double a0 = 0, a1 = 0, t0 = 0, t1 = 0;
    for (int i = 0; i < n; ) {
      int j = i; double tol = 1e-9 * (1 + fabs(s[i]));                         /* rows with the same predictor enter together */
      while (j < n && s[j] - s[i] <= tol) { double z = e[o[j]]; a0 += y[o[j]] - 1 / (1 + exp(-z)); a1 += y[o[j]] > 0.5 ? exp(-z / 2) : -exp(z / 2); j++; }
      t0 += (j - i) * a0 * a0; t1 += (j - i) * a1 * a1; i = j;
    }
    T[c] = t0 / n / n; T[c + m] = t1 / n / n;
  }
  UNPROTECT(1); return T_;
}

/* SPARK for one split: Z standardized covariates (n x p), X model matrix (n x q), test[i] = 1 for the rows that are tested,
   S = signs (number of tested rows x B). Returns the statistic, the bandwidth and the number of bootstrap values above it. */
SEXP spark_split(SEXP X_, SEXP Z_, SEXP y_, SEXP test_, SEXP b0_, SEXP S_) {
  int n = nrows(X_), q = ncols(X_), p = ncols(Z_), B = ncols(S_), n2 = nrows(S_), n1 = n - n2; const double *X = REAL(X_), *Z = REAL(Z_), *y = REAL(y_), *S = REAL(S_); const int *test = INTEGER(test_);
  double *X1 = (double *) R_alloc((size_t) n1 * q, 8), *y1 = (double *) R_alloc(n1, 8), *b = (double *) R_alloc(q, 8), *e = (double *) R_alloc(n1, 8), *w = (double *) R_alloc(WORK(n1, q), 8);
  int *i1 = (int *) R_alloc(n1, sizeof(int)), *i2 = (int *) R_alloc(n2, sizeof(int)); int a = 0, c = 0;
  for (int i = 0; i < n; i++) if (test[i]) i2[c++] = i; else i1[a++] = i;
  for (int k = 0; k < q; k++) for (int i = 0; i < n1; i++) X1[i + (size_t) n1 * k] = X[i1[i] + (size_t) n * k];
  for (int i = 0; i < n1; i++) y1[i] = y[i1[i]];
  memcpy(b, REAL(b0_), 8 * q); fit(X1, y1, n1, q, b, e, w);
  double *r = (double *) R_alloc(n2, 8), *M = (double *) R_alloc((size_t) n2 * n2, 8), *h = (double *) R_alloc(n2, 8), *V = (double *) R_alloc((size_t) n * p, 8);
  for (int i = 0; i < n; i++) for (int k = 0; k < p; k++) V[k + (size_t) p * i] = Z[i + (size_t) n * k];                /* rows side by side */
  for (int i = 0; i < n2; i++) { double s = 0; for (int k = 0; k < q; k++) s += X[i2[i] + (size_t) n * k] * b[k]; r[i] = y[i2[i]] - 1 / (1 + exp(-s)); }
  #define DIST2(i, j) ({ const double *u_ = V + (size_t) p * (i), *v_ = V + (size_t) p * (j); double d_ = 0; for (int k = 0; k < p; k++) { double z_ = u_[k] - v_[k]; d_ += z_ * z_; } d_; })
  double *D = (double *) R_alloc((size_t) n1 * (n1 - 1) / 2, 8), m = 0, g = 0; size_t t = 0, nn = (size_t) n1 * (n1 - 1) / 2;
  for (int j = 1; j < n1; j++) for (int i = 0; i < j; i++) { double d = DIST2(i1[i], i1[j]); D[t++] = d; m += sqrt(d); }
  m /= nn; double f = -0.5 / (m * m); for (t = 0; t < nn; t++) g += exp(f * D[t]); g /= nn;
  for (int i = 0; i < n2; i++) { double s = 0; for (int l = 0; l < n1; l++) s += exp(f * DIST2(i2[i], i1[l])); h[i] = s / n1; }
  for (int j = 0; j < n2; j++) { M[j + (size_t) n2 * j] = 0; for (int i = 0; i < j; i++) { double u = r[i] * r[j] * (exp(f * DIST2(i2[i], i2[j])) - h[i] - h[j] + g); M[i + (size_t) n2 * j] = M[j + (size_t) n2 * i] = u; } }
  double T = 0; for (int j = 0; j < n2; j++) for (int i = 0; i < j; i++) T += M[i + (size_t) n2 * j];
  int above = 0;
  for (int k = 0; k < B; k++) { const double *s = S + (size_t) n2 * k; double v = 0; for (int j = 1; j < n2; j++) { const double *x = M + (size_t) n2 * j; double z = 0; for (int i = 0; i < j; i++) z += x[i] * s[i]; v += z * s[j]; } above += v > T; }
  SEXP R = PROTECT(allocVector(REALSXP, 3)); REAL(R)[0] = 2 * T / n2 / (n2 - 1); REAL(R)[1] = m; REAL(R)[2] = above; UNPROTECT(1); return R;
}
)"
build <- function(out) {
  out <- normalizePath(out, winslash = "/", mustWork = FALSE); f <- file.path(out, "build", paste0("published2", .Platform$dynlib.ext)); if (file.exists(f)) return(f)
  dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE); s <- file.path(dirname(f), "published2.c"); writeLines(MORE_C, s)
  system2(file.path(R.home("bin"), "R"), c("CMD", "SHLIB", "-o", shQuote(f), shQuote(s)), stdout = FALSE, stderr = FALSE)
  if (!file.exists(f)) stop("the C code did not compile"); f
}

## ---------------------------------------------------------------- the tests: y01 the response, X the covariates, b the coefficients of the fit
stute_zhu <- function(y01, X, b, B = B_REFIT) {
  X1 <- cbind(1, X); storage.mode(X1) <- "double"; n <- length(y01); mu <- plogis(drop(X1 %*% b))
  Y <- cbind(as.double(y01), matrix(as.double(runif(n * B) < mu), n, B)); T <- .Call("sz_refits", X1, as.double(b), Y)
  p <- function(v) (1 + sum(v[-1] >= v[1] - 1e-10)) / (B + 1); list(p = c(raw = p(T[, 1]), pearson = p(T[, 2])), T = T, Y = Y)
}
standardize <- function(X) { X <- as.matrix(X); storage.mode(X) <- "double"; s <- apply(X, 2, sd); s[!(s > 0)] <- 1; sweep(sweep(X, 2, colMeans(X)), 2, s, "/") }
cauchy <- function(p) 0.5 - atan(mean(tan((0.5 - p) * pi))) / pi
spark <- function(y01, X, b, B = B_WILD) {
  X1 <- cbind(1, X); storage.mode(X1) <- "double"; Z <- standardize(X); n <- length(y01); y <- as.double(y01)
  one <- function(test) { n2 <- sum(test); .Call("spark_split", X1, Z, y, as.integer(test), as.double(b), matrix(sample(c(-1, 1), n2 * B, TRUE), n2, B))[3] }
  perm <- sample(n); folds <- function(k) vapply(split(perm, rep(seq_len(k), length.out = n)), function(i) one(seq_len(n) %in% i), 0)
  c(spark = (1 + one(seq_len(n) %in% sample(n, round(0.15 * n)))) / (B + 1), spark4 = cauchy((folds(4) + 0.5) / (B + 1)), spark2 = cauchy((folds(2) + 0.5) / (B + 1)))
}
giviti <- function(y01, X, b) {
  e <- pmin(pmax(plogis(drop(cbind(1, X) %*% b)), 1e-6), 1 - 1e-6)
  suppressWarnings(givitiR::givitiCalibrationTest(o = as.numeric(y01), e = e, devel = "internal")$p.value)
}
mccullagh <- function(y01, X, b) {
  g <- list(y = as.numeric(y01), ph = pmin(pmax(plogis(drop(cbind(1, X) %*% b)), 1e-6), 1 - 1e-6), X = cbind(1, X))
  c(ebrahim.gof:::gof_mccullagh_grouped(g)$p_value, ebrahim.gof:::gof_mccullagh(g)$p_value)
}
bagoft <- function(y01, X) bagoft_c(y01, X, exact = FALSE)[["p.value"]]
bagoft_r <- function(y01, X, ...) {
  d <- data.frame(y = y01, X); names(d)[-1] <- paste0("x", seq_len(ncol(d) - 1L)); g <- suppressWarnings(glm(y ~ ., family = binomial, data = d))
  suppressWarnings(ebrahim.gof::bagoft.fast(g, ...))
}

## ---------------------------------------------------------------- data sets and lists
some_of <- function(file, names) { for (e in parse(file)) if (is.call(e) && identical(e[[1]], as.name("<-")) && is.name(e[[2]]) && as.character(e[[2]]) %in% names) eval(e, globalenv()) }
make_set <- function(pool, i) {
  if (pool %in% c("L1", "L2")) {
    tk <- as.list(TASKS_L[match(i, TASKS_L$i), ]); S <- SETS_L[[tk$set]]; idx <- rows_l(S, tk)$idx
    return(list(y = S$y[idx], X = unname(as.matrix(design_l(S, pool)[idx, , drop = FALSE])), ds = tk$dseed))
  }
  if (pool == "EX") { d <- ext_set(as.list(CELLS[CELLS$cell == i %/% 10000, ]), BASE + i); return(list(y = d$y, X = as.matrix(d$X), ds = BASE + i)) }
  set_of[[kind_of(pool)]](pool, i)
}
list_of <- function(pool, lists) {                               # data sets in the order in which they are run, with their n
  if (pool %in% c("L1", "L2")) { t <- read.csv(file.path(lists, paste0("TASKS_", pool, ".csv")), stringsAsFactors = FALSE); t <- t[t$slow == 1, ]; return(t[order(t$rep, t$cell), c("i", "n")]) }
  if (pool == "EX") { C <- ext_cells(); C <- C[C$K == 2, ]; t <- do.call(rbind, lapply(seq_len(nrow(C)), function(r) data.frame(i = 10000L * C$cell[r] + seq_len(C$sets[r]), n = C$n[r], r = seq_len(C$sets[r])))); return(t[order(t$r, t$i), c("i", "n")]) }
  t <- read.csv(file.path(lists, paste0("ids_", pool, ".csv"))); t <- t[order(t$i), , drop = FALSE]; t <- t[!duplicated(t$i), , drop = FALSE]; if (!"n" %in% names(t)) t$n <- 0
  set.seed(1, "Mersenne-Twister", "Inversion", "Rejection"); t[sample.int(nrow(t)), c("i", "n")]
}
start_external <- function(code) { source(file.path(code, "known_misfit_simulate.R")); source(file.path(code, "design_hosmer1997.R")); some_of(file.path(code, "other_designs.R"), c("ext_cells", "gen_liu", "J_LINE", "ext_set", "BASE", "NMIS", "NNUL")) }
start_published2 <- function(code, pool, dll, lists, what) {
  Sys.setenv(GOF_CODE = code, OMP_NUM_THREADS = "1"); source(file.path(code, "projection_pearson.R"))
  if (pool %in% c("L1", "L2", "EX")) { source(file.path(code, "engine.R")); start_external(code); CELLS <<- ext_cells(); dyn.load(dll); invisible(try(tools::psnice(value = 15), silent = TRUE)) }
  else start_worker(code, pool, dll)
  if (pool %in% c("L1", "L2")) { SETS_L <<- readRDS(file.path(lists, "sets_known.rds")); TASKS_L <<- read.csv(file.path(lists, paste0("TASKS_", pool, ".csv")), stringsAsFactors = FALSE) }
  source(file.path(code, "published_tests_added.R")); if (what != "quick") { source(file.path(code, "bagoft_c.R")); dyn.load(build_bagoft(dirname(dirname(dll)))) }
  for (p in switch(what, quick = c("givitiR", "ebrahim.gof"), same = c("ebrahim.gof", "randomForest", "dcov"))) if (!requireNamespace(p, quietly = TRUE)) stop("package ", p, " could not be loaded")
  NULL
}
one_published2 <- function(pool, i, what) {
  now <- function() proc.time()[["elapsed"]]; t0 <- now(); d <- make_set(pool, i); y01 <- d$y - 1L; f <- fit_cum(onehot(d$y, 2L), d$X); ok <- isTRUE(f$ok); why <- ""
  try1 <- function(e, k) tryCatch(e, error = function(err) { why <<- paste(why, gsub("[,\"\r\n]+", " ", conditionMessage(err))); rep(NA_real_, k) })
  r <- data.frame(file = sprintf("d%08d.bin", i), i = i, n = length(d$y), p = ncol(d$X), fp_y = sum(d$y * seq_along(d$y)), fp_x = sum(d$X), fit_ok = as.integer(ok))
  if (what == "same") {
    a <- with_seed_mt(seed_rival(d$ds, 3), function() try1({ t1 <- now(); v <- bagoft_r(y01, d$X, nsplits = 10, nsim = 10); c(v$p.value, v$pmean, now() - t1) }, 3)); b <- with_seed_mt(seed_rival(d$ds, 3), function() { t1 <- now(); v <- bagoft_c(y01, d$X, 10L, 10L, FALSE); c(v[1:2], now() - t1) })
    return(cbind(r, p_package = a[1], p_c = b[[1]], m_package = a[2], m_c = b[[2]], s_package = a[3], s_c = b[[3]], why = why))
  }
  if (what == "bagoft") { r$p_bagoft <- if (ok) with_seed_mt(seed_rival(d$ds, 3), function() try1(bagoft(y01, d$X), 1)) else NA; r$why <- why; r$sec <- round(now() - t0, 1); return(r) }
  z <- c(sz = NA, szp = NA, spark = NA, spark4 = NA, spark2 = NA, giviti = NA, mccg = NA, mcc = NA); s <- c(sz = NA, spark = NA, giviti = NA, mcc = NA)
  if (ok) {
    b <- c(-f$psi[1], f$psi[-1]); t1 <- now()
    z[1:2] <- with_seed_mt(seed_rival(d$ds, 1), function() try1(stute_zhu(y01, d$X, b)$p, 2)); s[[1]] <- now() - t1; t1 <- now()
    z[3:5] <- with_seed_mt(seed_rival(d$ds, 0), function() try1(spark(y01, d$X, b), 3)); s[[2]] <- now() - t1; t1 <- now()
    z[6] <- try1(giviti(y01, d$X, b), 1); s[[3]] <- now() - t1; t1 <- now()
    z[7:8] <- try1(mccullagh(y01, d$X, b), 2); s[[4]] <- now() - t1
  }
  cbind(r, setNames(as.data.frame(as.list(z)), paste0("p_", names(z))), setNames(as.data.frame(as.list(round(s, 3))), paste0("sec_", names(s))), why = why)
}

## ---------------------------------------------------------------- comparison with plain R code
check_published2 <- function(dll) {
  dyn.load(dll); set.seed(1); worst <- c(sz_raw = 0, sz_pearson = 0, spark = 0, bandwidth = 0, above = 0)
  for (r in 1:12) {
    n <- c(60, 150, 300)[r %% 3 + 1]; p <- c(1, 2, 5, 9)[r %% 4 + 1]; X <- matrix(round(rnorm(n * p), if (r > 6) 1 else 8), n); y <- rbinom(n, 1, plogis(.3 + X[, 1] - .5 * X[, p]))
    ctl <- list(epsilon = 1e-14, maxit = 100); g <- glm(y ~ X, family = binomial, control = ctl); z <- stute_zhu(y, X, coef(g), 25)
    for (k in 1:26) {
      f <- suppressWarnings(glm.fit(cbind(1, X), z$Y[, k], family = binomial(), control = ctl)); q <- f$fitted.values; if (min(q, 1 - q) < 1e-8) next
      eta <- f$linear.predictors; e <- z$Y[, k] - q; a <- e / sqrt(q * (1 - q)); T <- function(u) sum(vapply(eta, function(v) sum(u[eta <= v + 1e-9])^2, 0)) / n^2
      worst["sz_raw"] <- max(worst["sz_raw"], abs(z$T[k, 1] / T(e) - 1)); worst["sz_pearson"] <- max(worst["sz_pearson"], abs(z$T[k, 2] / T(a) - 1))
    }
    test <- seq_len(n) %in% sample(n, round(.25 * n)); n2 <- sum(test); n1 <- n - n2; S <- matrix(sample(c(-1, 1), n2 * 200, TRUE), n2); Z <- standardize(X)
    got <- .Call("spark_split", cbind(1, X) + 0, Z, as.double(y), as.integer(test), as.double(coef(g)), S)
    f <- suppressWarnings(glm.fit(cbind(1, X)[!test, , drop = FALSE], y[!test], family = binomial(), control = ctl)); e <- y[test] - plogis(drop(cbind(1, X)[test, , drop = FALSE] %*% f$coefficients))
    D <- as.matrix(dist(Z)); m <- mean(D[!test, !test][upper.tri(diag(n1))]); K <- exp(-D^2 / (2 * m^2)); K11 <- K[!test, !test]; diag(K11) <- 0; h <- rowMeans(K[test, !test, drop = FALSE])
    U <- K[test, test] - outer(h, h, "+") + sum(K11) / (n1 * (n1 - 1)); M <- outer(e, e) * U; diag(M) <- 0; T0 <- sum(M) / (n2 * (n2 - 1)); Tb <- colSums(S * (M %*% S)) / (n2 * (n2 - 1))
    if (max(abs(f$coefficients)) < 12) { worst["spark"] <- max(worst["spark"], abs(got[1] - T0) / mean(abs(Tb))); worst["above"] <- max(worst["above"], abs(got[3] - sum(Tb > T0))) }
    worst["bandwidth"] <- max(worst["bandwidth"], abs(got[2] / m - 1))
  }
  print(signif(worst, 3)); stopifnot(worst[1:4] < 1e-6, worst["above"] <= 0); cat("the compiled code agrees with plain R code\n")
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE); pool <- args[1]; kv <- strsplit(args[-1], "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1))
  opt <- function(k, def) if (k %in% names(A)) A[[k]] else def
  if (pool == "test") { check_published2(build(opt("out", tempdir()))); quit("no") }
  out <- opt("out", "published2"); what <- opt("what", "quick"); lists <- opt("lists", "."); dll <- normalizePath(build(out), winslash = "/"); dir <- file.path(out, what, pool); dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  if (pool == "EX") start_external(HOME_M)
  if (what == "save") {
    source(file.path(HOME_M, "projection_pearson.R")); start_published2(HOME_M, pool, dll, lists, "quick"); L <- list_of(pool, lists)
    S <- lapply(sort(L$i), function(i) { d <- make_set(pool, i); list(i = i, y = as.integer(d$y), X = unname(as.matrix(d$X)), ds = d$ds) }); saveRDS(S, opt("file", paste0(pool, "_sets.rds")), compress = "xz"); cat(length(S), "data sets saved\n"); quit("no")
  }
  if (what != "quick") { source(file.path(HOME_M, "bagoft_c.R")); build_bagoft(out) }
  L <- list_of(pool, lists); at <- seq_len(nrow(L)); at <- at[at >= as.numeric(opt("from", "1")) & at <= as.numeric(opt("first", "Inf"))]; L <- L[at, , drop = FALSE]; size <- if (what == "bagoft") 1L else 25L; block <- (at - 1L) %/% size          # the number of a file belongs to the whole list, also with from=
  ch <- split(L$i, block); cost <- vapply(split(L$n, block), sum, 0); f <- file.path(dir, sprintf(if (what == "bagoft") "b%05d.csv" else "c%05d.csv", as.integer(names(ch)))); todo <- which(!file.exists(f)); todo <- todo[order(-cost[todo])]; ch <- ch[todo]; f <- f[todo]
  cat(format(Sys.time()), pool, what, nrow(L), "data sets,", length(ch), "blocks to do\n"); if (!length(ch)) quit("no")
  cl <- parallel::makeCluster(as.integer(opt("workers", "4")), outfile = file.path(dir, "workers.log")); t0 <- Sys.time()
  invisible(parallel::clusterCall(cl, function(code, pool, dll, lists, what) { source(file.path(code, "published_tests_added.R")); start_published2(code, pool, dll, lists, what) }, HOME_M, pool, dll, normalizePath(lists, winslash = "/"), what))
  st <- parallel::parLapplyLB(cl, seq_along(ch), function(k, ch, files, pool, what) {
    r <- do.call(rbind, lapply(ch[[k]], function(i) tryCatch(one_published2(pool, i, what), error = function(e) { cat(pool, i, conditionMessage(e), "\n"); NULL })))
    if (NROW(r) < length(ch[[k]])) return("incomplete")
    write.csv(r, paste0(files[k], ".part"), row.names = FALSE); file.rename(paste0(files[k], ".part"), files[k]); "ok" }, ch = ch, files = f, pool = pool, what = what, chunk.size = 1)
  parallel::stopCluster(cl); print(table(unlist(st))); print(Sys.time() - t0); if (any(unlist(st) != "ok")) quit("no", status = 1)
}
