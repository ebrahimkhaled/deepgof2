# other_designs.R -- the pretrained test and published tests on simulation designs of other authors (online appendix).
#
# Usage: Rscript other_designs.R <mode> [workers=8] [out=data/external] [upto=N]
#   cells   print the table of the cells
#   check   fast published tests on the binary designs, for a comparison with the printed rates (1,000 sets a cell) -> <out>/check
#   same    the two published tests with a faster inner function against the functions of their packages (p-values)
#   run     the study -> <out>/rows, one csv per chunk of data sets; upto=N takes the first N sets of every cell (dry run)
#   pearson the projection test with Pearson residuals on the same binary data sets -> <out>/pearson
# With eight workers "run" took 46 minutes and "pearson" 12.
# A finished chunk is skipped on a restart. The report is other_designs.py.
# Needs R_LIBS with deepgof, globaltest, rms (Hmisc 5.2-5), generalhoslem and ebrahim.gof.
#
# Designs, all with 100 to 800 observations:
#   H97   binary. Hosmer, Hosmer, le Cessie and Lemeshow (1997, Stat Med 16:965-980) as run again by Hosmer and Hjort (2002,
#         Stat Med 21:2723-2738): omitted square, omitted product of a continuous and a binary covariate, wrong link.
#         In 1997 the binary covariate was missing from the fitted model too and no test had more than 11.2% power;
#         in 2002 it is in the fitted model, and this version is used. Generator: design_hosmer1997.R.
#   L24   binary. Liu, Li, Chen, Haerdle and Liang (2024, Stat Comput 34:175), settings 1 to 4. Their text gives the third
#         covariate of setting 2 a t distribution with 4 df. With it the Hosmer-Lemeshow test rejects two to four times as
#         often as in their Figure 2. With a chi-square distribution with 4 df, which this design has in Canary et al. (2015,
#         setting 10), the rates of all tests are reproduced (mode "check"), so this version is used.
#   FH13  proportional odds. Fagerland and Hosmer (2013, Stat Med 32:2235-2249), x ~ N(5, 3). Generator: design_fagerland2013.R.
# Left out: the product of two binary covariates in FH13 (their eq. 19), whose printed rates we could not reproduce,
# and Fagerland and Hosmer (2016), who have no proportional-odds design.
#
# Projection test: projection.gof of the package ebrahim.gof uses the raw residuals y - p. The rates in Figures 5 to 8 of
# Liu et al. come from Pearson residuals, (y - p) / sqrt(p (1 - p)), which their text also names; this version is run as well.
#
# Choice of the cells, made from printed rates of published tests only, before any p-value of the pretrained test:
#   H97   the cells in which the best test of Hosmer and Hjort (Table IV) rejects 20% to 90%
#   L24   for every setting and n, the value of C on their grid 0, 0.1, ..., 1 at which the power of their projection test
#         (Figures 5 to 8, read from the vector graphics) is closest to 50%
#   FH13  the settings of their Tables III, IV, VI, VII and VIII in which the best test rejects 20% to 90%, and the logarithm
#         at n = 400 and 800, where no test of the paper exceeds 11%, so that this misfit is not missing
# Sets without misfit: the same designs with the added term set to zero (logit link for the links, their null model 12 for
# the logarithm), 2,000 for every paper and n in equal parts. The critical values are computed by paper and n.
#
# Seeds: 1.84e9 + 10000 cell + i for set i of a cell (check: cells from 301 on), L'Ecuyer-CMRG reset for every set. The
# tests of other packages run inside keep_rng or with a seed of their own (published_tests.R), and an error gives NA.

ext_dir <- function() {
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) else getwd()
}
if (!nzchar(Sys.getenv("GOF_CODE"))) Sys.setenv(GOF_CODE = ext_dir())
EXT <- Sys.getenv("GOF_CODE")
source(file.path(EXT, "known_misfit_simulate.R"))             # engine, published tests, stukel_score, keep_rng, with_seed_mt
source(file.path(EXT, "design_fagerland2013.R"))          # gen_cell: designs of Fagerland and Hosmer
source(file.path(EXT, "design_hosmer1997.R"))     # make_hosmer97
BASE <- 1.84e9; NMIS <- 1000L; NNUL <- 2000L; B_PROJ <- 199L; NDRAW <- 199L
TESTS <- c("net", "proj", "gtps", "gtks", "gtli", "stukel", "lecessie", "hl", "po", "brant", "lipsitz", "hlord")

## ---------------------------------------------------------------- cells
ext_cells <- function() {
  g <- function(paper, kind, par, n) data.frame(paper = paper, kind = kind, par = par, n = n)
  mis <- rbind(
    g("H97", c("quad", "quad", "quad", "int", "int", "asym"), c(.05, .10, .20, .5, .7, NA), 100),
    g("H97", c("quad", "int", "int", "cloglog", "short"), c(.05, .3, .5, NA, NA), 500),
    g("L24", paste0("S", 1:4), c(.2, .4, .8, .2), 100), g("L24", paste0("S", 1:4), c(.1, .1, .3, .1), 500),
    g("FH13", "quad", .04, c(200, 400, 800)), g("FH13", "int", .4, c(100, 200)), g("FH13", "log", NA, c(400, 800)),
    g("FH13", "npo", .3, c(100, 200, 400)), g("FH13", "nominal", NA, 100))
  nul <- rbind(
    g("H97", rep(c("quad", "int", "logit"), 2), 0, rep(c(100, 500), each = 3)),
    g("L24", rep(paste0("S", 1:4), 2), 0, rep(c(100, 500), each = 4)),
    g("FH13", c("int", "npo"), 0, 100), g("FH13", c("quad", "int", "npo"), 0, 200),
    g("FH13", c("quad", "npo", "linear"), 0, 400), g("FH13", c("quad", "linear"), 0, 800))
  share <- function(m) NNUL %/% m + (seq_len(m) <= NNUL %% m)
  nul$sets <- ave(nul$n, nul$paper, nul$n, FUN = function(v) share(length(v)))
  d <- rbind(cbind(cell = seq_len(nrow(mis)), mis, misfit = 1L, sets = NMIS), cbind(cell = 100L + seq_len(nrow(nul)), nul[1:4], misfit = 0L, sets = nul$sets))
  d$K <- ifelse(d$paper != "FH13", 2L, ifelse(d$kind %in% c("npo", "nominal"), 3L, 4L)); d
}
## all 28 cells of Hosmer and Hjort, and a part of the grid of Liu et al.
check_cells <- function() {
  h <- expand.grid(kind = c(paste0("quad_", c(.01, .05, .1, .2, .4)), paste0("int_", c(.1, .3, .5, .7)), "probit", "cloglog", "long", "short", "asym", "logit"),
                   n = c(100, 500), stringsAsFactors = FALSE)
  h <- data.frame(paper = "H97", kind = sub("_.*", "", h$kind), par = suppressWarnings(as.numeric(sub(".*_", "", h$kind))), n = h$n)
  l <- expand.grid(kind = paste0("S", 1:4), par = c(0, .1, .2, .3, .4, .6, .8, 1), n = c(100, 500), stringsAsFactors = FALSE)
  d <- rbind(h, data.frame(paper = "L24", l)); cbind(cell = 300L + seq_len(nrow(d)), d, misfit = NA, sets = 1000L, K = 2L)
}

## ---------------------------------------------------------------- data
## linear predictors of Liu et al. (2024, section 4), with x3 of setting 2 as explained above; the fitted model has no C term
gen_liu <- function(n, setting, C) {
  x1 <- runif(n, -3, 3)
  X <- switch(setting, S1 = cbind(x1 = x1), S2 = cbind(x1 = x1, x2 = rnorm(n, 0, 1.5), x3 = rchisq(n, 4)),
              S3 = cbind(x1 = x1, x2 = rbinom(n, 1, .5)), S4 = cbind(x1 = x1, x2 = runif(n, -3, 3)))
  eta <- switch(setting, S1 = -1.963 + .982 * x1 + C * x1^2, S2 = -2 + .3 * rowSums(X) + C * x1^2,
                S3 = -1.972 + .135 * x1 + 1.117 * X[, 2] + C * x1 * X[, 2], S4 = .3 * x1 + .3 * X[, 2] + C * x1 * X[, 2])
  list(y = rbinom(n, 1, plogis(eta)) + 1L, X = X)
}
## pi(-3) of the straight line through the two fixed anchors of the quadratic family: no square
J_LINE <- local({ a <- qlogis(c(.05, .95)); b <- diff(a) / 4.5; plogis(a[1] - 1.5 * b) })
ext_set <- function(cl, seed) {
  if (cl$paper == "H97") {
    nm <- switch(cl$kind, quad = paste0("Q_J", format(if (cl$par == 0) J_LINE else cl$par, digits = 17)), int = paste0("Ib_I", cl$par),
                 logit = "N3_U3", paste0("L_", cl$kind))
    d <- make_hosmer97(nm, cl$n, seed); return(list(y = d$y + 1L, X = as.matrix(d$x)))
  }
  seed_lecuyer(seed)
  if (cl$paper == "L24") return(gen_liu(cl$n, cl$kind, cl$par))
  gen_cell(list(study = "FH13", block = switch(cl$kind, log = "logx", linear = "null", cl$kind), model = if (cl$kind == "linear") 12 else 0,
                dist = if (cl$kind == "log") "N53POS" else "N53", par1 = cl$par, n = cl$n, nc = cl$K))[c("y", "X")]
}

## ---------------------------------------------------------------- two slow tests
## Two published tests spend most of their time in one inner function. Here this function is replaced by a faster one with the
## same result, and the rest of the test is the code of the package. Mode "same" compares the p-values.
##   projection.gof   the n x n weight matrix, for two or more covariates a sum over n reference points of all angles: C code
##   gtKS             the uniform kernel, which the package fills entry by entry: one comparison of matrices
WEIGHT_C <- r"(
#pragma GCC optimize("O3", "no-math-errno", "no-trapping-math")
#include <R.h>
#include <Rinternals.h>
#include <math.h>

/* arc cosine, rational approximation of fdlibm (e_acos.c), written without branches */
static inline double arccos(double x) {
  double a = fabs(x), h = (1.0 - a) * 0.5, z = a > 0.5 ? h : x * x, s = sqrt(h);
  double p = z * (1.66666666666666657415e-01 + z * (-3.25565818622400915405e-01 + z * (2.01212532134862925881e-01 +
             z * (-4.00555345006794114027e-02 + z * (7.91534994289814532176e-04 + z * 3.47933107596021167570e-05)))));
  double q = 1.0 + z * (-2.40339491173441421878e+00 + z * (2.02094576023350569471e+00 + z * (-6.88283971605453293030e-01 + z * 7.70381505559019352791e-02)));
  double b = a > 0.5 ? s : x, t = b + b * (p / q), u = x > 0 ? 2.0 * t : M_PI - 2.0 * t;
  return a > 0.5 ? u : M_PI_2 - t;
}

SEXP proj_weight(SEXP X_, SEXP tol_) {
  int n = nrows(X_), p = ncols(X_); double *X = REAL(X_), mx = 0;
  for (int i = 0; i < n; i++) { double s = 0; for (int k = 0; k < p; k++) s += X[i + n * k] * X[i + n * k]; if (s > mx) mx = s; }
  double eps = asReal(tol_) * fmax(1.0, sqrt(mx));
  SEXP A_ = PROTECT(allocMatrix(REALSXP, n, n)); double *A = REAL(A_), *m = (double *) R_alloc(n, sizeof(double)), *c = (double *) R_alloc(n, sizeof(double));
  if (p == 1) {                                        /* one covariate: counts of the points above and below */
    for (int i = 0; i < n; i++) { int a = 0, b = 0; for (int l = 0; l < n; l++) { double d = X[i] - X[l]; a += d <= eps; b += d >= -eps; } m[i] = a; c[i] = b; }
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) A[i + n * j] = 0.5 * (fmin(m[i], m[j]) + fmin(c[i], c[j]));
    UNPROTECT(1); return A_;
  }
  double *U = (double *) R_alloc((size_t) n * p, sizeof(double)), *T = (double *) R_alloc((size_t) n * n, sizeof(double));
  int *same = (int *) R_alloc(n, sizeof(int));
  for (int i = 0; i < n * n; i++) A[i] = T[i] = 0;
  for (int l = 0; l < n; l++) {                        /* directions from point l; m = 0 for the point itself and its ties */
    int ns = 0;
    for (int i = 0; i < n; i++) {
      double s = 0; for (int k = 0; k < p; k++) { double d = X[i + n * k] - X[l + n * k]; U[i + n * k] = d; s += d * d; }
      s = sqrt(s); m[i] = s > eps; if (s <= eps) { same[ns++] = i; s = 1; }
      for (int k = 0; k < p; k++) U[i + n * k] /= s;
    }
    for (int a = 0; a < ns; a++) for (int b = 0; b < ns; b++) T[same[a] + n * same[b]] += 1;
    for (int j = 1; j < n; j++) if (m[j] > 0) {
      double *Aj = A + (size_t) n * j;
      for (int i = 0; i < j; i++) c[i] = 0;
      for (int k = 0; k < p; k++) { double w = U[j + n * k], *u = U + n * k; for (int i = 0; i < j; i++) c[i] += w * u[i]; }
      for (int i = 0; i < j; i++) { double v = c[i] > 1 ? 1 : c[i]; v = v < -1 ? -1 : v; Aj[i] += m[i] * arccos(v); }
    }
  }
  for (int j = 0; j < n; j++) for (int i = 0; i <= j; i++) A[i + n * j] = A[j + n * i] = 0.5 * n - (i == j ? 0 : A[i + n * j]) / (2 * M_PI) + 0.5 * T[i + n * j];
  UNPROTECT(1); return A_;
}
)"
build_weight <- function(out) {                    # compiled once per output folder; NULL without a compiler
  f <- file.path(out, "build", paste0("proj_weight", .Platform$dynlib.ext)); if (file.exists(f)) return(f)
  dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE); s <- file.path(dirname(f), "proj_weight.c"); writeLines(WEIGHT_C, s)
  system2(file.path(R.home("bin"), "R"), c("CMD", "SHLIB", "-o", shQuote(f), shQuote(s)), stdout = FALSE, stderr = FALSE)
  if (file.exists(f)) f else { message("no compiler: the projection test runs with the code of the package"); NULL }
}
with_inner <- function(f, pkg, ...) { environment(f) <- list2env(list(...), parent = asNamespace(pkg)); f }
uniform_kernel <- function(data, covs, quant, metric, kernel, scale) {
  stopifnot(metric == "euclidean", kernel == "uniform", scale)
  D <- as.matrix(dist(base::scale(data[, covs]))); U <- (D <= quantile(D[diag(nrow(D)) == 0], quant)) + 0
  sweep(U, 2, colSums(U), "/")
}
projection <- ebrahim.gof::projection.gof; smoothing <- with_inner(globaltest::gtKS, "globaltest", getK = uniform_kernel)
use_weight <- function(dll) if (!is.null(dll)) {
  dyn.load(dll); w <- function(X, tol = 1e-10) { X <- as.matrix(X); storage.mode(X) <- "double"; .Call("proj_weight", X, tol) }
  projection <<- with_inner(ebrahim.gof::projection.gof, "ebrahim.gof", .proj_weight = w)
}

## the projection test with Pearson residuals: same weight matrix and same bootstrap as projection.gof (the model is fitted again
## to B responses drawn from it, p = (1 + number of T* >= T) / (B + 1)), refits by Newton's method from the observed fit
newton <- function(X, y, b) {                      # fitted probabilities of the logistic model, NULL if there is no maximum
  for (it in 1:50) { p <- plogis(drop(X %*% b)); g <- crossprod(X, y - p); if (max(abs(g)) < 1e-8) return(p); b <- b + solve(crossprod(X * (p * (1 - p)), X), g) }
  NULL
}
projection_pearson <- function(y01, X, B) {
  Xi <- cbind(1, X); A <- environment(projection)$.proj_weight(X); f <- glm.fit(Xi, y01, family = binomial()); mu <- f$fitted.values
  stat <- function(y, p) { r <- (y - p) / sqrt(p * (1 - p)); sum(r * (A %*% r)) }
  Tb <- vapply(seq_len(B), function(b) { yb <- rbinom(length(mu), 1, mu); p <- tryCatch(newton(Xi, yb, f$coefficients), error = function(e) NULL); if (is.null(p)) -Inf else stat(yb, p) }, 0)
  (1 + sum(Tb >= stat(y01, mu))) / (B + 1)
}

## ---------------------------------------------------------------- one data set
## Liu et al. add the squares of the two score statistics of Stukel's columns, each computed without the other column, and
## refer the sum to chi-square with 2 df. This version is only used for the comparison with their curves.
stukel_sum <- function(y01, X, f0) {
  eta <- drop(X %*% f0$psi[-1]) - f0$psi[1]; w <- dlogis(eta); Z <- cbind(.5 * eta^2 * (eta >= 0), -.5 * eta^2 * (eta < 0))
  U <- drop(crossprod(Z, y01 - plogis(eta))); V <- colSums(qr.resid(qr(cbind(1, X) * sqrt(w)), Z * sqrt(w))^2); k <- V > 1e-12
  pchisq(sum(U[k]^2 / V[k]), sum(k), lower.tail = FALSE)
}
safe <- function(e) {
  p <- tryCatch(suppressWarnings(suppressMessages(keep_rng(e))), error = function(err) NA_real_)
  p <- suppressWarnings(as.numeric(p)[1]); if (is.finite(p)) p else NA_real_
}
ext_one <- function(cl, i, only = NULL) {
  ds <- BASE + 10000 * cl$cell + i; t0 <- now(); d <- ext_set(cl, ds); y <- d$y; X <- d$X; K <- cl$K
  P <- setNames(rep(NA_real_, length(TESTS)), paste0("p_", TESTS)); Y <- onehot(y, K); f0 <- fit_cum(Y, X); ok <- isTRUE(f0$ok)
  if (ok) {
    want <- function(t) is.null(only) || t %in% only
    v <- rivals_inline_e(y, Y, X, f0); k <- intersect(names(P), names(v)); P[k] <- v[k]
    db <- data.frame(y = if (K == 2L) y - 1L else factor(y, levels = seq_len(K), ordered = TRUE), X); fml <- as.formula(paste("y ~", rhs_of(X)), env = globalenv())
    if (want("net")) P[["p_net"]] <- safe(deepgof::deepgof(fml, data = db, nsim = NDRAW, seed = ds, penalised = FALSE, quiet = TRUE)$p.value)
    if (K == 2L) {
      P[["p_stukel"]] <- safe(stukel_score(y - 1L, X, f0)[["p"]])
      if (want("proj")) P[["p_proj"]] <- safe(with_seed_mt(seed_rival(ds, 1), function() projection(glm(fml, binomial, db), B = B_PROJ)$p.value))
      if (want("gtps")) {                           # the package evaluates the call of the model again, so both are global
        dat <<- data.frame(X, y = y == 2L); fit <<- suppressWarnings(glm(y ~ ., binomial, data = dat)); num <- colnames(X)[apply(X, 2, function(v) length(unique(v)) > 2)]
        P[["p_gtps"]] <- safe(globaltest::p.value(globaltest::gtPS(fit, covs = num))); P[["p_gtks"]] <- safe(globaltest::p.value(smoothing(fit)))
        if (ncol(X) > 1) P[["p_gtli"]] <- safe(globaltest::p.value(globaltest::gtLI(fit)))
      }
    }
  }
  if (identical(only, "none")) P <- c(P, p_stukel_sum = if (ok) safe(stukel_sum(y - 1L, X, f0)) else NA)
  data.frame(cell = cl$cell, set = i, dseed = sprintf("%.0f", ds), p = ncol(X), fp_y = sum(y * seq_along(y)), fp_x = sum(X), small = min(tabulate(y, K)),
             fit_ok = as.integer(ok), t(P), sec = round(now() - t0, 3))
}

## one set of the study again, with the projection test on Pearson residuals only
ext_pearson <- function(cl, i) {
  ds <- BASE + 10000 * cl$cell + i; d <- ext_set(cl, ds); ok <- isTRUE(fit_cum(onehot(d$y, 2L), d$X)$ok)
  data.frame(cell = cl$cell, set = i, fp_y = sum(d$y * seq_along(d$y)), fp_x = sum(d$X), p_projp = if (ok) safe(with_seed_mt(seed_rival(ds, 1), function() projection_pearson(d$y - 1L, d$X, B_PROJ))) else NA)
}

## ---------------------------------------------------------------- chunks
ext_jobs <- function(C, upto) do.call(rbind, lapply(seq_len(nrow(C)), function(r) {
  m <- min(C$sets[r], upto); size <- if (C$n[r] >= 500 && C$K[r] == 2L) 20L else 100L; a <- seq(1, m, by = size)
  data.frame(cell = C$cell[r], from = a, to = pmin(a + size - 1L, m), order = a / C$sets[r]) }))
ext_file <- function(dir, j) file.path(dir, sprintf("c%03d_%04d_%04d.csv", j$cell, j$from, j$to))
ext_chunk <- function(j, C, dir, only) {
  f <- ext_file(dir, j); if (file.exists(f)) return("skip")
  cl <- as.list(C[C$cell == j$cell, ])
  r <- do.call(rbind, lapply(j$from:j$to, function(i) tryCatch(if (identical(only, "pearson")) ext_pearson(cl, i) else ext_one(cl, i, only), error = function(e) {
    cat(format(Sys.time()), "cell", j$cell, "set", i, conditionMessage(e), "\n"); NULL })))
  write.csv(r, paste0(f, ".part"), row.names = FALSE); file.rename(paste0(f, ".part"), f)
  if (NROW(r) == j$to - j$from + 1L) "ok" else "incomplete"
}
ext_worker <- function(code, dll) {
  Sys.setenv(GOF_CODE = code, OMP_NUM_THREADS = "1"); source(file.path(code, "other_designs.R")); use_weight(dll)
  suppressMessages({ library(MASS); library(generalhoslem); library(globaltest); library(deepgof) })
  d <- data.frame(y = rep(0:1, 10), x1 = seq_len(20))
  if (!is.finite(stats::residuals(rms::lrm(y ~ x1, data = d, x = TRUE, y = TRUE), type = "gof")[["P"]])) stop("rms::lrm fails: set R_LIBS")
  invisible(tools::psnice(value = 15)); NULL
}
ext_run <- function(C, dir, workers, upto = Inf, only = NULL, dll = NULL) {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE); J <- ext_jobs(C, upto); J <- J[!file.exists(ext_file(dir, J)), ]; J <- J[order(J$order), ]
  cat(format(Sys.time()), nrow(J), "chunks to do with", workers, "workers\n"); if (!nrow(J)) return(invisible())
  cl <- parallel::makeCluster(workers, outfile = file.path(dir, "workers.log")); on.exit(parallel::stopCluster(cl)); t0 <- Sys.time()
  invisible(parallel::clusterCall(cl, ext_worker, EXT, dll))
  st <- parallel::parLapplyLB(cl, split(J, seq_len(nrow(J))), function(j, C, dir, only) ext_chunk(j, C, dir, only), C = C, dir = dir, only = only, chunk.size = 1)
  print(table(unlist(st))); print(Sys.time() - t0)
}

## ---------------------------------------------------------------- main
if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE); kv <- grepl("=", args); A <- strsplit(args[kv], "=", fixed = TRUE); A <- setNames(vapply(A, `[`, "", 2), vapply(A, `[`, "", 1))
  opt <- function(k, d) if (k %in% names(A)) A[[k]] else d
  mode <- args[!kv][1]; out <- opt("out", "data/external"); W <- as.integer(opt("workers", "8")); upto <- as.numeric(opt("upto", "Inf"))
  dir.create(out, recursive = TRUE, showWarnings = FALSE); invisible(tools::psnice(value = 15))
  if (mode == "cells") {
    print(ext_cells(), row.names = FALSE)
  } else if (mode == "check") {
    C <- check_cells(); write.csv(C, file.path(out, "check_cells.csv"), row.names = FALSE); ext_run(C, file.path(out, "check"), W, upto, only = "none")
  } else if (mode == "same") {
    use_weight(build_weight(out)); C <- ext_cells(); C <- C[C$paper != "FH13" & C$misfit == 1, ]; P <- NULL; G <- NULL
    for (r in seq_len(nrow(C))) for (i in 1:3) {
      cl <- as.list(C[r, ]); d <- ext_set(cl, BASE + 2e6 + 10000 * cl$cell + i); dat <- data.frame(d$X, y = d$y == 2L); fit <- glm(y ~ ., binomial, data = dat)
      P <- rbind(P, vapply(list(ebrahim.gof::projection.gof, projection), function(f) with_seed_mt(i, function() f(fit, B = B_PROJ)$p.value), 0))
      G <- rbind(G, c(globaltest::p.value(globaltest::gtKS(fit)), globaltest::p.value(smoothing(fit))))
    }
    cat("equal p-values: projection test", sum(P[, 1] == P[, 2]), "of", nrow(P), ", global test with smoothing", sum(abs(G[, 1] - G[, 2]) < 1e-12), "of", nrow(G), "\n")
  } else if (mode == "run") {
    C <- ext_cells(); write.csv(C, file.path(out, "cells.csv"), row.names = FALSE); ext_run(C, file.path(out, "rows"), W, upto, dll = build_weight(out))
  } else if (mode == "pearson") {
    C <- ext_cells(); ext_run(C[C$K == 2, ], file.path(out, "pearson"), W, upto, only = "pearson", dll = build_weight(out))
  } else stop("unknown mode ", mode)
}
