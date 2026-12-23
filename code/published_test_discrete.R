# published_test_discrete.R -- the test of Yang, Genest and Neslehova on every binary and ordinal data set of the paper.
#
#   Yang, Genest and Neslehova (2026, Can J Stat 54(2):e70046): with F_i(k) = P(Y <= k | x_i) of the fitted model, every response
#   gives the function h_i(u) that is 0 below F_i(y_i - 1), 1 above F_i(y_i) and linear between them. Under the model the mean of the
#   h_i is close to u. The statistic is the integral of (sum of h_i(u) - n u)^2 over u from 0 to 1. It has no tuning parameter; the
#   p-value comes from responses drawn from the fitted model, with a new fit for each. The package assessor (function gof_disc)
#   computes the integral pair by pair, here it is summed over the pieces on which the function is linear: the same number, faster.
#   1,000 refits; binary models use the random numbers of the projection test (projection_pearson.R). Column p_ygn.
#
# Usage: Rscript published_test_discrete.R <pool> lists=<folder> out=<folder> [workers=4] [first=N] [K=2|ord] [sets=<file.rds>]
#        Rscript published_test_discrete.R test       compares the compiled code with the package assessor, glm.fit and polr
#   pool   p2, p3, p5, PE (evaluation), RS (textbook data with the observed responses), L1, L2 (known misfits),
#          EX (designs of other authors, other_designs.R)
#   lists  holds disc_<pool>.csv with the columns i, n, K (made by published_test_discrete.py lists)
#   sets   data sets saved by published_tests_added.R what=save, for a pool that cannot be made again on this machine
# Every data set is made again from its seed. Columns fp_y and fp_x (and p_po, the score test for proportional odds, in ordinal
# models) prove that it is the stored one. A finished file is skipped.

B_DISC <- 1000L; CHUNK_D <- 50L
here <- function() { a <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) else getwd() }
if (!nzchar(Sys.getenv("GOF_CODE"))) Sys.setenv(GOF_CODE = here())
HOME_D <- Sys.getenv("GOF_CODE")

DISC_C <- r"(
#pragma GCC optimize("O3", "no-math-errno", "no-trapping-math")
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Utils.h>
#include <math.h>
#include <string.h>

static double F(double z) { return z > 0 ? 1 / (1 + exp(-z)) : exp(z) / (1 + exp(z)); }
static double logF(double z) { return z > 0 ? -log1p(exp(-z)) : z - log1p(exp(z)); }

/* Cumulative logit model P(y <= j) = F(th_j - x'b), j = 1..J, y in 1..J+1. Returns the log likelihood, -INFINITY if the cut points
   do not increase; e: linear predictor x'b. par = (th, b). */
static double loglik(const double *X, const int *y, int n, int p, int J, const double *par, double *e) {
  const double *b = par + J; double ll = 0, lg[64];
  for (int j = 1; j < J; j++) { double d = par[j] - par[j - 1]; if (!(d > 0)) return -INFINITY; lg[j] = log(-expm1(-d)); }
  for (int i = 0; i < n; i++) e[i] = 0;
  for (int k = 0; k < p; k++) { double v = b[k]; const double *x = X + (size_t) n * k; for (int i = 0; i < n; i++) e[i] += v * x[i]; }
  for (int i = 0; i < n; i++) {
    int c = y[i];                                                 /* category c lies between cut points c-1 and c */
    if (c <= J) ll += logF(par[c - 1] - e[i]);
    if (c > 1) ll += logF(e[i] - par[c - 2]);
    if (c > 1 && c <= J) ll += lg[c - 1];
  }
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
/* maximum likelihood by Newton's method with step halving; par: start and result; w: work space */
#define WORK_D(n, q) ((size_t) 2 * (q) + (size_t) (q) * (q) + (size_t) 4 * (n))
static void fit(const double *X, const int *y, int n, int p, int J, double *par, double *e, double *w) {
  int q = J + p; double *np = w, *g = np + q, *H = g + q, *ne = H + q * q, *r = ne + n, *v = r + n, *u = v + n, cc[64];
  double ll = loglik(X, y, n, p, J, par, e);
  for (int it = 0; it < 60; it++) {
    memset(g, 0, 8 * q); memset(H, 0, 8 * (size_t) q * q);
    for (int j = 1; j < J; j++) cc[j] = 1 / expm1(par[j] - par[j - 1]);
    /* cut points: gradient and the part of the information that does not hold the slopes */
    for (int i = 0; i < n; i++) {
      int c = y[i]; double Fa = 1, Fb = 0, wa = 0, wb = 0;
      if (c <= J) { Fa = F(par[c - 1] - e[i]); wa = Fa * (1 - Fa); }
      if (c > 1) { Fb = F(par[c - 2] - e[i]); wb = Fb * (1 - Fb); }
      double add = (c > 1 && c <= J) ? cc[c - 1] : 0, C = add * (1 + add);
      if (c <= J) { g[c - 1] += 1 - Fa + add; H[(c - 1) + q * (c - 1)] += wa + C; }
      if (c > 1) { g[c - 2] -= Fb + add; H[(c - 2) + q * (c - 2)] += wb + C; }
      if (add != 0) { H[(c - 1) + q * (c - 2)] -= C; H[(c - 2) + q * (c - 1)] -= C; }
      r[i] = -(1 - Fa - Fb); v[i] = wa + wb;
      for (int k = 0; k < p; k++) { double x = X[i + (size_t) n * k]; if (c <= J) H[(J + k) + q * (c - 1)] -= x * wa; if (c > 1) H[(J + k) + q * (c - 2)] -= x * wb; }
    }
    for (int k = 0; k < p; k++) {
      const double *x = X + (size_t) n * k; double a = 0; for (int i = 0; i < n; i++) { a += x[i] * r[i]; u[i] = x[i] * v[i]; } g[J + k] = a;
      for (int l = 0; l <= k; l++) { const double *z = X + (size_t) n * l; double s = 0; for (int i = 0; i < n; i++) s += u[i] * z[i]; H[(J + k) + q * (J + l)] = s; }
    }
    if (!cholesky(H, g, q)) break;
    double h = 1, nl = 0; int ok = 0;
    for (int hh = 0; hh < 30; hh++, h /= 2) { for (int k = 0; k < q; k++) np[k] = par[k] + h * g[k]; nl = loglik(X, y, n, p, J, np, ne); if (nl >= ll - 1e-12 * fabs(ll)) { ok = 1; break; } }
    if (!ok) break;
    memcpy(par, np, 8 * q); memcpy(e, ne, 8 * n); double d = nl - ll; ll = nl; if (d < 1e-10) break;
  }
}
/* integral over (0, 1) of the square of G(u) = sum of h_i(u) - n u; G is linear between the points F_i(y_i - 1) and F_i(y_i) */
static double statistic(const int *y, int n, int J, const double *par, const double *e, double *t, int *o) {
  int m = 0; double *lo = t + 2 * n, *hi = lo + n, *sl = hi + n;
  for (int i = 0; i < n; i++) {
    int c = y[i]; lo[i] = c > 1 ? F(par[c - 2] - e[i]) : 0; hi[i] = c <= J ? F(par[c - 1] - e[i]) : 1; double P;
    if (c == 1) P = hi[i]; else if (c > J) P = F(e[i] - par[c - 2]); else P = hi[i] * F(e[i] - par[c - 2]) * -expm1(par[c - 2] - par[c - 1]);
    sl[i] = P > 1e-10 ? 1 / P : 0; t[m] = lo[i]; o[m++] = i + 1; t[m] = hi[i]; o[m++] = -(i + 1);
  }
  rsort_with_index(t, o, m);
  double u = 0, G = 0, s = -n, T = 0;
  for (int k = 0; k <= m; k++) {
    double x = k < m ? t[k] : 1; if (x > 1) x = 1;
    if (x > u) { double N = G + s * (x - u); T += (x - u) * (G * G + G * N + N * N) / 3; G = N; u = x; }
    if (k == m) break;
    int i = abs(o[k]) - 1; if (sl[i] == 0) { if (o[k] < 0) G += 1; } else s += o[k] > 0 ? sl[i] : -sl[i];
  }
  return T;
}
/* For every column of Y (categories 1..K): a new fit started at par0 = (cut points, slopes), then the statistic. A category that does
   not occur is left out of the model, as polr does. */
SEXP disc_refits(SEXP X_, SEXP par0_, SEXP Y_, SEXP K_) {
  int n = nrows(X_), p = ncols(X_), m = ncols(Y_), K = asInteger(K_), q = K - 1 + p; const double *X = REAL(X_), *par0 = REAL(par0_);
  SEXP T_ = PROTECT(allocVector(REALSXP, m)); double *T = REAL(T_);
  double *par = (double *) R_alloc(q, 8), *e = (double *) R_alloc(n, 8), *w = (double *) R_alloc(WORK_D(n, q), 8), *t = (double *) R_alloc((size_t) 5 * n, 8);
  int *o = (int *) R_alloc((size_t) 2 * n, sizeof(int)), *y = (int *) R_alloc(n, sizeof(int)), *at = (int *) R_alloc(K + 1, sizeof(int));
  for (int s = 0; s < m; s++) {
    const int *yy = INTEGER(Y_) + (size_t) n * s; int J = 0, last = 0;
    memset(at, 0, sizeof(int) * (K + 1)); for (int i = 0; i < n; i++) at[yy[i]] = 1;
    for (int c = 1; c <= K; c++) if (at[c]) { if (last) par[J - 1] = par0[last - 1]; last = c; at[c] = ++J; }           /* J counts the categories here */
    J--; if (J < 1) { T[s] = 0; continue; }
    for (int k = 0; k < p; k++) par[J + k] = par0[K - 1 + k];
    for (int i = 0; i < n; i++) y[i] = at[yy[i]];
    fit(X, y, n, p, J, par, e, w); T[s] = statistic(y, n, J, par, e, t, o);
    if (s % 100 == 0) R_CheckUserInterrupt();
  }
  UNPROTECT(1); return T_;
}
)"
build_disc <- function(out) {
  out <- normalizePath(out, winslash = "/", mustWork = FALSE); f <- file.path(out, "build", paste0("discrete", .Platform$dynlib.ext)); if (file.exists(f)) return(f)
  dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE); s <- file.path(dirname(f), "discrete.c"); writeLines(DISC_C, s)
  system2(file.path(R.home("bin"), "R"), c("CMD", "SHLIB", "-o", shQuote(f), shQuote(s)), stdout = FALSE, stderr = FALSE)
  if (!file.exists(f)) stop("the C code did not compile"); f
}

## y: categories 1..K, X: covariates, psi: cut points and slopes of the fit, P(y <= j) = F(psi_j - x'b)
yang_test <- function(y, X, psi, K, B = B_DISC) {
  X <- as.matrix(X); storage.mode(X) <- "double"; n <- length(y); J <- K - 1L; m <- colMeans(X); Xc <- sweep(X, 2, m); par <- psi; par[1:J] <- psi[1:J] - sum(m * psi[-(1:J)])
  eta <- drop(Xc %*% par[-(1:J)]); U <- runif(n * B); Y <- rep(1L, n * B); for (j in 1:J) Y <- Y + (U < plogis(eta - par[j]))      # K = 2: the draws of the projection test
  Y <- cbind(as.integer(y), matrix(as.integer(Y), n, B)); T <- .Call("disc_refits", Xc, as.double(par), Y, as.integer(K))
  list(p = (1 + sum(T[-1] >= T[1] - 1e-10 * (1 + T[1]))) / (B + 1), T = T, Y = Y)
}

## ---------------------------------------------------------------- data sets
start_disc <- function(code, pool, dll, lists, sets) {
  Sys.setenv(GOF_CODE = code, OMP_NUM_THREADS = "1"); source(file.path(code, "published_tests_added.R")); source(file.path(code, "projection_pearson.R"))
  if (nzchar(sets)) { source(file.path(code, "engine.R")); source(file.path(code, "published_tests.R")); S <- readRDS(sets); SAVED <<- setNames(S, vapply(S, function(s) as.character(s$i), "")) }
  else if (pool %in% c("L1", "L2", "EX")) { source(file.path(code, "engine.R")); source(file.path(code, "design_fagerland2013.R")); start_external(code); CELLS <<- ext_cells() }
  else start_worker(code, pool, dll)
  if (pool %in% c("L1", "L2")) { SETS_L <<- readRDS(file.path(lists, "sets_known.rds")); TASKS_L <<- read.csv(file.path(lists, paste0("TASKS_", pool, ".csv")), stringsAsFactors = FALSE) }
  if (!is.loaded("disc_refits")) dyn.load(dll)
  source(file.path(code, "published_test_discrete.R")); invisible(try(tools::psnice(value = 15), silent = TRUE)); NULL
}
one_disc <- function(pool, i, K, saved) {
  t0 <- proc.time()[["elapsed"]]; d <- if (saved) SAVED[[as.character(i)]] else make_set(pool, i); X <- as.matrix(d$X); f <- fit_cum(onehot(d$y, K), X); ok <- isTRUE(f$ok); why <- ""; p <- NA
  po <- if (ok && K > 2) tryCatch(po_score_p(onehot(d$y, K), X, f), error = function(e) NA) else NA                      # compared with the stored p-value of the score test
  t1 <- proc.time()[["elapsed"]]; if (ok) p <- tryCatch(with_seed_mt(seed_rival(d$ds, 1), function() yang_test(d$y, X, f$psi, K)$p), error = function(e) { why <<- gsub("[,\"\r\n]+", " ", conditionMessage(e)); NA })
  data.frame(file = sprintf("d%08d.bin", i), i = i, n = length(d$y), K = K, p = ncol(X), fp_y = sum(d$y * seq_along(d$y)), fp_x = sum(X), fit_ok = as.integer(ok), p_ygn = p, p_po = po, sec_ygn = round(proc.time()[["elapsed"]] - t1, 3), why = why)
}

## ---------------------------------------------------------------- comparison with the package, glm.fit and polr
check_disc <- function(dll) {
  dyn.load(dll); set.seed(1); w <- c(binary = 0, ordinal = 0, refit_binary = 0, refit_ordinal = 0); cnt <- 0
  pk <- function(m) { for (s in 1:30) { v <- tryCatch(unname(suppressWarnings(assessor::gof_disc(m, B = 1, seed = s))$statistic), error = function(e) NA); if (!is.na(v)) return(v) }; stop("no value from the package") }      # its single refit can fail
  for (r in 1:12) {
    n <- c(60, 120, 200)[r %% 3 + 1]; p <- c(1, 2, 5, 8)[r %% 4 + 1]; K <- c(3, 4, 5)[r %% 3 + 1]; X <- matrix(round(rnorm(n * p), if (r > 6) 1 else 8), n); colnames(X) <- paste0("x", 1:p); eta <- X[, 1] - .5 * X[, p]
    y <- rbinom(n, 1, plogis(.3 + eta)); g <- glm(y ~ ., data = data.frame(y, X), family = binomial, control = list(epsilon = 1e-14, maxit = 100)); b <- coef(g); z <- yang_test(y + 1L, X, c(-b[1], b[-1]), 2L, 8)
    w["binary"] <- max(w["binary"], abs(z$T[1] / pk(g) - 1))
    for (k in 2:9) { h <- suppressWarnings(glm(y ~ ., data = data.frame(y = z$Y[, k] - 1L, X), family = binomial, control = list(epsilon = 1e-14, maxit = 100))); if (max(abs(coef(h))) > 12) next; cnt <- cnt + 1; w["refit_binary"] <- max(w["refit_binary"], abs(z$T[k] / pk(h) - 1)) }
    o <- cut(eta + rlogis(n), c(-Inf, qlogis(seq_len(K - 1) / K) * 1.5, Inf), labels = FALSE); fo <- function(v) MASS::polr(factor(v, ordered = TRUE) ~ ., data = data.frame(X), Hess = TRUE, control = list(reltol = 1e-15, maxit = 2000))
    m <- suppressWarnings(fo(o)); K1 <- length(unique(o)); o <- match(o, sort(unique(o))); z <- yang_test(o, X, c(m$zeta, coef(m)), K1, 8); w["ordinal"] <- max(w["ordinal"], abs(z$T[1] / pk(m) - 1))
    for (k in 2:9) { h <- tryCatch(suppressWarnings(fo(z$Y[, k])), error = function(e) NULL); if (is.null(h) || max(abs(coef(h))) > 12) next; cnt <- cnt + 1; w["refit_ordinal"] <- max(w["refit_ordinal"], abs(z$T[k] / pk(h) - 1)) }
  }
  print(signif(w, 3)); cat(cnt, "refits compared\n"); stopifnot(w < 1e-4); cat("the compiled code agrees with assessor, glm and polr\n")
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE); pool <- args[1]; kv <- strsplit(args[-1], "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1))
  opt <- function(k, def) if (k %in% names(A)) A[[k]] else def
  if (pool == "test") { check_disc(build_disc(opt("out", tempdir()))); quit("no") }
  out <- opt("out", "discrete"); lists <- normalizePath(opt("lists", "."), winslash = "/"); dll <- normalizePath(build_disc(out), winslash = "/"); what <- opt("K", "all"); sets <- opt("sets", "")
  dir <- file.path(out, "rows", if (what == "all") pool else paste0(pool, "_", what)); dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  L <- read.csv(file.path(lists, paste0("disc_", pool, ".csv"))); if (what == "2") L <- L[L$K == 2, ]; if (what == "ord") L <- L[L$K > 2, ]
  set.seed(1, "Mersenne-Twister", "Inversion", "Rejection"); L <- L[sample.int(nrow(L)), ]; L <- head(L, as.numeric(opt("first", "Inf")))      # random order: a part of the run is a random sample
  block <- (seq_len(nrow(L)) - 1L) %/% CHUNK_D; ch <- split(L[, c("i", "K")], block); cost <- vapply(split(L$n, block), sum, 0); f <- file.path(dir, sprintf("c%05d.csv", as.integer(names(ch)))); todo <- which(!file.exists(f)); todo <- todo[order(-cost[todo])]; ch <- ch[todo]; f <- f[todo]
  cat(format(Sys.time()), pool, what, nrow(L), "data sets,", length(ch), "blocks to do\n"); if (!length(ch)) quit("no")
  cl <- parallel::makeCluster(as.integer(opt("workers", "4")), outfile = file.path(dir, "workers.log")); t0 <- Sys.time()
  invisible(parallel::clusterCall(cl, function(code, pool, dll, lists, sets) { Sys.setenv(GOF_CODE = code); source(file.path(code, "published_test_discrete.R")); start_disc(code, pool, dll, lists, sets) }, HOME_D, pool, dll, lists, sets))
  st <- parallel::parLapplyLB(cl, seq_along(ch), function(k, ch, files, pool, saved) {
    r <- do.call(rbind, lapply(seq_len(nrow(ch[[k]])), function(j) tryCatch(one_disc(pool, ch[[k]]$i[j], ch[[k]]$K[j], saved), error = function(e) { cat(pool, ch[[k]]$i[j], conditionMessage(e), "\n"); NULL })))
    if (NROW(r) < nrow(ch[[k]])) return("incomplete")
    write.csv(r, paste0(files[k], ".part"), row.names = FALSE); file.rename(paste0(files[k], ".part"), files[k]); "ok" }, ch = ch, files = f, pool = pool, saved = nzchar(sets), chunk.size = 1)
  parallel::stopCluster(cl); print(table(unlist(st))); print(Sys.time() - t0); if (any(unlist(st) != "ok")) quit("no", status = 1)
}
