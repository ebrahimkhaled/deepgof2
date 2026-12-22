# projection_pearson.R -- the projection test with Pearson residuals on the binary data sets of the evaluation and of the
# study on known misfits.
#
# Liu et al. (2024, Stat Comput 34:175) define their test with the Pearson residuals (y - p) / sqrt(p (1 - p)). The function
# projection.gof of the package ebrahim.gof takes the raw residuals y - p. Here both statistics use the same weight matrix and
# the same 1,000 refits of the model-based bootstrap, so the raw version can be compared with the stored p-values.
#
# Usage: Rscript projection_pearson.R <pool> list=<folder of csv files> out=<folder> [workers=8] [limit=N] [B=1000]
#   pool   p2, p3, p5 (pool CF of part 2, 3 or 5), PE (textbook data), RS (textbook data with the observed responses), L1, L2
#   list   the csv files with the p-values of the slow tests; they name the data sets (column i) and hold their fingerprints
#   Rscript projection_pearson.R test       compares the compiled code with the code of the package and with glm.fit
# Every data set is made again from its seed (RS, L1, L2: read from its file). Columns: file, fp_y, fp_x, p_stukel (to prove that the
# data set is the same), p_projr (raw residuals), p_projp (Pearson residuals), sec. One csv for 25 data sets; a finished one is
# skipped. Folders come from GOF_CODE, GOF_DATA, GOF_RES, and for PE and L1, L2 from TEXTBOOK_DATA, TEXTBOOK_RES, KNOWN_DATA, KNOWN_RES.

B_REFIT <- 1000L; CHUNK <- 25L
here <- function() { a <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) else getwd() }
if (!nzchar(Sys.getenv("GOF_CODE"))) Sys.setenv(GOF_CODE = here())
HOME_P <- Sys.getenv("GOF_CODE")

REFIT_C <- r"(
#pragma GCC optimize("O3", "no-math-errno", "no-trapping-math")
#include <R.h>
#include <Rinternals.h>
#include <math.h>
#include <string.h>

static double predictor(const double *X, const double *b, const double *y, int n, int q, double *e) {   /* eta, returns the log likelihood */
  double ll = 0;
  for (int i = 0; i < n; i++) e[i] = 0;
  for (int k = 0; k < q; k++) { double v = b[k]; const double *x = X + (size_t) n * k; for (int i = 0; i < n; i++) e[i] += v * x[i]; }
  for (int i = 0; i < n; i++) ll += y[i] * e[i] - (e[i] > 0 ? e[i] + log1p(exp(-e[i])) : log1p(exp(e[i])));
  return ll;
}
static int cholesky(double *H, double *g, int q) {                                                /* solves H d = g in place */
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

/* For every column of Y: logistic fit by Newton's method with step halving, started at b0; then r'Ar for the raw and for the
   Pearson residuals. With separated data the residuals go to zero and so does the statistic. */
SEXP proj_refits(SEXP X_, SEXP b0_, SEXP A_, SEXP Y_) {
  int n = nrows(X_), q = ncols(X_), m = ncols(Y_); const double *X = REAL(X_), *A = REAL(A_);
  SEXP T_ = PROTECT(allocMatrix(REALSXP, m, 2)); double *T = REAL(T_);
  double *b = (double *) R_alloc(q, 8), *nb = (double *) R_alloc(q, 8), *g = (double *) R_alloc(q, 8), *H = (double *) R_alloc(q * q, 8);
  double *e = (double *) R_alloc(n, 8), *ne = (double *) R_alloc(n, 8), *r = (double *) R_alloc(n, 8), *w = (double *) R_alloc(n, 8), *u = (double *) R_alloc(n, 8);
  for (int s = 0; s < m; s++) {
    const double *y = REAL(Y_) + (size_t) n * s; memcpy(b, REAL(b0_), 8 * q); double ll = predictor(X, b, y, n, q, e);
    for (int it = 0; it < 60; it++) {
      for (int i = 0; i < n; i++) { double p = 1 / (1 + exp(-e[i])); r[i] = y[i] - p; w[i] = p * (1 - p); }
      for (int k = 0; k < q; k++) {
        const double *x = X + (size_t) n * k; double a = 0; for (int i = 0; i < n; i++) { a += x[i] * r[i]; u[i] = x[i] * w[i]; } g[k] = a;
        for (int l = 0; l <= k; l++) { const double *z = X + (size_t) n * l; double c = 0; for (int i = 0; i < n; i++) c += u[i] * z[i]; H[k + q * l] = H[l + q * k] = c; }
      }
      if (!cholesky(H, g, q)) break;
      double h = 1, nl = 0; int ok = 0;
      for (int hh = 0; hh < 30; hh++, h /= 2) { for (int k = 0; k < q; k++) nb[k] = b[k] + h * g[k]; nl = predictor(X, nb, y, n, q, ne); if (nl >= ll - 1e-12 * fabs(ll)) { ok = 1; break; } }
      if (!ok) break;
      memcpy(b, nb, 8 * q); memcpy(e, ne, 8 * n); double d = nl - ll; ll = nl; if (d < 1e-10) break;
    }
    for (int i = 0; i < n; i++) { r[i] = y[i] - 1 / (1 + exp(-e[i])); u[i] = y[i] > 0.5 ? exp(-e[i] / 2) : -exp(e[i] / 2); }
    double t0 = 0, t1 = 0;
    for (int j = 0; j < n; j++) { const double *a = A + (size_t) n * j; double s0 = 0, s1 = 0; for (int i = 0; i < j; i++) { s0 += a[i] * r[i]; s1 += a[i] * u[i]; }
      t0 += r[j] * (2 * s0 + a[j] * r[j]); t1 += u[j] * (2 * s1 + a[j] * u[j]); }
    T[s] = t0; T[s + m] = t1;
  }
  UNPROTECT(1); return T_;
}
)"
build <- function(out) {                                          # compiles the refits and the weight matrix of other_designs.R
  out <- normalizePath(out, winslash = "/", mustWork = FALSE); f <- file.path(out, "build", paste0("proj", .Platform$dynlib.ext)); if (file.exists(f)) return(f)
  dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE)
  t <- readLines(file.path(HOME_P, "other_designs.R")); a <- grep("^WEIGHT_C <- r\"\\($", t); b <- grep("^\\)\"$", t); weight <- t[(a + 1):(b[b > a][1] - 1)]
  s <- file.path(dirname(f), c("proj_refits.c", "proj_weight.c")); writeLines(REFIT_C, s[1]); writeLines(weight, s[2])
  system2(file.path(R.home("bin"), "R"), c("CMD", "SHLIB", "-o", shQuote(f), shQuote(s)), stdout = FALSE, stderr = FALSE)
  if (!file.exists(f)) stop("the C code did not compile"); f
}

## p-values of both versions: y01 the response, b the coefficients of the fit (intercept first)
projection_both <- function(y01, X, b, B = B_REFIT) {
  X1 <- cbind(1, X); storage.mode(X1) <- "double"; X <- as.matrix(X); storage.mode(X) <- "double"; n <- length(y01); mu <- plogis(drop(X1 %*% b))
  A <- .Call("proj_weight", X, 1e-10); Y <- cbind(as.double(y01), matrix(as.double(runif(n * B) < mu), n, B))
  T <- .Call("proj_refits", X1, as.double(b), A, Y); p <- function(v) (1 + sum(v[-1] >= v[1] - 1e-10)) / (B + 1)
  list(p = c(raw = p(T[, 1]), pearson = p(T[, 2])), T = T, A = A, Y = Y)
}

## ---------------------------------------------------------------- data sets
## each function returns y (1, 2), X and the seed of data set i of the pool
set_of <- list(
  CF = function(pool, i) { part <- as.integer(substr(pool, 2, 2)); ds <- dseed_of(part, "CF", i); RNGkind("L'Ecuyer-CMRG"); set.seed(ds); d <- gen_data(draw_spec(part, TABS)); list(y = d$y, X = d$X, ds = ds) },
  PE = function(pool, i) {
    tk <- as.list(TASKS[match(i, TASKS$i), ]); S <- SETS[[tk$set]]; ds <- dseed_e("PE", i); RNGkind("L'Ecuyer-CMRG"); set.seed(ds); idx <- draw_rows(S, tk$n)
    d <- gen_plasmode(S, idx, draw_misfit(S, idx, tk$type, tk$n, TABS)); list(y = d$y, X = S$X[idx, , drop = FALSE], ds = ds) },
  L = function(pool, i) {
    con <- file(if (pool == "RS") task_path("RS", i) else path_l(pool, i, "bin"), "rb"); on.exit(close(con)); h <- readBin(con, "integer", 10, size = 4, endian = "little"); stopifnot(h[1] == MAGIC, h[8] == 0L)
    readBin(con, "double", h[9], size = 8, endian = "little"); X <- matrix(readBin(con, "double", h[3] * h[5], size = 8, endian = "little"), h[3]); list(X = X, y = readBin(con, "integer", h[3], size = 1), ds = if (pool == "RS") dseed_e("RS", i) else dseed_l(pool, i)) })
kind_of <- function(pool) if (pool %in% c("p2", "p3", "p5")) "CF" else if (pool == "PE") "PE" else "L"
start_worker <- function(code, pool, dll) {
  Sys.setenv(GOF_CODE = code, OMP_NUM_THREADS = "1"); source(file.path(code, "projection_pearson.R")); source(file.path(code, "engine.R"))
  source(file.path(code, c(p2 = "simulate_basic.R", p3 = "simulate_broad.R", p5 = "simulate_real.R", PE = "simulate_textbook.R", RS = "simulate_textbook.R", L1 = "known_misfit_simulate.R", L2 = "known_misfit_simulate.R")[[pool]]))
  if (kind_of(pool) == "CF") TABS <<- load_tables(as.integer(substr(pool, 2, 2)))
  if (pool == "p5") BANK <<- load_bank("CF")
  if (pool == "PE") { TABS <<- load_tables(2); SETS <<- readRDS(file.path(DATA_E, "sets.rds")); TASKS <<- read.csv(file.path(RES_E, "TASKS_PE.csv"), stringsAsFactors = FALSE) }
  if (!exists("stukel_score")) { t <- parse(file.path(code, "known_misfit_simulate.R")); k <- vapply(t, function(e) is.call(e) && length(e) == 3 && identical(e[[2]], as.name("stukel_score")), TRUE); eval(t[[which(k)]], globalenv()) }
  dyn.load(dll); invisible(try(tools::psnice(value = 15), silent = TRUE)); NULL
}
one_row <- function(pool, i, B) {
  t0 <- proc.time()[["elapsed"]]; d <- set_of[[kind_of(pool)]](pool, i); y01 <- d$y - 1L; f <- fit_cum(onehot(d$y, 2L), d$X); p <- c(raw = NA, pearson = NA); s <- NA
  if (isTRUE(f$ok)) {
    s <- tryCatch(stukel_score(y01, d$X, f)[["p"]], error = function(e) NA)
    p <- with_seed_mt(seed_rival(d$ds, 1), function() projection_both(y01, d$X, c(-f$psi[1], f$psi[-1]), B)$p)
  }
  data.frame(file = sprintf("d%08d.bin", i), fp_y = sum(d$y * seq_along(d$y)), fp_x = sum(d$X), fit_ok = as.integer(isTRUE(f$ok)), p_stukel = s, p_projr = p[["raw"]], p_projp = p[["pearson"]], sec = round(proc.time()[["elapsed"]] - t0, 3))
}

## ---------------------------------------------------------------- comparison with the package and with glm.fit
check <- function(dll) {
  dyn.load(dll); set.seed(1); worst <- c(weight = 0, observed = 0, refit_raw = 0, refit_pearson = 0)
  for (r in 1:12) {
    n <- c(60, 150, 300)[r %% 3 + 1]; p <- c(1, 2, 5, 9)[r %% 4 + 1]; X <- matrix(round(rnorm(n * p), if (r > 6) 1 else 8), n); y <- rbinom(n, 1, plogis(.3 + X[, 1] - .5 * X[, p]))
    g <- glm(y ~ X, family = binomial, control = list(epsilon = 1e-14, maxit = 100)); z <- projection_both(y, X, coef(g), 40)
    A <- ebrahim.gof:::.proj_weight(X); worst["weight"] <- max(worst["weight"], abs(A - z$A))
    worst["observed"] <- max(worst["observed"], abs(z$T[1, 1] / (n^2 * ebrahim.gof::projection.gof(g, B = 1)$statistic) - 1))
    for (k in 2:41) { f <- suppressWarnings(glm.fit(cbind(1, X), z$Y[, k], family = binomial(), control = list(epsilon = 1e-14, maxit = 100))); q <- f$fitted.values; if (min(q, 1 - q) < 1e-8) next
      e <- z$Y[, k] - q; a <- e / sqrt(q * (1 - q)); worst["refit_raw"] <- max(worst["refit_raw"], abs(z$T[k, 1] / sum(e * (A %*% e)) - 1)); worst["refit_pearson"] <- max(worst["refit_pearson"], abs(z$T[k, 2] / sum(a * (A %*% a)) - 1)) }
  }
  print(signif(worst, 3)); stopifnot(worst < 1e-6); cat("the compiled code agrees with the package and with glm.fit\n")
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE); pool <- args[1]; kv <- strsplit(args[-1], "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1))
  opt <- function(k, def) if (k %in% names(A)) A[[k]] else def
  if (pool == "test") { check(build(opt("out", tempdir()))); quit("no") }
  out <- opt("out", "pearson"); dll <- normalizePath(build(out), winslash = "/"); dir <- file.path(out, pool); dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  L <- do.call(rbind, lapply(list.files(opt("list", ""), "\\.csv$", full.names = TRUE), function(f) read.csv(f)[, c("file", "i"), drop = FALSE])); ids <- sort(unique(L$i)); ids <- head(ids, as.numeric(opt("limit", "Inf")))
  ch <- split(ids, (seq_along(ids) - 1L) %/% CHUNK); f <- file.path(dir, sprintf("c%05d.csv", as.integer(names(ch)))); ch <- ch[!file.exists(f)]; f <- f[!file.exists(f)]
  cat(format(Sys.time()), pool, length(ids), "data sets,", length(ch), "chunks to do\n"); if (!length(ch)) quit("no")
  cl <- parallel::makeCluster(as.integer(opt("workers", "8")), outfile = file.path(dir, "workers.log")); t0 <- Sys.time()
  invisible(parallel::clusterCall(cl, start_worker, HOME_P, pool, dll))
  st <- parallel::parLapplyLB(cl, seq_along(ch), function(k, ch, files, pool, B) {
    r <- do.call(rbind, lapply(ch[[k]], function(i) tryCatch(one_row(pool, i, B), error = function(e) { cat(pool, i, conditionMessage(e), "\n"); NULL })))
    if (NROW(r) < length(ch[[k]])) return("incomplete")
    write.csv(r, paste0(files[k], ".part"), row.names = FALSE); file.rename(paste0(files[k], ".part"), files[k]); "ok" }, ch = ch, files = f, pool = pool, B = as.integer(opt("B", B_REFIT)), chunk.size = 1)
  parallel::stopCluster(cl); print(table(unlist(st))); print(Sys.time() - t0)
}
