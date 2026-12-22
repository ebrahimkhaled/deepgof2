## timing.R -- computing time of the test in the R package and of published tests, one processor thread.
## Usage: Rscript timing.R <output.csv> [reps=10] [lib=<library with deepgof>]
## Data sets: independent standard normal covariates, slopes +-.5 / sqrt(p / 4), K = 2 or 4 balanced categories, no misfit.
## Every test gets the same fitted model; the fit itself is timed apart. Times are elapsed seconds.
args <- commandArgs(TRUE); kv <- grepl("=", args); A <- strsplit(args[kv], "=", fixed = TRUE); A <- setNames(vapply(A, `[`, "", 2), vapply(A, `[`, "", 1))
opt <- function(k, d) if (k %in% names(A)) A[[k]] else d
out <- args[!kv][1]; reps <- as.integer(opt("reps", "10")); .libPaths(c(strsplit(opt("lib", ""), ";")[[1]], .libPaths()))
Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1")
suppressPackageStartupMessages({ library(deepgof); library(MASS); library(ebrahim.gof); library(GRPtests); library(globaltest) })
sec <- function(e) { t <- proc.time()[[3]]; ok <- tryCatch({ force(e); TRUE }, error = function(x) FALSE); if (ok) proc.time()[[3]] - t else NA_real_ }
cells <- expand.grid(p = c(5, 15), n = c(100, 200, 400, 800), K = c(2, 4)); cells$p[cells$n == 100 & cells$p == 15] <- 8; cells$p[cells$n == 200 & cells$p == 15] <- 12
rows <- list()
for (k in seq_len(nrow(cells))) for (r in seq_len(reps)) {
  n <- cells$n[k]; p <- cells$p[k]; K <- cells$K[k]; set.seed(1000 * k + r)
  X <- matrix(rnorm(n * p), n, dimnames = list(NULL, paste0("x", seq_len(p)))); b <- rep(c(.5, -.5), length.out = p) / sqrt(p / 4)
  u <- drop(X %*% b) + rlogis(n); y <- cut(u, c(-Inf, quantile(u, seq_len(K - 1) / K), Inf), labels = FALSE); D <- data.frame(X)
  v <- c(n = n, p = p, K = K, rep = r)
  if (K == 2) {
    D$y <- y == 2; tf <- sec(f <- glm(y ~ ., binomial, data = D)); dat <- D; fit <- f
    v <- c(v, fit = tf, draws = sec(deepgof(f, seed = r)), one = sec(deepgof(f, seed = r, networks = "one")), refit = sec(deepgof(f, seed = r, method = "refit")),
           proj = sec(projection.gof(f)), grp = if (p > 1) sec(GRPtest(X, as.numeric(D$y), fam = "binomial")) else NA,
           gtps = sec(gtPS(f)), gtks = sec(gtKS(f)), gtli = sec(gtLI(f)))
  } else {
    D$y <- factor(y, ordered = TRUE); tf <- sec(f <- polr(y ~ ., data = D, Hess = TRUE))
    v <- c(v, fit = tf, draws = sec(deepgof(f, seed = r)), one = sec(deepgof(f, seed = r, networks = "one")), refit = sec(deepgof(f, seed = r, method = "refit")), proj = NA, grp = NA, gtps = NA, gtks = NA, gtli = NA)
  }
  rows[[length(rows) + 1]] <- v
  if (r == reps) { d <- as.data.frame(do.call(rbind, rows)); write.csv(d, out, row.names = FALSE); m <- d[d$n == n & d$p == p & d$K == K, ]; cat(n, p, K, round(apply(m[, -(1:4)], 2, median), 3), "\n") }
}
cat("DONE\n")
