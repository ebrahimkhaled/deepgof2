## timing_fixed.R -- computing time of the test with and without the fixed places, one processor thread, on the data sets of timing.R.
## Usage: Rscript timing_fixed.R <output.csv> [reps=10] [lib=<library with deepgof>] [refit=0]
## The networks alone are timed again so that the load of the computer can be judged against the stored times. refit=1 adds one run with 199 refits.
args <- commandArgs(TRUE); kv <- grepl("=", args); A <- strsplit(args[kv], "=", fixed = TRUE); A <- setNames(vapply(A, `[`, "", 2), vapply(A, `[`, "", 1))
opt <- function(k, d) if (k %in% names(A)) A[[k]] else d
out <- args[!kv][1]; reps <- as.integer(opt("reps", "10")); .libPaths(c(strsplit(opt("lib", .libPaths()[1]), ";")[[1]], .libPaths())); Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1")
suppressPackageStartupMessages({ library(deepgof); library(MASS) })
sec <- function(e) { t <- proc.time()[[3]]; ok <- tryCatch({ force(e); TRUE }, error = function(x) FALSE); if (ok) proc.time()[[3]] - t else NA_real_ }
cells <- expand.grid(p = c(5, 15), n = c(100, 200, 400, 800), K = c(2, 4)); cells$p[cells$n == 100 & cells$p == 15] <- 8; cells$p[cells$n == 200 & cells$p == 15] <- 12
rows <- list()
for (k in seq_len(nrow(cells))) for (r in seq_len(reps)) {
  n <- cells$n[k]; p <- cells$p[k]; K <- cells$K[k]; set.seed(1000 * k + r)
  X <- matrix(rnorm(n * p), n, dimnames = list(NULL, paste0("x", seq_len(p)))); b <- rep(c(.5, -.5), length.out = p) / sqrt(p / 4)
  u <- drop(X %*% b) + rlogis(n); y <- cut(u, c(-Inf, quantile(u, seq_len(K - 1) / K), Inf), labels = FALSE); D <- data.frame(X)
  if (K == 2) { D$y <- y == 2; f <- glm(y ~ ., binomial, data = D) } else { D$y <- factor(y, ordered = TRUE); f <- polr(y ~ ., data = D, Hess = TRUE) }
  v <- c(n = n, p = p, K = K, rep = r, draws = sec(deepgof(f, seed = r)), alone = sec(deepgof(f, seed = r, fixed = FALSE)), refit = if (opt("refit", "0") == "1" && r == 1) sec(deepgof(f, seed = r, method = "refit")) else NA)
  rows[[length(rows) + 1L]] <- v; if (r == reps) { write.csv(do.call(rbind, rows), out, row.names = FALSE); cat(n, p, K, round(colMeans(do.call(rbind, rows[(length(rows) - reps + 1):length(rows)]), na.rm = TRUE)[5:6], 3), "\n") }
}
