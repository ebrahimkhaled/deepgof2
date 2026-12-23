## timing_discrete.R -- computing time of the test of Yang, Genest and Neslehova (package assessor, its default of 100 refits) on the data sets of
## timing.R, binary and ordinal, one processor thread.
## Usage: Rscript timing_discrete.R <output.csv> [reps=5]
## Elapsed seconds, the fit of the model not counted.
args <- commandArgs(TRUE); kv <- grepl("=", args); A <- strsplit(args[kv], "=", fixed = TRUE); A <- setNames(vapply(A, `[`, "", 2), vapply(A, `[`, "", 1))
opt <- function(k, d) if (k %in% names(A)) A[[k]] else d
out <- args[!kv][1]; reps <- as.integer(opt("reps", "5"))
Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1")
suppressPackageStartupMessages({ library(MASS); library(assessor) })
sec <- function(e) { t <- proc.time()[[3]]; ok <- tryCatch({ force(e); TRUE }, error = function(x) { message(conditionMessage(x)); FALSE }); if (ok) proc.time()[[3]] - t else NA_real_ }
cells <- expand.grid(p = c(5, 15), n = c(100, 200, 400, 800), K = c(2, 4)); cells$p[cells$n == 100 & cells$p == 15] <- 8; cells$p[cells$n == 200 & cells$p == 15] <- 12
rows <- list()
for (k in seq_len(nrow(cells))) for (r in seq_len(reps)) {
  n <- cells$n[k]; p <- cells$p[k]; K <- cells$K[k]; set.seed(1000 * k + r)
  X <- matrix(rnorm(n * p), n, dimnames = list(NULL, paste0("x", seq_len(p)))); b <- rep(c(.5, -.5), length.out = p) / sqrt(p / 4)
  u <- drop(X %*% b) + rlogis(n); y <- cut(u, c(-Inf, quantile(u, seq_len(K - 1) / K), Inf), labels = FALSE); D <- data.frame(X)
  if (K == 2) { D$y <- as.integer(y == 2); f <- glm(y ~ ., binomial, data = D) } else { D$y <- factor(y, ordered = TRUE); f <- polr(y ~ ., data = D, Hess = TRUE) }
  rows[[length(rows) + 1]] <- c(n = n, p = p, K = K, rep = r, ygn = sec(suppressWarnings(gof_disc(f, seed = r))))
  d <- as.data.frame(do.call(rbind, rows)); write.csv(d, out, row.names = FALSE); if (r == reps) cat(n, p, K, median(d$ygn[d$n == n & d$p == p & d$K == K], na.rm = TRUE), "\n")
}
cat("DONE\n")
