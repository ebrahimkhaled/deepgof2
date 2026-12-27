# design_spark_test.R -- the test with the fixed places on the simulation of Liu, Yang and Xu (2026), the data sets of design_spark.R.
# Usage: Rscript design_spark_test.R <output folder> n=<200|500> [reps=500] [lib=<library with deepgof>]      one csv for each n: n, xi, r, net
args <- commandArgs(TRUE); kv <- grepl("=", args); A <- strsplit(args[kv], "=", fixed = TRUE); A <- setNames(vapply(A, `[`, "", 2), vapply(A, `[`, "", 1)); opt <- function(k, d) if (k %in% names(A)) A[[k]] else d
out <- args[!kv][1]; dir.create(out, recursive = TRUE, showWarnings = FALSE); n <- as.integer(opt("n", "200")); reps <- as.integer(opt("reps", "500")); loadNamespace("deepgof", lib.loc = opt("lib", .libPaths()[1]))
one <- function(xi, r) {                                                # the same data set as in one_design() of design_spark.R
  set.seed(1e6 * match(n, c(200, 500, 1000, 2000, 4000)) + 1e5 * match(xi, c(0, .5, 1)) + r, "Mersenne-Twister", "Inversion", "Rejection")
  X <- matrix(rnorm(3 * n), n, dimnames = list(NULL, paste0("x", 1:3))); b <- rnorm(3, 1, .1); y <- as.integer(runif(n) < plogis(drop(X %*% b) + xi * X[, 2] * X[, 3]))
  data.frame(n = n, xi = xi, r = r, net = deepgof::deepgof(y ~ x1 + x2 + x3, data = data.frame(y = y, X), nsim = 199, seed = r, leverage = FALSE, quiet = TRUE)$p.value, alone = deepgof::deepgof(y ~ x1 + x2 + x3, data = data.frame(y = y, X), nsim = 199, seed = r, leverage = FALSE, quiet = TRUE, fixed = FALSE)$p.value)
}
D <- do.call(rbind, lapply(c(0, .5, 1), function(xi) do.call(rbind, lapply(seq_len(reps), function(r) one(xi, r))))); write.csv(D, file.path(out, sprintf("net%04d.csv", n)), row.names = FALSE)
print(aggregate(cbind(net = D$net <= .05, alone = D$alone <= .05), list(xi = D$xi), mean))
