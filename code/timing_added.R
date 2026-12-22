## timing_added.R -- computing time of the published tests that were added later, on the binary data sets of timing.R, one processor thread.
## Usage: Rscript timing_added.R <output.csv> [reps=5] [bag=1] [only=1,2]      bag: repetitions of BAGofT (its package with its defaults takes minutes)
## Stute-Zhu and SPARK are the programs of published_tests_added.R, BAGofT the original package; elapsed seconds, the fit of the model not counted.
args <- commandArgs(TRUE); kv <- grepl("=", args); A <- strsplit(args[kv], "=", fixed = TRUE); A <- setNames(vapply(A, `[`, "", 2), vapply(A, `[`, "", 1))
opt <- function(k, d) if (k %in% names(A)) A[[k]] else d
out <- args[!kv][1]; reps <- as.integer(opt("reps", "5")); bag <- as.integer(opt("bag", "1")); only <- opt("only", "")          # only=3,4: these binary cells only
Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1")
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]), winslash = "/")); Sys.setenv(GOF_CODE = here)
source(file.path(here, "published_tests_added.R")); dyn.load(build(dirname(out)))
sec <- function(e) { t <- proc.time()[[3]]; ok <- tryCatch({ force(e); TRUE }, error = function(x) { message(conditionMessage(x)); FALSE }); if (ok) proc.time()[[3]] - t else NA_real_ }
spark_one <- function(y, X, b) { n <- length(y); test <- seq_len(n) %in% sample(n, round(.15 * n)); m <- sum(test); (1 + .Call("spark_split", cbind(1, X), standardize(X), as.double(y), as.integer(test), as.double(b), matrix(sample(c(-1, 1), m * B_WILD, TRUE), m))[3]) / (B_WILD + 1) }
cells <- expand.grid(p = c(5, 15), n = c(100, 200, 400, 800), K = c(2, 4)); cells$p[cells$n == 100 & cells$p == 15] <- 8; cells$p[cells$n == 200 & cells$p == 15] <- 12
rows <- list()
ks <- which(cells$K == 2); if (nzchar(only)) ks <- ks[as.integer(strsplit(only, ",")[[1]])]
for (k in ks) for (r in seq_len(max(reps, bag))) {
  n <- cells$n[k]; p <- cells$p[k]; set.seed(1000 * k + r)
  X <- matrix(rnorm(n * p), n, dimnames = list(NULL, paste0("x", seq_len(p)))); b <- rep(c(.5, -.5), length.out = p) / sqrt(p / 4)
  u <- drop(X %*% b) + rlogis(n); y <- as.integer(u > quantile(u, .5)); D <- data.frame(X, y = y); f <- glm(y ~ ., binomial, data = D)
  q <- function(e, on) if (on) sec(e) else NA
  rows[[length(rows) + 1]] <- c(n = n, p = p, K = 2, rep = r, sz = q(stute_zhu(y, X, coef(f)), r <= reps), spark = q(spark_one(y, X, coef(f)), r <= reps), giviti = q(givitiR::givitiCalibrationTest(y, fitted(f), devel = "internal"), r <= reps),
                               bagoft = q(BAGofT::BAGofT(testModel = BAGofT::testGlmBi(formula = y ~ ., link = "logit"), data = D), r <= bag))
  d <- as.data.frame(do.call(rbind, rows)); write.csv(d, out, row.names = FALSE); print(round(rows[[length(rows)]], 3))
}
cat("DONE\n")
