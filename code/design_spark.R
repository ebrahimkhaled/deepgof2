# design_spark.R -- the simulation with binary responses of Liu, Yang and Xu (2026, arXiv:2609.37705, Simulation 3).
#
# Three independent standard normal covariates, slopes drawn from N(1, 0.01), and xi times the product of the second and the third
# covariate, which the fitted model leaves out; no intercept. Their Figure 3 gives the rates of SPARK, HCZ, BAGofT and GRASP for
# xi = 0, 0.5, 1 and n = 200 to 4000. Here: SPARK as programmed in published_tests_added.R for every n (a check of the program), and for
# n = 200 and 500 also the pretrained test, the test of Stute and Zhu and the projection test.
#
# Usage: Rscript design_spark.R <output folder> [workers=3] [reps=500] [lib=<library with deepgof>]
#        Rscript design_spark.R <output folder> what=bagoft [workers=3] [reps=200]      BAGofT on the first data sets for n = 200, 500
bagoft_design <- function(n, xi, r) {                                  # the same data set as in one_design
  set.seed(1e6 * match(n, c(200, 500, 1000, 2000, 4000)) + 1e5 * match(xi, c(0, .5, 1)) + r, "Mersenne-Twister", "Inversion", "Rejection")
  X <- matrix(rnorm(3 * n), n); b <- rnorm(3, 1, .1); y <- as.integer(runif(n) < plogis(drop(X %*% b) + xi * X[, 2] * X[, 3])); data.frame(n = n, xi = xi, r = r, fp = sum(y * seq_len(n)), bagoft = bagoft(y, X))
}
here <- function() { a <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) else getwd() }

one_design <- function(n, xi, r) {
  set.seed(1e6 * match(n, c(200, 500, 1000, 2000, 4000)) + 1e5 * match(xi, c(0, .5, 1)) + r, "Mersenne-Twister", "Inversion", "Rejection")
  X <- matrix(rnorm(3 * n), n, dimnames = list(NULL, paste0("x", 1:3))); b <- rnorm(3, 1, .1); y <- as.integer(runif(n) < plogis(drop(X %*% b) + xi * X[, 2] * X[, 3]))
  g <- suppressWarnings(glm.fit(cbind(1, X), y, family = binomial())); b <- g$coefficients; X1 <- cbind(1, X); Z <- standardize(X)
  test <- seq_len(n) %in% sample(n, round(.15 * n)); n2 <- sum(test)
  p <- c(spark = (1 + .Call("spark_split", X1, Z, as.double(y), as.integer(test), as.double(b), matrix(sample(c(-1, 1), n2 * 500, TRUE), n2))[3]) / 501, net = NA, sz = NA, szp = NA, proj = NA, projp = NA)
  if (n <= 500) {
    p[c("sz", "szp")] <- stute_zhu(y, X, b)$p; p[c("proj", "projp")] <- projection_both(y, X, b)$p
    p["net"] <- deepgof::deepgof(y ~ x1 + x2 + x3, data = data.frame(y = y, X), nsim = 199, seed = r, leverage = FALSE, quiet = TRUE)$p.value
  }
  data.frame(n = n, xi = xi, r = r, t(p))
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE); kv <- grepl("=", args); A <- strsplit(args[kv], "=", fixed = TRUE); A <- setNames(vapply(A, `[`, "", 2), vapply(A, `[`, "", 1)); opt <- function(k, d) if (k %in% names(A)) A[[k]] else d
  out <- args[!kv][1]; dir.create(out, recursive = TRUE, showWarnings = FALSE); code <- here(); Sys.setenv(GOF_CODE = code); lib <- opt("lib", .libPaths()[1])
  if (opt("what", "all") == "bagoft") {
    J <- expand.grid(r = seq_len(as.integer(opt("reps", "200"))), xi = c(0, .5, 1), n = c(500, 200)); J$file <- file.path(out, sprintf("b%04d_x%02.0f_%04d.csv", J$n, 10 * J$xi, J$r)); J <- J[!file.exists(J$file), ]
    source(file.path(code, "bagoft_c.R")); build_bagoft(out); cl <- parallel::makeCluster(as.integer(opt("workers", "3")), outfile = file.path(out, "workers.log")); t0 <- Sys.time()
    invisible(parallel::clusterCall(cl, function(code, out) { Sys.setenv(GOF_CODE = code); for (f in c("published_tests_added.R", "bagoft_c.R", "design_spark.R")) source(file.path(code, f)); dyn.load(build_bagoft(out)); invisible(try(tools::psnice(value = 15), silent = TRUE)); NULL }, code, out))
    st <- parallel::parLapplyLB(cl, split(J, seq_len(nrow(J))), function(j) tryCatch({ write.csv(bagoft_design(j$n, j$xi, j$r), j$file, row.names = FALSE); "ok" }, error = function(e) conditionMessage(e)), chunk.size = 1)
    parallel::stopCluster(cl); print(table(unlist(st))); print(Sys.time() - t0); D <- do.call(rbind, lapply(list.files(out, "^b.*csv$", full.names = TRUE), read.csv)); print(aggregate(bagoft ~ xi + n, D, function(v) c(rate = mean(v <= .05), sets = length(v)))); quit("no")
  }
  source(file.path(code, "published_tests_added.R")); d1 <- normalizePath(build("data/published2"), winslash = "/"); source(file.path(code, "projection_pearson.R")); d2 <- normalizePath(build("data/pearson"), winslash = "/")
  J <- expand.grid(from = seq(1, as.integer(opt("reps", "500")), by = 25), xi = c(0, .5, 1), n = c(500, 200, 1000, 2000, 4000)); J$file <- file.path(out, sprintf("n%04d_x%02.0f_%04d.csv", J$n, 10 * J$xi, J$from)); J <- J[!file.exists(J$file), ]
  cl <- parallel::makeCluster(as.integer(opt("workers", "3")), outfile = file.path(out, "workers.log")); t0 <- Sys.time()
  invisible(parallel::clusterCall(cl, function(code, d1, d2, lib) { .libPaths(c(lib, .libPaths())); Sys.setenv(GOF_CODE = code); for (f in c("projection_pearson.R", "published_tests_added.R", "design_spark.R")) source(file.path(code, f)); dyn.load(d1); dyn.load(d2); invisible(try(tools::psnice(value = 15), silent = TRUE)); NULL }, code, d1, d2, lib))
  st <- parallel::parLapplyLB(cl, split(J, seq_len(nrow(J))), function(j) tryCatch({ z <- do.call(rbind, lapply(j$from + 0:24, function(r) one_design(j$n, j$xi, r))); write.csv(z, paste0(j$file, ".part"), row.names = FALSE); file.rename(paste0(j$file, ".part"), j$file); "ok" }, error = function(e) conditionMessage(e)), chunk.size = 1)
  parallel::stopCluster(cl); print(table(unlist(st))); print(Sys.time() - t0)
  D <- do.call(rbind, lapply(list.files(out, "^n.*csv$", full.names = TRUE), read.csv)); k <- c("net", "sz", "szp", "proj", "projp", "spark")
  T <- aggregate(D[k], D[c("xi", "n")], function(v) if (all(is.na(v))) NA else round(mean(v <= .05), 3)); T$sets <- aggregate(D$r, D[c("xi", "n")], length)$x; print(T); write.csv(T, file.path(out, "rates.csv"), row.names = FALSE)
}
