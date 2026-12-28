# global_test_scaled.R -- the global test of all products of two covariates on centred and scaled covariates, for every binary data set.
#
# The manual of globaltest (section 4.4.3) advises to centre and scale the covariates before gtLI, or to set standardize = TRUE; without it a few products
# carry the whole statistic. The first runs of the paper (global_test.R, published_tests_new_kinds.R, other_designs.R) called gtLI on the covariates as they were.
#
# Usage: Rscript global_test_scaled.R <folder with *.pack> out=<folder> [workers=4] [raw=no] [files=Inf]
#   raw=yes computes the test on the covariates as they are as well (p_raw), to compare it with the stored p-values.
# One csv for each pack file: file, i, n, p, p_gtlis, p_raw, sec. NA: one covariate only, or a test that needed more than 60 seconds.
args <- commandArgs(TRUE); kv <- strsplit(args[-1], "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1))
opt <- function(k, def) if (k %in% names(A)) A[[k]] else def

read_binary <- function(f) {                                                  # the binary data sets with a fit in a pack file
  con <- file(f, "rb"); on.exit(close(con)); out <- list()
  repeat {
    i <- readBin(con, "integer", 1, size = 4, endian = "little"); if (!length(i)) break
    h <- readBin(con, "integer", 10, size = 4, endian = "little"); stopifnot(h[1] == 20261211L); readBin(con, "double", h[9], size = 8, endian = "little")
    if (h[8] != 0L) next
    X <- matrix(readBin(con, "double", h[3] * h[5], size = 8, endian = "little"), h[3]); y <- readBin(con, "integer", h[3], size = 1); readBin(con, "double", h[6], size = 8, endian = "little")
    if (h[4] == 2L) out[[length(out) + 1L]] <- list(i = i, X = X, y = y - 1L)
  }
  out
}
interactions_p <- function(X, y) {
  colnames(X) <- paste0("x", seq_len(ncol(X))); dat <<- data.frame(X, y = y == 1)        # the package evaluates the call of the model again
  fit <<- suppressWarnings(glm(y ~ ., binomial, data = dat)); setTimeLimit(elapsed = 60, transient = TRUE); on.exit(setTimeLimit())
  tryCatch(as.numeric(p.value(suppressWarnings(gtLI(fit))))[1], error = function(e) NA_real_)
}
one_file <- function(f, dir, raw) {
  o <- file.path(dir, sub("pack$", "csv", basename(f))); S <- read_binary(f)
  r <- lapply(S, function(d) { t0 <- proc.time()[[3]]; more <- ncol(d$X) > 1
    data.frame(file = sprintf("d%08d.bin", d$i), i = d$i, n = nrow(d$X), p = ncol(d$X), p_gtlis = if (more) interactions_p(scale(d$X), d$y) else NA_real_,
               p_raw = if (more && raw) interactions_p(d$X, d$y) else NA_real_, sec = round(proc.time()[[3]] - t0, 3)) })
  r <- if (length(r)) do.call(rbind, r) else data.frame(file = character(0), i = integer(0), n = integer(0), p = integer(0), p_gtlis = numeric(0), p_raw = numeric(0), sec = numeric(0))
  write.csv(r, paste0(o, ".part"), row.names = FALSE); file.rename(paste0(o, ".part"), o); nrow(r)
}

dir <- opt("out", "globaltest"); dir.create(dir, recursive = TRUE, showWarnings = FALSE); f <- sort(list.files(args[1], "\\.pack$", full.names = TRUE)); f <- head(f, as.numeric(opt("files", "Inf")))
f <- f[!file.exists(file.path(dir, sub("pack$", "csv", basename(f))))]; cat(format(Sys.time()), args[1], length(f), "files to do\n"); if (!length(f)) quit("no")
cl <- parallel::makeCluster(as.integer(opt("workers", "4"))); parallel::clusterExport(cl, c("read_binary", "interactions_p"))
invisible(parallel::clusterEvalQ(cl, { Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1"); .libPaths(c("", .libPaths())); suppressMessages(library(globaltest)); invisible(try(tools::psnice(value = 15), silent = TRUE)); NULL }))
t0 <- Sys.time(); n <- parallel::parLapplyLB(cl, f, one_file, dir = dir, raw = opt("raw", "no") == "yes", chunk.size = 1); parallel::stopCluster(cl); cat(sum(unlist(n)), "binary data sets, ", format(Sys.time() - t0), "\n")
