# compact_files.R -- makes the data sets of the paper again from their seeds and stores them without refits, for fixed_places_kernels.py.
#
# Usage: Rscript compact_files.R <pool> lists=<folder> out=<folder> [workers=4] [first=N] [K=2|ord] [sets=<file.rds>]
#   pool, lists, K, sets as in published_test_discrete.R, whose functions make the sets.
# Every block of 200 sets becomes one file <out>/<pool>/b<number>.pack: the records of simulate_basic.R (layout version 2) one behind the other,
# with zeros in the meta fields that are not needed (only dseed, n, K, p, fp_y, fp_x and fit_ok are filled), and the number of the set in front.

args <- commandArgs(TRUE); pool <- args[1]; kv <- strsplit(args[-1], "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1)); opt <- function(k, def) if (k %in% names(A)) A[[k]] else def
here <- function() { a <- grep("^--file=", commandArgs(FALSE), value = TRUE); dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) }
HOME_N <- here(); Sys.setenv(GOF_CODE = HOME_N); NMETA <- 25L + 7L + 7L + 15L + 15L                       # number of meta fields of the layout
AT <- c(dseed = 1, n = 8, K = 9, p = 10, fp_y = 11, fp_x = 12, fit_ok = 25)

pack <- function(con, i, d, K) {
  X <- as.matrix(d$X); f <- fit_cum(onehot(d$y, K), X); ok <- isTRUE(f$ok); n <- length(d$y); p <- ncol(X); q <- K - 1L + p; m <- numeric(NMETA)
  m[AT] <- c(d$ds, n, K, p, sum(d$y * seq_along(d$y)), sum(X), as.integer(ok))
  writeBin(as.integer(i), con, size = 4, endian = "little"); writeBin(as.integer(c(20261211L, 2L, n, K, p, q, 0L, if (ok) 0L else 1L, NMETA, 0L)), con, size = 4, endian = "little"); writeBin(m, con, size = 8, endian = "little")
  if (ok) { writeBin(as.double(X), con, size = 8, endian = "little"); writeBin(as.integer(d$y), con, size = 1L); writeBin(as.double(f$psi), con, size = 8, endian = "little") }
  ok
}
block_n <- function(k, ch, files, pool, saved) {
  con <- file(paste0(files[k], ".part"), "wb"); n <- 0L; bad <- 0L
  r <- tryCatch({ for (j in seq_len(nrow(ch[[k]]))) { i <- ch[[k]]$i[j]; d <- if (saved) SAVED[[as.character(i)]] else make_set(pool, i); if (!pack(con, i, d, ch[[k]]$K[j])) bad <- bad + 1L; n <- n + 1L }; "ok" }, error = function(e) paste("set", i, conditionMessage(e)))
  close(con); if (r == "ok") file.rename(paste0(files[k], ".part"), files[k]); c(r, n, bad)
}

source(file.path(HOME_N, "published_test_discrete.R")); out <- opt("out", "sets"); lists <- normalizePath(opt("lists", "."), winslash = "/"); what <- opt("K", "all"); sets <- opt("sets", ""); dir <- file.path(out, if (what == "all") pool else paste0(pool, "_", what))
dir.create(dir, recursive = TRUE, showWarnings = FALSE); dll <- normalizePath(build_disc(out), winslash = "/"); L <- read.csv(file.path(lists, paste0("disc_", pool, ".csv"))); if (what == "2") L <- L[L$K == 2, ]; if (what == "ord") L <- L[L$K > 2, ]
set.seed(1, "Mersenne-Twister", "Inversion", "Rejection"); L <- L[sample.int(nrow(L)), ]; L <- head(L, as.numeric(opt("first", "Inf"))); ch <- split(L[, c("i", "K")], (seq_len(nrow(L)) - 1L) %/% 200L); f <- file.path(dir, sprintf("b%05d.pack", as.integer(names(ch))))
todo <- which(!file.exists(f)); ch <- ch[todo]; f <- f[todo]; cat(format(Sys.time()), pool, what, nrow(L), "data sets,", length(ch), "blocks to do\n"); if (!length(ch)) quit("no")
cl <- parallel::makeCluster(as.integer(opt("workers", "4")), outfile = file.path(dir, "workers.log")); t0 <- Sys.time()
invisible(parallel::clusterCall(cl, function(code, pool, dll, lists, sets) { Sys.setenv(GOF_CODE = code); source(file.path(code, "published_test_discrete.R")); start_disc(code, pool, dll, lists, sets) }, HOME_N, pool, dll, lists, sets))
parallel::clusterExport(cl, c("pack", "NMETA", "AT")); st <- parallel::parLapplyLB(cl, seq_along(ch), block_n, ch = ch, files = f, pool = pool, saved = nzchar(sets), chunk.size = 1); parallel::stopCluster(cl)
S <- do.call(rbind, st); cat("blocks:", sum(S[, 1] == "ok"), "of", nrow(S), " sets:", sum(as.integer(S[, 2])), " without a fit:", sum(as.integer(S[, 3])), " ", format(Sys.time() - t0), "\n"); if (any(S[, 1] != "ok")) { print(head(S[S[, 1] != "ok", ], 5)); quit("no", status = 1) }
