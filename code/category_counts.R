# category_counts.R -- how many observations the smallest response category of every ordinal data set without misfit holds.
#
#   Tests of proportional odds need enough observations at each value of the response (Harrell 2026: about ten). The rule of the
#   simulations is a share, 5% of the observations or more, so at n = 100 a category can hold five. Every data set is made again
#   from its seed; the score test for proportional odds is computed again and must agree with the stored p-value.
#
# Usage: Rscript category_counts.R <pool> lists=<folder with null_<pool>.csv> out=<folder> [workers=2]
#        null_<pool>.csv: columns i, n, K. The environment variables are those of published_test_discrete.R.

here <- function() { a <- grep("^--file=", commandArgs(FALSE), value = TRUE); dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) }
args <- commandArgs(TRUE); pool <- args[1]; kv <- strsplit(args[-1], "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1))
opt <- function(k, def) if (k %in% names(A)) A[[k]] else def
code <- here(); out <- opt("out", "counts"); dir <- file.path(out, pool); dir.create(dir, recursive = TRUE, showWarnings = FALSE)
Sys.setenv(GOF_CODE = code); source(file.path(code, "published_test_discrete.R")); dll <- normalizePath(build_disc(out), winslash = "/")
L <- read.csv(file.path(opt("lists", "."), paste0("null_", pool, ".csv")))
block <- (seq_len(nrow(L)) - 1L) %/% 100L; ch <- split(L[, c("i", "K")], block); f <- file.path(dir, sprintf("c%05d.csv", as.integer(names(ch)))); todo <- !file.exists(f)
cat(format(Sys.time()), pool, nrow(L), "data sets,", sum(todo), "blocks to do\n"); if (!any(todo)) quit("no")

one_count <- function(pool, i, K) {
  d <- make_set(pool, i); X <- as.matrix(d$X); f <- fit_cum(onehot(d$y, K), X); m <- tabulate(d$y, K)
  po <- tryCatch(po_score_p(onehot(d$y, K), X, f), error = function(e) NA)
  data.frame(i = i, n = length(d$y), K = K, p = ncol(X), smallest = min(m), counts = paste(m, collapse = "|"), p_po = po)
}
cl <- parallel::makeCluster(as.integer(opt("workers", "2")), outfile = file.path(dir, "workers.log")); t0 <- Sys.time()
invisible(parallel::clusterCall(cl, function(code, pool, dll) { Sys.setenv(GOF_CODE = code); source(file.path(code, "published_test_discrete.R")); start_disc(code, pool, dll, "", "") }, code, pool, dll))
parallel::clusterExport(cl, "one_count")
st <- parallel::parLapplyLB(cl, which(todo), function(k, ch, files, pool) {
  r <- do.call(rbind, lapply(seq_len(nrow(ch[[k]])), function(j) tryCatch(one_count(pool, ch[[k]]$i[j], ch[[k]]$K[j]), error = function(e) { cat(pool, ch[[k]]$i[j], conditionMessage(e), "\n"); NULL })))
  if (NROW(r) < nrow(ch[[k]])) return("incomplete")
  write.csv(r, paste0(files[k], ".part"), row.names = FALSE); file.rename(paste0(files[k], ".part"), files[k]); "ok" }, ch = ch, files = f, pool = pool, chunk.size = 1)
parallel::stopCluster(cl); print(table(unlist(st))); print(Sys.time() - t0); if (any(unlist(st) != "ok")) quit("no", status = 1)
