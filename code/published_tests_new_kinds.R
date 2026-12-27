# published_tests_new_kinds.R -- the published tests on the data sets of simulate_new_kinds.py (new kinds of misfit), called as for the tables of the paper.
#
# Usage: Rscript published_tests_new_kinds.R <folder with *.pack (new_kinds_for_r.py)> out=<folder> [workers=4] [K=2|ord|all] [first=Inf]
# BAGofT needs about a minute for one set and runs apart: bagoft=only, on a random part (first=N).
# Binary models: hl, lecessie, proj and projp (projection test with raw and Pearson residuals), grp, gtps, gtks, gtli, stukel, sz, szp, spark, giviti, mccg, bagoft, ygn.
# Ordinal models: po, brant, lipsitz, hlord, ygn. Every test keeps its own reference distribution; the seeds follow published_tests_added.R. One csv for 20 sets, a finished one is skipped.
args <- commandArgs(TRUE); kv <- strsplit(args[-1], "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1)); opt <- function(k, def) if (k %in% names(A)) A[[k]] else def
here <- function() { a <- grep("^--file=", commandArgs(FALSE), value = TRUE); dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) }
HOME_R <- here(); Sys.setenv(GOF_CODE = HOME_R)

read_packs <- function(files, want) {
  out <- list()
  for (f in files) {
    con <- file(f, "rb")
    repeat {
      i <- readBin(con, "integer", 1, size = 4, endian = "little"); if (!length(i)) break
      h <- readBin(con, "integer", 10, size = 4, endian = "little"); m <- readBin(con, "double", h[9], size = 8, endian = "little"); n <- h[3]; K <- h[4]; p <- h[5]
      X <- matrix(readBin(con, "double", n * p, size = 8, endian = "little"), n); y <- readBin(con, "integer", n, size = 1); readBin(con, "double", h[6], size = 8, endian = "little")
      if (want == "all" || (want == "2") == (K == 2L)) out[[length(out) + 1L]] <- list(i = i, y = y, X = X, ds = m[1], K = K)
    }
    close(con)
  }
  out
}
start_rivals <- function(code, dll_proj, dll_pub, dll_bag, dll_disc) {
  Sys.setenv(GOF_CODE = code, OMP_NUM_THREADS = "1"); .libPaths(.libPaths())
  source(file.path(code, "projection_pearson.R")); source(file.path(code, "engine.R")); source(file.path(code, "published_tests.R")); source(file.path(code, "published_tests_added.R")); source(file.path(code, "bagoft_c.R")); source(file.path(code, "published_test_discrete.R")); rivals_init()
  t <- parse(file.path(code, "known_misfit_simulate.R")); k <- vapply(t, function(e) is.call(e) && length(e) == 3 && identical(e[[2]], as.name("stukel_score")), TRUE); eval(t[[which(k)]], globalenv())
  suppressMessages(library(globaltest)); for (d in c(dll_proj, dll_pub, dll_bag, dll_disc)) dyn.load(d); invisible(try(tools::psnice(value = 15), silent = TRUE)); NULL
}
all_published <- function(d, only_bagoft = FALSE) {
  X <- d$X; colnames(X) <- paste0("x", seq_len(ncol(X))); K <- d$K; Y <- onehot(d$y, K); f <- fit_cum(Y, X); out <- list(); why <- ""
  one <- function(name, e) out[[name]] <<- tryCatch(suppressWarnings(as.numeric(e)[1]), error = function(err) { why <<- paste(why, name, gsub("[,\"\r\n]+", " ", conditionMessage(err))); NA_real_ })
  if (only_bagoft) return(data.frame(i = d$i, n = length(d$y), K = K, p = ncol(X), fit_ok = as.integer(isTRUE(f$ok)), p_bagoft = if (isTRUE(f$ok)) tryCatch(as.numeric(with_seed_mt(seed_rival(d$ds, 3), function() bagoft(d$y - 1L, X))), error = function(e) NA_real_) else NA_real_))
  if (isTRUE(f$ok)) {
    r <- rivals_inline(d$y, Y, X, f); for (t in if (K == 2L) c("hl", "lecessie") else c("po", "brant", "lipsitz", "hlord")) out[[t]] <- r[[paste0("p_", t)]]
    one("ygn", with_seed_mt(seed_rival(d$ds, 1), function() yang_test(d$y, X, f$psi, K)$p))
    if (K == 2L) {
      y01 <- d$y - 1L; b <- c(-f$psi[1], f$psi[-1])
      p <- tryCatch(with_seed_mt(seed_rival(d$ds, 1), function() projection_both(y01, X, b)$p), error = function(e) c(NA, NA)); out$proj <- p[[1]]; out$projp <- p[[2]]
      out$grp <- rivals_slow(d$y, X, d$ds, "grp")[["p_grp"]]
      dat <<- data.frame(X, y = y01 == 1); fit <<- suppressWarnings(glm(y ~ ., binomial, data = dat)); num <- colnames(X)[apply(X, 2, function(v) length(unique(v)) > 2)]
      if (length(num)) one("gtps", p.value(gtPS(fit, covs = num))) else out$gtps <- NA
      one("gtks", p.value(gtKS(fit))); if (ncol(X) > 1) one("gtli", p.value(gtLI(fit))) else out$gtli <- NA
      one("stukel", stukel_score(y01, X, f)[["p"]])
      s <- tryCatch(with_seed_mt(seed_rival(d$ds, 1), function() stute_zhu(y01, X, b)$p), error = function(e) c(NA, NA)); out$sz <- s[[1]]; out$szp <- s[[2]]
      one("spark", with_seed_mt(seed_rival(d$ds, 0), function() spark(y01, X, b))); one("giviti", giviti(y01, X, b)); one("mccg", mccullagh(y01, X, b))
    }
  }
  nm <- if (K == 2L) c("hl", "lecessie", "proj", "projp", "grp", "gtps", "gtks", "gtli", "stukel", "sz", "szp", "spark", "giviti", "mccg", "ygn") else c("po", "brant", "lipsitz", "hlord", "ygn")
  v <- vapply(nm, function(k) if (is.null(out[[k]])) NA_real_ else as.numeric(out[[k]]), 0)
  cbind(data.frame(i = d$i, n = length(d$y), K = K, p = ncol(X), fit_ok = as.integer(isTRUE(f$ok))), setNames(as.data.frame(as.list(v)), paste0("p_", nm)), why = why)
}

source(file.path(HOME_R, "projection_pearson.R")); dll_proj <- normalizePath(build(file.path(tempdir(), "a")), winslash = "/")
source(file.path(HOME_R, "published_tests_added.R")); dll_pub <- normalizePath(build(file.path(tempdir(), "b")), winslash = "/"); source(file.path(HOME_R, "bagoft_c.R")); dll_bag <- normalizePath(build_bagoft(file.path(tempdir(), "c")), winslash = "/")
source(file.path(HOME_R, "published_test_discrete.R")); dll_disc <- normalizePath(build_disc(file.path(tempdir(), "d")), winslash = "/")
opt <- function(k, def) if (k %in% names(A)) A[[k]] else def; want <- opt("K", "all"); bag <- opt("bagoft", "no") == "only"; size <- if (bag) 1L else 20L; dir <- file.path(opt("out", "rivals"), if (bag) "bagoft" else if (want == "2") "binary" else if (want == "ord") "ordinal" else "all"); dir.create(dir, recursive = TRUE, showWarnings = FALSE)
S <- read_packs(sort(list.files(args[1], "\\.pack$", full.names = TRUE)), want); set.seed(1); S <- S[sample.int(length(S))]; S <- head(S, as.numeric(opt("first", "Inf"))); ch <- split(S, (seq_along(S) - 1L) %/% size); f <- file.path(dir, sprintf("c%05d.csv", as.integer(names(ch)))); todo <- which(!file.exists(f)); ch <- ch[todo]; f <- f[todo]
cat(format(Sys.time()), length(S), "data sets,", length(ch), "blocks to do\n"); if (!length(ch)) quit("no")
cl <- parallel::makeCluster(as.integer(opt("workers", "4")), outfile = file.path(dir, "workers.log")); t0 <- Sys.time(); parallel::clusterExport(cl, c("start_rivals", "all_published")); invisible(parallel::clusterCall(cl, start_rivals, HOME_R, dll_proj, dll_pub, dll_bag, dll_disc))
st <- parallel::clusterMap(cl, function(d, f, bag) { r <- do.call(rbind, lapply(d, function(s) tryCatch(all_published(s, bag), error = function(e) { cat(s$i, conditionMessage(e), "\n"); NULL }))); if (NROW(r) < length(d)) return("incomplete"); write.csv(r, paste0(f, ".part"), row.names = FALSE); file.rename(paste0(f, ".part"), f); "ok" }, ch, f, MoreArgs = list(bag = bag), .scheduling = "dynamic")
parallel::stopCluster(cl); print(table(unlist(st))); print(Sys.time() - t0)
