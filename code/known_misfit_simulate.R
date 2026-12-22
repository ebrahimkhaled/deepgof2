# known_misfit_simulate.R -- known misfit in real data. Subsamples of real data sets with their real
# outcomes, written in the file layout of simulate_basic.R, so that any network can score them later. Two pools:
#   L1   the simple main-effects model of every data set (the published analysis corrects it): detection rate
#   L2   the corrected model of the same subsample, where the correction is a column of the design
# The same rows are used for both pools. Every file holds the design, the outcome, the fit and 199 bootstrap refits.
#
# Usage: Rscript known_misfit_simulate.R <mode> key=value ...
#   sets                          data sets -> <KNOWN_DATA>/sets/<name>.rds and sets.rds; SETS, ADEQUACY, PRACTICE (full data)
#   tasks  M= S1= S2= S4= S8= FULL=   task tables TASKS_L1.csv, TASKS_L2.csv; M subsamples per cell, the first S of them
#                                 also get the slow rivals (S1 at n = 100, S2 at 200, S4 at 400, S8 at 800); FULL repeats
#                                 of the whole data set for sets with N <= 800 (new refits each time, for the network)
#   time   workers= reps=         running times on simulated outcomes (no test result is kept)
#   pool   pool=L1|L2 workers= [upto=R] [cells=a,b,..]   fit, refits, quick rivals, decision effect (subsamples 1..R)
#   slow   pool=L1|L2 workers= [upto=R] [cells=...]      projection.gof and GRPtest -> <KNOWN_DATA>/p2/<pool>_main/
#   whole  workers=               every published test on all N rows of every set, both models -> WHOLE_known.csv
# Every mode resumes: a finished file is skipped. Files are written as .part and renamed. Errors are caught per task.
# Paths: KNOWN_DATA (data root), KNOWN_RES (results folder), R_LIBS (private library with Hmisc 5.2-5 for rms).
#
# Seeds. Cell c of a pool holds subsamples r = 1, 2, ...; the task number is i = 1000 (c - 1) + r, so M can grow later
# without moving a seed. Rows: 1.82e9 + i of pool L1 (pool L2 uses the rows of the matching L1 task). Refits: 1.81e9 + i
# (L1) and 1.815e9 + i (L2). The L'Ecuyer state is reset before every set.seed. Rivals with random numbers run under
# Mersenne-Twister with a seed of their own (published_tests.R).
#
# Published tests: those of simulate_textbook.R and the score test of Stukel (1988). The side file of a task holds
# the Stukel test, the likelihood-ratio test of the named term (a reference: it knows what is missing), the rows drawn
# and, in L1, the decision effect.

this_dir_l <- function() {
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) else getwd()
}
CODE_L <- Sys.getenv("GOF_CODE"); if (!nzchar(CODE_L)) { CODE_L <- this_dir_l(); Sys.setenv(GOF_CODE = CODE_L) }
source(file.path(CODE_L, "simulate_textbook.R")); source(file.path(CODE_L, "known_misfit_data.R"))
DATA_L <- Sys.getenv("KNOWN_DATA"); RES_L <- Sys.getenv("KNOWN_RES")
POOL_L <- c(L1 = 31, L2 = 32); N_FULL <- 800L
dseed_l <- function(pool, i) c(L1 = 1.81e9, L2 = 1.815e9)[[pool]] + i
rseed_l <- function(i1) 1.82e9 + i1
path_l <- function(sub, i, ext) file.path(DATA_L, "p2", sub, sprintf("d%08d.%s", i, ext))
now <- function() proc.time()[["elapsed"]]
seed_lecuyer <- function(s) { RNGkind("L'Ecuyer-CMRG"); set.seed(s) }
design_l <- function(S, pool) if (pool == "L1") S$X else S$X2
write_row <- function(row, g) {
  dir.create(dirname(g), recursive = TRUE, showWarnings = FALSE)
  write.csv(row, paste0(g, ".part"), row.names = FALSE); file.rename(paste0(g, ".part"), g)
}

## Stukel (1988): joint score test of the two added columns, eta^2/2 where eta >= 0 and -eta^2/2 where eta < 0
stukel_score <- function(y01, X, fit0) {
  q <- length(fit0$psi); eta <- drop(X %*% fit0$psi[-1]) - fit0$psi[1]; pr <- plogis(eta); w <- pr * (1 - pr); Xi <- cbind(1, X)
  Z <- cbind(0.5 * eta^2 * (eta >= 0), -0.5 * eta^2 * (eta < 0)); Z <- Z[, colSums(Z != 0) > 0, drop = FALSE]
  U <- drop(crossprod(Z, y01 - pr)); ZX <- crossprod(Z * w, Xi)
  V <- crossprod(Z * w, Z) - ZX %*% solve(crossprod(Xi * w, Xi), t(ZX))
  if (ncol(Z) == 2 && rcond(cov2cor(V)) < 1e-10) return(c(p = NA, df = 2))
  s <- drop(crossprod(U, solve(V, U))); c(p = pchisq(s, ncol(Z), lower.tail = FALSE), df = ncol(Z))
}

## the test that knows the missing term: likelihood ratio of the named terms, or of the link family for the beetles
term_test <- function(S, idx, y, Y, X, fit0) {
  r <- if (!is.null(S$Z)) lr_test(Y, X, S$Z[idx, , drop = FALSE], fit0$ll) else if (S$kind == "link") aranda_ordaz(as.integer(y == 2L), X[, 1]) else NULL
  if (is.null(r)) c(p = NA, df = NA) else c(p = r[["p"]], df = r[["df"]])
}

## Decision effect of one subsample. Both models are fitted to the n rows and predict the event for all N rows; a row is
## in class 1 when its probability is at least the event rate t of the full data. diff: share of rows whose class differs
## between the two models. err0, err1: share whose class differs from that of the corrected model fitted to all N rows.
decision <- function(S, idx, y, Y, X, fit0) {
  out <- c(th_ok = NA, diff = NA, err0 = NA, err1 = NA, gap = NA, mae0 = NA, mae1 = NA)
  if (is.null(S$ref)) return(out)
  if (!is.null(S$X2)) { f <- fit_cum(Y, S$X2[idx, , drop = FALSE]); ok <- isTRUE(f$ok); p1 <- if (ok) prob_cum(f$psi, S$K, S$X2, S$cut) }
  else { f <- fit_alt(S$alt, y, Y, X); ok <- isTRUE(f$ok); p1 <- if (ok) prob_alt(f, S$X, S$cut) }
  out[["th_ok"]] <- as.numeric(ok); if (!ok) return(out)
  p0 <- prob_cum(fit0$psi, S$K, S$X, S$cut); t <- S$rate; c0 <- p0 >= t; c1 <- p1 >= t; cr <- S$ref >= t
  out[-1] <- c(mean(c0 != c1), mean(c0 != cr), mean(c1 != cr), mean(abs(p0 - p1)), mean(abs(p0 - S$ref)), mean(abs(p1 - S$ref)))
  out
}

## fit, refits, quick rivals and the side results of one subsample under one model
analyse <- function(S, pool, idx, y, ds, B = B_EVAL) {
  X <- design_l(S, pool)[idx, , drop = FALSE]; colnames(X) <- paste0("x", seq_len(ncol(X)))
  K <- S$K; Y <- onehot(y, K); t0 <- now(); fit0 <- fit_cum(Y, X); ok <- isTRUE(fit0$ok)
  m <- c(fit_ok = as.numeric(ok), t_data_fit = now() - t0)
  side <- data.frame(why = if (ok) "" else fit0$why, p_stukel = NA, df_stukel = NA, p_term = NA, df_term = NA, th_ok = NA, diff = NA,
                     err0 = NA, err1 = NA, gap = NA, mae0 = NA, mae1 = NA)
  if (!ok) return(list(ok = FALSE, m = m, side = side))
  seed_lecuyer(ds); r <- draw_refits(fit0, X, K, B)
  m <- c(m, boot_missing = r$miss, boot_redraws = r$redraws, t_boot = r$t)
  t1 <- now(); rv <- rivals_inline_e(y, Y, X, fit0); m <- c(m, rv, t_rivals = now() - t1)
  try1 <- function(e, fail) tryCatch(suppressWarnings(keep_rng(e)), error = function(err) fail)
  if (K == 2L) side[c("p_stukel", "df_stukel")] <- try1(stukel_score(as.integer(y == 2L), X, fit0), c(NA, NA))
  if (pool == "L1") {
    side[c("p_term", "df_term")] <- try1(term_test(S, idx, y, Y, X, fit0), c(NA, NA))
    side[c("th_ok", "diff", "err0", "err1", "gap", "mae0", "mae1")] <- try1(decision(S, idx, y, Y, X, fit0), rep(NA, 7))
  }
  list(ok = TRUE, m = m, side = side, X = X, psi = fit0$psi, blocks = r$blocks)
}

meta_l <- function(S, pool, ds, n) {
  X <- design_l(S, pool); bin <- (if (pool == "L1") S$type else S$type2) == "bin"; p <- ncol(X)
  m <- setNames(rep(NaN, length(META)), META)
  m[c("dseed", "part", "pool", "n", "K", "p", "forced", "nbin", "car1", "car2", "nclamp", "boot_kind")] <-
    c(ds, 2, POOL_L[[pool]], n, S$K, p, 0, sum(bin), 0, 0, 0, 0)
  ff <- pp <- rep(0, PMAX_META); ff[seq_len(p)] <- ifelse(bin, FAM_CODE[["bernoulli"]], 0); pp[seq_len(p)] <- seq_len(p)
  m[paste0("fam_", seq_len(PMAX_META))] <- ff; m[paste0("perm_", seq_len(PMAX_META))] <- pp
  m
}

## The rows of a subsample, in random order. draw_rows (simulate_textbook.R) returns them in the order of the data file. Some files are
## sorted by the outcome (tables written out row by row, PSID1976), and two published tests, Lipsitz and the ordinal
## Hosmer-Lemeshow test, put tied fitted values into groups by row order: with the file order they reject for that reason alone.
rows_l <- function(S, tk) { seed_lecuyer(tk$rseed); idx <- draw_rows(S, tk$n); idx <- idx[sample.int(length(idx))]; list(idx = idx, state = .Random.seed[2]) }

one_task_l <- function(pool, tk) {
  f <- path_l(pool, tk$i, "bin"); if (file.exists(f)) return("skip")
  S <- SETS[[tk$set]]; m <- meta_l(S, pool, tk$dseed, tk$n)
  tryCatch({
    d <- rows_l(S, tk); idx <- d$idx; y <- S$y[idx]
    m[c("fp_y", "fp_x", "fp_rng")] <- c(sum(y * seq_along(y)), sum(design_l(S, pool)[idx, ]), d$state)
    check_fp(m[["fp_y"]], m[["fp_x"]], tk$dseed, m[["fp_rng"]])
    a <- analyse(S, pool, idx, y, tk$dseed); m[names(a$m)] <- a$m
    m[["boot_kind"]] <- as.numeric(a$ok)
    row <- data.frame(file = basename(f), i = tk$i, set = tk$set, n = tk$n, rep = tk$rep, full = tk$full, dseed = tk$dseed, rseed = tk$rseed,
                      fp_y = m[["fp_y"]], fp_x = m[["fp_x"]], fit_ok = m[["fit_ok"]], a$side, idx = paste(idx, collapse = " "))
    write_row(row, path_l(paste0(pool, "_side"), tk$i, "csv"))         # first the side file, then the data file
    write_set(f, m, if (a$ok) a$X, y, a$psi, if (a$ok) a$blocks else list(), as.integer(a$ok))
    if (a$ok) "ok" else "fit_fail"
  }, error = function(e) {
    if (inherits(e, "fp_repeat")) {
      dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE)
      cat(conditionMessage(e), "\n", file = file.path(dirname(f), "FINGERPRINT_FAIL.txt"), append = TRUE); stop(e)
    }
    m[["fit_ok"]] <- -1; write_set(f, m, NULL, NULL, NULL, list(), 0L, msg = conditionMessage(e)); "error"
  })
}

## projection.gof and GRPtest on the rows of a finished task (the rows are drawn again and checked against the file)
slow_task_l <- function(pool, tk) {
  f <- path_l(pool, tk$i, "bin"); g <- path_l(paste0(pool, "_main"), tk$i, "csv"); if (file.exists(g)) return("skip")
  if (!file.exists(f)) return("no file yet")
  tryCatch({
    m <- read_meta(f); if (!isTRUE(m[["fit_ok"]] == 1)) return("no fit")
    S <- SETS[[tk$set]]; idx <- rows_l(S, tk)$idx; y <- S$y[idx]; X <- design_l(S, pool)[idx, , drop = FALSE]; colnames(X) <- paste0("x", seq_len(ncol(X)))
    if (sum(y * seq_along(y)) != m[["fp_y"]] || abs(sum(X) - m[["fp_x"]]) > 1e-9) stop("the rows drawn again are not those of the file")
    rs <- rivals_slow(y, X, tk$dseed, SLOW_MAIN)
    write_row(data.frame(file = basename(f), i = tk$i, dseed = tk$dseed, n = tk$n, K = S$K, p = ncol(X), t(rs)), g); "ok"
  }, error = function(e) { write_row(data.frame(file = basename(f), i = tk$i, error = conditionMessage(e)), sub("csv$", "err.csv", g)); "error" })
}

## running times of one cell on simulated outcomes: rows of the data set, outcome from the model fitted to all rows
time_task_l <- function(tk) {
  S <- SETS[[tk$set]]; seed_lecuyer(1.825e9 + tk$i); idx <- draw_rows(S, tk$n); X <- design_l(S, tk$pool)
  psi <- if (tk$pool == "L1") S$psi0 else S$psi1; J <- S$K - 1L; e <- drop(X[idx, , drop = FALSE] %*% psi[-seq_len(J)])
  y <- 1L + rowSums(runif(tk$n) > plogis(matrix(psi[seq_len(J)], tk$n, J, byrow = TRUE) - e))
  t0 <- now(); a <- analyse(S, tk$pool, idx, y, 1.826e9 + tk$i); t1 <- now()
  s <- if (a$ok && S$K == 2L) rivals_slow(y, a$X, 1.826e9 + tk$i, SLOW_MAIN) else c(p_proj = NA, t_proj = NA, p_grp = NA, t_grp = NA)
  pk <- if (a$ok) c(a$m[grep("^p_", names(a$m))], stukel = a$side$p_stukel, p_proj = s[["p_proj"]], p_grp = s[["p_grp"]]) else NA
  data.frame(set = tk$set, pool = tk$pool, K = S$K, p = ncol(X), n = tk$n, rep = tk$rep, fit_ok = a$ok, t_quick = t1 - t0,
             t_boot = if (a$ok) a$m[["t_boot"]] else NA, t_proj = s[["t_proj"]], t_grp = s[["t_grp"]],
             missing = paste(sub("^p_", "", names(pk)[is.na(pk)]), collapse = " "))             # which tests gave no p-value
}

## every published test on the whole data set (no refits: the network takes the full-data cells of the pools), rows in random
## order; the two tests that depend on the order are computed in NORD random orders: p_ is the median, lo_ and hi_ the range
NORD <- 51L
whole_task_l <- function(tk) {
  g <- file.path(DATA_L, "p2", "WHOLE", paste0(tk$set, "_", tk$pool, ".csv")); if (file.exists(g)) return("skip")
  S <- SETS[[tk$set]]; ds <- 1.827e9 + tk$i; seed_lecuyer(ds); O <- replicate(NORD, sample.int(S$N)); o <- O[, 1]; y <- S$y[o]
  a <- analyse(S, tk$pool, o, y, ds, B = 0L); if (!a$ok) return("fit_fail")
  s <- if (S$K == 2L) rivals_slow(y, a$X, ds, SLOW_MAIN) else c(p_proj = NA, t_proj = NA, p_grp = NA, t_grp = NA)
  r <- c(lo_lipsitz = NA, hi_lipsitz = NA, rej_lipsitz = NA, lo_hlord = NA, hi_hlord = NA, rej_hlord = NA)
  if (S$K > 2L) { P <- apply(O, 2, function(k) { X <- design_l(S, tk$pool)[k, , drop = FALSE]; colnames(X) <- paste0("x", seq_len(ncol(X))); Y <- onehot(S$y[k], S$K)
      suppressWarnings(keep_rng(rivals_inline_e(S$y[k], Y, X, fit_cum(Y, X))))[c("p_lipsitz", "p_hlord")] })
    for (q in 1:2) { v <- P[q, is.finite(P[q, ])]; if (length(v)) { a$m[[rownames(P)[q]]] <- median(v); r[3 * (q - 1) + 1:3] <- c(min(v), max(v), mean(v <= 0.05)) } } }
  write_row(data.frame(set = tk$set, fam = S$fam, pool = tk$pool, N = S$N, K = S$K, p = ncol(a$X), t(a$m[grep("^p_", names(a$m))]), p_stukel = a$side$p_stukel,
                       df_stukel = a$side$df_stukel, p_term = a$side$p_term, df_term = a$side$df_term, t(s), t(r)), g); "ok"
}

worker_init_l <- function(code, data, res) {
  Sys.setenv(GOF_CODE = code, KNOWN_DATA = data, KNOWN_RES = res)
  source(file.path(code, "known_misfit_simulate.R"))
  SETS <<- readRDS(file.path(data, "sets.rds"))
  suppressMessages({ library(MASS); library(generalhoslem) })
  for (p in c("rms", "ebrahim.gof", "GRPtests")) if (!requireNamespace(p, quietly = TRUE)) stop("package ", p, " could not be loaded in a worker")
  ok <- tryCatch({ d <- data.frame(y = rep(0:1, 10), x1 = seq_len(20))
    is.finite(stats::residuals(rms::lrm(y ~ x1, data = d, x = TRUE, y = TRUE), type = "gof")[["P"]]) }, error = function(e) FALSE)
  if (!isTRUE(ok)) stop("rms::lrm fails in a worker: set R_LIBS to the private library with Hmisc 5.2-5")
  options(ranger.num.threads = 1)
  invisible(try(tools::psnice(value = 15), silent = TRUE)); NULL          # below-normal priority
}

cells_l <- function(SETS) {
  L1 <- do.call(rbind, lapply(SETS, function(S) data.frame(set = S$name, fam = S$fam, K = S$K, p = S$p, N = S$N, n = S$ns)))
  L2 <- do.call(rbind, lapply(SETS, function(S) if (length(S$ns2)) data.frame(set = S$name, fam = S$fam, K = S$K, p = S$p2, N = S$N, n = S$ns2)))
  F1 <- do.call(rbind, lapply(SETS, function(S) if (S$N <= N_FULL) data.frame(set = S$name, fam = S$fam, K = S$K, p = S$p, N = S$N, n = S$N)))
  F2 <- do.call(rbind, lapply(SETS, function(S) if (S$N <= N_FULL && !is.null(S$X2)) data.frame(set = S$name, fam = S$fam, K = S$K, p = S$p2, N = S$N, n = S$N)))
  f <- function(a, b) { x <- rbind(cbind(a, full = 0L), cbind(b, full = 1L)); rownames(x) <- NULL; cbind(cell = seq_len(nrow(x)), x) }
  list(L1 = f(L1, F1), L2 = f(L2, F2))
}

## ---------------------------------------------------------------- main
if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE); MODE <- args[1]
  kv <- strsplit(args[-1], "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1))
  arg <- function(k, def = NULL) if (k %in% names(A)) A[[k]] else if (!is.null(def)) def else stop("missing argument ", k, "=")
  if (!nzchar(DATA_L) || !nzchar(RES_L)) stop("set KNOWN_DATA and KNOWN_RES")
  dir.create(file.path(DATA_L, "sets"), recursive = TRUE, showWarnings = FALSE); dir.create(RES_L, recursive = TRUE, showWarnings = FALSE)
  start_cluster <- function(nw, log) { cl <- parallel::makeCluster(nw, outfile = file.path(DATA_L, log))
    invisible(parallel::clusterCall(cl, worker_init_l, CODE_L, DATA_L, RES_L)); cl }
  if (MODE == "sets") {
    S <- lapply(raw_sets(), prepare_l); sg <- function(x, d = 4) if (is.null(x) || is.na(x)) NA else signif(x, d)
    for (s in S) saveRDS(s[setdiff(names(s), c("Z", "psi0", "psi1", "prob0", "ref"))], file.path(DATA_L, "sets", paste0(s$name, ".rds")))
    saveRDS(lapply(S[vapply(S, `[[`, TRUE, "include")], function(s) s[setdiff(names(s), c("data", "raw", "ad"))]), file.path(DATA_L, "sets.rds"))
    tab <- do.call(rbind, lapply(S, function(s) data.frame(set = s$name, label = s$label, fam = s$fam, source = s$source, licence = s$licence, N = s$N, K = s$K,
      counts = paste(s$counts, collapse = "/"), p = s$p, p_corrected = s$p2, columns = paste(s$names, collapse = " "), columns_corrected = paste(s$names2, collapse = " "),
      named_term = s$term, kind = s$kind, LR = sg(s$test["LR"]), df = sg(s$test["df"]), p_term = sg(s$test["p"], 3), p_raw_back = if (is.null(s$back)) NA else sg(s$back["p"], 3),
      corrected_adequate = if (is.null(s$ad)) NA else s$ad$ok, p_joint = sg(s$ad$p_joint, 3), p_min_bonf = sg(s$ad$p_min_bonf, 3), worst = if (is.null(s$ad)) "" else s$ad$worst,
      p_link = sg(s$ad$p_link, 3), p_npo = sg(s$ad$p_npo, 3), event = s$event, cut = s$cut, threshold = round(s$rate, 4),
      class_change_full = if (is.null(s$ref)) NA else round(mean((s$prob0 >= s$rate) != (s$ref >= s$rate)), 6),
      n_simple = paste(s$ns, collapse = " "), n_corrected = paste(s$ns2, collapse = " "), include = s$include)))
    write.csv(tab, file.path(RES_L, "SETS_known.csv"), row.names = FALSE)
    ad <- do.call(rbind, lapply(S, function(s) if (!is.null(s$ad$one)) cbind(set = s$name, s$ad$one))); ad$LR <- signif(ad$LR, 4); ad$p <- signif(ad$p, 3)
    write.csv(ad, file.path(RES_L, "ADEQUACY_known.csv"), row.names = FALSE)
    write.csv(do.call(rbind, lapply(S, practice)), file.path(RES_L, "PRACTICE_known.csv"), row.names = FALSE)
    print(tab[, c("set", "N", "K", "p", "p_corrected", "counts", "p_term", "corrected_adequate", "threshold", "n_simple", "n_corrected", "include")], row.names = FALSE)
  } else if (MODE == "tasks") {
    C <- cells_l(readRDS(file.path(DATA_L, "sets.rds"))); M <- as.integer(arg("M")); FULL <- as.integer(arg("FULL", "10"))
    Sn <- c(`100` = as.integer(arg("S1", M)), `200` = as.integer(arg("S2", M)), `400` = as.integer(arg("S4", M)), `800` = as.integer(arg("S8", M)))
    for (pool in names(C)) {
      ce <- C[[pool]]; write.csv(ce, file.path(RES_L, paste0("CELLS_", pool, ".csv")), row.names = FALSE)
      tt <- do.call(rbind, lapply(seq_len(nrow(ce)), function(k) data.frame(i = 1000L * (k - 1L) + seq_len(if (ce$full[k]) FULL else M), ce[k, ], rep = seq_len(if (ce$full[k]) FULL else M), row.names = NULL)))
      m <- match(paste(tt$set, tt$n, tt$full), paste(C$L1$set, C$L1$n, C$L1$full)); stopifnot(!anyNA(m))
      tt <- data.frame(i = tt$i, file = sprintf("d%08d.bin", tt$i), tt[, c("set", "fam", "K", "p", "N", "n")], type = "real", rep = tt$rep, cell = tt$cell, full = tt$full,
                       slow = as.integer(tt$K == 2 & tt$full == 0 & tt$rep <= Sn[as.character(tt$n)]), dseed = sprintf("%.0f", dseed_l(pool, tt$i)),
                       rseed = sprintf("%.0f", rseed_l(1000 * (m - 1) + tt$rep)))
      write.csv(tt, file.path(RES_L, paste0("TASKS_", pool, ".csv")), row.names = FALSE)
      cat(pool, ":", nrow(ce), "cells,", nrow(tt), "tasks,", sum(tt$slow), "with the slow rivals\n"); print(table(tt$set, tt$n))
    }
  } else if (MODE == "time") {
    C <- cells_l(readRDS(file.path(DATA_L, "sets.rds"))); R <- as.integer(arg("reps", "2"))
    tt <- do.call(rbind, lapply(names(C), function(p) cbind(pool = p, C[[p]][C[[p]]$full == 0, ]))); tt <- do.call(rbind, lapply(seq_len(R), function(r) cbind(tt, rep = r)))
    tt$i <- seq_len(nrow(tt)); tl <- lapply(seq_len(nrow(tt)), function(r) as.list(tt[r, ])); cl <- start_cluster(as.integer(arg("workers")), "workers_time.log")
    t0 <- Sys.time(); st <- parallel::parLapplyLB(cl, tl, function(tk) tryCatch(time_task_l(tk), error = function(e) data.frame(set = tk$set, pool = tk$pool, K = tk$K, p = tk$p,
      n = tk$n, rep = tk$rep, fit_ok = NA, t_quick = NA, t_boot = NA, t_proj = NA, t_grp = NA, missing = conditionMessage(e))), chunk.size = 1)
    parallel::stopCluster(cl); st <- do.call(rbind, st); write.csv(st, file.path(RES_L, "TIMES_known.csv"), row.names = FALSE); print(Sys.time() - t0); print(st, digits = 3)
  } else if (MODE == "whole") {
    SETS <- readRDS(file.path(DATA_L, "sets.rds")); tt <- do.call(rbind, lapply(SETS, function(S) data.frame(set = S$name, pool = c("L1", if (!is.null(S$X2)) "L2"), N = S$N, K = S$K)))
    tt$i <- seq_len(nrow(tt)); o <- order(tt$K > 2, -tt$N); tl <- lapply(o, function(r) as.list(tt[r, ])); cl <- start_cluster(as.integer(arg("workers")), "workers_whole.log"); t0 <- Sys.time()
    st <- parallel::parLapplyLB(cl, tl, function(tk) tryCatch(whole_task_l(tk), error = function(e) paste("error:", tk$set, tk$pool, conditionMessage(e))), chunk.size = 1)
    parallel::stopCluster(cl); print(table(unlist(st))); print(Sys.time() - t0); f <- file.path(DATA_L, "p2", "WHOLE", paste0(tt$set, "_", tt$pool, ".csv"))
    w <- do.call(rbind, lapply(f[file.exists(f)], read.csv)); write.csv(w, file.path(RES_L, "WHOLE_known.csv"), row.names = FALSE); print(w, digits = 3)
  } else if (MODE %in% c("pool", "slow")) {
    POOL <- arg("pool"); tt <- read.csv(file.path(RES_L, paste0("TASKS_", POOL, ".csv")), stringsAsFactors = FALSE)
    tt <- tt[tt$rep <= as.integer(arg("upto", "1000000")), ]
    if ("cells" %in% names(A)) tt <- tt[tt$cell %in% as.integer(strsplit(A[["cells"]], ",")[[1]]), ]
    if (MODE == "slow") tt <- tt[tt$slow == 1, ]
    sub <- if (MODE == "slow") paste0(POOL, "_main") else POOL; ext <- if (MODE == "slow") "csv" else "bin"
    tt <- tt[!file.exists(path_l(sub, tt$i, ext)), ]; tt <- tt[order(tt$rep, tt$cell), ]   # subsample by subsample over all cells
    cat(format(Sys.time()), MODE, POOL, ":", nrow(tt), "tasks to do\n")
    if (nrow(tt)) {
      tl <- lapply(seq_len(nrow(tt)), function(r) as.list(tt[r, ])); cl <- start_cluster(as.integer(arg("workers")), sprintf("workers_%s_%s.log", MODE, POOL)); t0 <- Sys.time()
      st <- parallel::parLapplyLB(cl, tl, function(tk, pool, mode) if (mode == "slow") slow_task_l(pool, tk) else one_task_l(pool, tk), pool = POOL, mode = MODE, chunk.size = 1)
      parallel::stopCluster(cl); print(table(unlist(st))); print(Sys.time() - t0)
    }
  } else stop("unknown mode ", MODE)
}
