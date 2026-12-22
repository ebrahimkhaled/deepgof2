# simulate_textbook.R -- data sets on the covariates of public textbook data, in the file layout of simulate_basic.R:
#   PL (plasmode)       the covariates of a real data set (n rows drawn without replacement) and an outcome simulated
#                       from the main-effects model fitted to the real outcome on all rows (the null), or from that model
#                       plus one misfit of the basic family (its generators and strength tables; the carriers are drawn among the real
#                       columns that are eligible)
#   RO (real outcomes)  the real outcome: all rows when N <= 800, otherwise 800 rows drawn at random; REP repeats per data
#                       set (new refits and new quantile-residual uniforms, and new rows when N > 800)
#
# Usage: Rscript simulate_textbook.R <mode> key=value ...
#   sets                              prepare the real data sets -> <TEXTBOOK_DATA>/sets.rds and <TEXTBOOK_RES>/SETS.csv
#   tasks  [R0=60] [R1=30] [REP=10]   task tables -> <TEXTBOOK_RES>/TASKS_PL.csv, TASKS_RO.csv, TASKS_PC.csv, TASKS_PE.csv and TASKS_RS.csv
#   pool   pool=PL|RO|PC|PE|RS from=I to=J workers=W [slow=1] [bagoft=0] [bagoft_reps=R] [every=1]
#          tasks I..J -> <TEXTBOOK_DATA>/p2/<pool>/dNNNNNNNN.bin; with slow=1 the slow binary rivals (projection.gof and
#          GRPtest, and BAGofT with bagoft=1, on repeats 1..R only) -> <TEXTBOOK_DATA>/p2/<pool>_main/dNNNNNNNN.csv;
#          every=K keeps every K-th task
# Paths come from the environment: TEXTBOOK_DATA (data root), TEXTBOOK_RES (results folder of the study), GOF_RES (folder of the
# strength tables STRENGTH.csv and STRENGTH_SCALE_p2.csv). On the local machine R_LIBS must point at the private
# library with Hmisc 5.2-5 (rms 8.1-1 needs it; the workers check).
#
# Data sets. Binary: the sets of textbook_data.R that passed its rules and have at most 15
# coded columns. Ordinal: seven textbook data sets with an ordered outcome. Covariates are coded as textbook_data.R::prep does
# (columns with more than 20% missing dropped, complete cases, factors to 0/1 dummies, two-valued numbers to 0/1, other
# numbers standardised); the raw values of the numeric columns are kept for the log and sqrt misfits. An ordinal category
# with less than 7% of the rows is merged with its smaller neighbour (the training family has no category under .07),
# as long as three categories remain.
#
# Plasmode cells: n in (100, 200, 400, 800) with N >= n and p <= PMAX2(n), the (n, p) region the networks were trained
# on. Per cell R0 null sets and R1 sets of every misfit type the data set can carry (smooth needs a column with at least
# 5 distinct values, log and sqrt a positive one; interaction a pair with at least one such column; npo only ordinal).
#
# Published tests: those of published_tests.R except brant_gofcat, whose package costs 3.3 GB of committed memory per
# worker here (rivals_inline_e); the Brant test itself stays in the engine's code.
#
# Seeds: dseed = 2.12e9 + i (PL) and 2.13e9 + i (RO). PC has the tasks of PL with dseed = 2.14e9 + i: the same real data
# sets, cells and misfit types, new rows and new outcomes. PE (the evaluation pool of the paper) has the cells of PL with more
# repeats (R0=120, R1=60) and dseed = 2.145e9 + i. RS is RO with the rows in random order and dseed = 2.146e9 + i:
# the Lipsitz test and the ordinal Hosmer-Lemeshow test cut tied fitted values into groups by the order of the rows, and some of
# the real files are sorted by the outcome. Per data set: L'Ecuyer-CMRG reset, set.seed(dseed); then, in this order, the rows, the misfit (PL), the
# outcome (PL), the null fit and the 199 refits. The rivals run inside keep_rng or with their own seed.

this_dir_e <- function() {
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) else getwd()
}
CODE_E <- Sys.getenv("GOF_CODE")
if (!nzchar(CODE_E)) { CODE_E <- this_dir_e(); Sys.setenv(GOF_CODE = CODE_E) }
source(file.path(CODE_E, "engine.R"))
source(file.path(CODE_E, "simulate_basic.R"))          # META, write_set, resid_std, GL, SUB, strength tables, rivals, refits

DATA_E <- Sys.getenv("TEXTBOOK_DATA"); RES_E <- Sys.getenv("TEXTBOOK_RES")
CENSUS_DIR <- "data/textbook_raw"
MIN_CAT <- 0.07; N_RO <- 800L
# PC and PE: the cells of PL with new seeds
POOL_E <- c(PL = 21, RO = 22, PC = 23, PE = 24, RS = 25)
dseed_e <- function(pool, i) c(PL = 2.12e9, RO = 2.13e9, PC = 2.14e9, PE = 2.145e9, RS = 2.146e9)[[pool]] + i

## ---------------------------------------------------------------- covariate coding (textbook_data.R::prep plus raw values)
code_cov <- function(X, y) {
  miss <- vapply(X, function(v) mean(is.na(v)), 1)
  dropped <- names(X)[miss > 0.20]
  X <- X[, miss <= 0.20, drop = FALSE]
  cc <- complete.cases(X) & !is.na(y); X <- X[cc, , drop = FALSE]; y <- y[cc]
  cols <- list(); raw <- list(); type <- character()
  for (v in names(X)) {
    u <- X[[v]]
    if (is.factor(u) || is.character(u)) {
      u <- droplevels(factor(u)); nl <- nlevels(u)
      if (nl < 2) next
      if (nl == 2) { cols[[v]] <- as.numeric(u == levels(u)[2]); type[v] <- "bin" }
      else for (l in levels(u)[-1]) { nm <- paste0(v, "_", make.names(l)); cols[[nm]] <- as.numeric(u == l); type[nm] <- "bin" }
    } else {
      u <- as.numeric(u); nu <- length(unique(u))
      if (nu < 2) next
      if (nu == 2) { cols[[v]] <- as.numeric(u == max(u)); type[v] <- "bin" }
      else { cols[[v]] <- (u - mean(u)) / sd(u); raw[[v]] <- u; type[v] <- if (nu >= 5) "cont" else "ord" }
    }
  }
  Xs <- do.call(cbind, cols); colnames(Xs) <- names(cols)
  keep <- apply(Xs, 2, function(c) length(unique(c)) > 1)
  Xs <- Xs[, keep, drop = FALSE]
  R <- matrix(NA_real_, nrow(Xs), ncol(Xs), dimnames = list(NULL, colnames(Xs)))
  for (v in intersect(names(raw), colnames(Xs))) R[, v] <- raw[[v]]
  pos <- apply(R, 2, function(r) all(is.finite(r)) && all(r > 0))
  list(X = Xs, raw = R, pos = unname(pos), type = unname(type[colnames(Xs)]), names = colnames(Xs), y = y,
       dropped = paste(dropped, collapse = " "))
}

merge_small <- function(y, K) {
  note <- character()
  repeat {
    sh <- tabulate(y, K) / length(y); j <- which.min(sh)
    if (sh[j] >= MIN_CAT || K <= 3) break
    nb <- if (j == 1) 2L else if (j == K) K - 1L else if (sh[j - 1] <= sh[j + 1]) j - 1L else j + 1L
    note <- c(note, sprintf("category %d (%.1f%%) merged into %d", j, 100 * sh[j], nb))
    y[y == j] <- nb; y <- as.integer(factor(y)); K <- K - 1L
  }
  list(y = y, K = K, note = paste(note, collapse = "; "))
}

## ---------------------------------------------------------------- the data sets
census_env <- function() {
  ex <- parse(file.path(CODE_E, "textbook_data.R")); e <- new.env()
  for (x in ex) if (is.call(x) && identical(x[[1]], as.name("<-")) &&
                    deparse(x[[2]]) %in% c("yes", "part_A", "PMLB_CLIN", "PMLB_ML", "part_B")) eval(x, e)
  assign("CENSUS_DIR", CENSUS_DIR, envir = e)
  e
}
bin_raw <- function() {
  reg <- read.csv(file.path(CENSUS_DIR, "datasets.csv"), stringsAsFactors = FALSE)
  e <- census_env(); L <- c(e$part_A(), e$part_B())
  L <- Filter(function(s) s$name %in% reg$set[reg$included], L)
  lapply(L, function(s) list(name = s$name, fam = "bin", source = s$source, y = s$y, X = s$X, note = "",
                             census_n = reg$n[reg$set == s$name], census_p = reg$p[reg$set == s$name]))
}
ord_raw <- function() {
  e <- new.env(); L <- list()
  add <- function(name, source, y, X, note = "") L[[length(L) + 1]] <<- list(name = name, fam = "ord", source = source,
                                                                             y = y, X = X, note = note)
  data(WVS, Womenlf, BEPS, package = "carData", envir = e)
  data(housing, package = "MASS", envir = e)
  data(retinopathy, knee, package = "catdata", envir = e)
  w <- e$WVS; add("WVS_poverty", "carData", w$poverty, w[, c("religion", "degree", "country", "age", "gender")])
  w <- e$Womenlf
  add("Womenlf_partic", "carData", factor(w$partic, levels = c("not.work", "parttime", "fulltime")),
      w[, c("hincome", "children", "region")])
  h <- e$housing; h <- h[rep(seq_len(nrow(h)), h$Freq), ]
  add("housing_Sat", "MASS", h$Sat, h[, c("Infl", "Type", "Cont")], "frequency table, one row per household")
  r <- e$retinopathy; add("retinopathy_RET", "catdata", factor(r$RET), r[, c("SM", "DIAB", "GH", "BP")])
  b <- e$BEPS
  add("BEPS_econ_national", "carData", factor(b$economic.cond.national),
      b[, c("age", "gender", "economic.cond.household", "Blair", "Hague", "Kennedy", "Europe", "political.knowledge")])
  k <- e$knee; add("knee_R4", "catdata", factor(k$R4), k[, c("Th", "Age", "Sex", "R1")], "pain at the last visit")
  l <- aplore3::lowbwt
  add("lowbwt_bwt4", "aplore3", cut(l$bwt, c(-Inf, 2500, 3000, 3500, Inf)),
      l[, c("age", "lwt", "race", "smoke", "ptl", "ht", "ui", "ftv")], "birth weight in 4 classes (Hosmer et al. ch. 8)")
  L
}

prepare_set <- function(s) {
  yy <- if (s$fam == "bin") as.integer(s$y) + 1L else as.integer(droplevels(factor(s$y)))
  cv <- code_cov(s$X, yy); y <- cv$y
  K <- if (s$fam == "bin") 2L else max(y); mnote <- ""
  if (s$fam == "ord") { mg <- merge_small(y, K); y <- mg$y; K <- mg$K; mnote <- mg$note }
  X <- cv$X; p <- ncol(X); N <- nrow(X)
  colnames(X) <- colnames(cv$raw) <- paste0("x", seq_len(p))
  out <- list(name = s$name, fam = s$fam, source = s$source, N = N, K = K, p = p, X = X, raw = cv$raw, pos = cv$pos,
              type = cv$type, names = cv$names, y = y, note = paste(c(s$note, mnote)[nzchar(c(s$note, mnote))], collapse = "; "),
              counts = paste(tabulate(y, K), collapse = "/"), dropped = cv$dropped, reason = "")
  if (!is.null(s$census_n) && (s$census_n != N || s$census_p != p))
    out$reason <- sprintf("coding differs from census0 (n %d vs %d, p %d vs %d)", N, s$census_n, p, s$census_p)
  else if (p > PMAX_META) out$reason <- sprintf("p = %d > %d", p, PMAX_META)
  if (out$reason == "") {
    f <- fit_cum(onehot(y, K), X)
    if (!isTRUE(f$ok)) out$reason <- paste("full-data fit failed:", f$why)
    else { out$theta <- f$psi[seq_len(K - 1)]; out$b <- f$psi[K - 1 + seq_len(p)]; out$sd_eta <- sd(drop(X %*% out$b)) }
  }
  out
}

## ---------------------------------------------------------------- tasks
cells_of_set <- function(S) {
  ns <- NS[NS <= S$N & S$p <= PMAX2[as.character(NS)]]
  types <- if (S$fam == "bin") setdiff(TYPES, "npo") else TYPES
  if (!any(S$type == "cont")) types <- setdiff(types, c("smooth", "interaction"))
  if (S$p < 2) types <- setdiff(types, "interaction")
  list(ns = ns, types = types)
}

## ---------------------------------------------------------------- one data set
draw_rows <- function(S, n) {
  if (n >= S$N) return(seq_len(S$N))
  for (t in 1:50) {
    idx <- sort(sample.int(S$N, n))
    if (all(apply(S$X[idx, , drop = FALSE], 2, function(v) length(unique(v)) > 1))) return(idx)
  }
  stop("no subsample in which every column varies")
}

draw_misfit <- function(S, idx, type, n, tabs) {
  p <- S$p; Xs <- S$X[idx, , drop = FALSE]
  cont <- which(S$type == "cont" & apply(Xs, 2, function(v) length(unique(v)) >= 5))
  posi <- intersect(cont, which(S$pos))
  pick <- function(v) v[sample.int(length(v), 1)]
  sub <- 0L; car <- integer(0)
  if (type != "null") {
    cs <- SUB$code[SUB$type == type]
    if (type == "smooth") {
      if (!length(cont)) stop("no continuous column in the rows drawn")
      if (!length(posi)) cs <- cs[SUB$sub[match(cs, SUB$code)] %in% c("quad", "step")]
    }
    sub <- pick(cs); sname <- SUB$sub[SUB$code == sub]
    car <- switch(type,
      smooth = if (sname %in% c("log", "sqrt")) pick(posi) else pick(cont),
      interaction = {
        if (!length(cont)) stop("no continuous column in the rows drawn")
        pr <- combn(p, 2); ok <- pr[1, ] %in% cont | pr[2, ] %in% cont; pr[, pick(which(ok))] },
      npo = , scale = sample.int(p, 1),
      integer(0))
  }
  sname <- SUB$sub[SUB$code == sub]
  s <- if (sub == 0) 0 else {
    st <- tabs$strength[tabs$strength$sub == sname & tabs$strength$n == n, ]
    m <- scale_mult(tabs$scale, S$K, p, type); runif(1, m * st$s_lo, m * st$s_hi) }
  extra <- list(q = runif(1, 0.3, 0.7), pi = runif(1, 0.25, 0.5), w = { v <- rnorm(p); v / sqrt(sum(v^2)) })
  list(sub = sub, sname = sname, type = type, car = as.integer(car), s = s, extra = extra)
}

## the outcome: gen_data's model with the fitted real-data predictor in place of z'beta. The predictor is centred in the
## rows drawn and its mean moved into the cut points, so the null is exactly the fitted model and a link misfit
## (LIN * s) stretches the predictor around its centre.
gen_plasmode <- function(S, idx, sp) {
  X <- S$X[idx, , drop = FALSE]; n <- nrow(X); J <- S$K - 1L
  Z <- scale(X); Z[!is.finite(Z)] <- 0
  eta <- -drop(X %*% S$b); a0 <- mean(eta); eta <- eta - a0
  alpha <- S$theta + a0
  s <- sp$s; e <- sp$extra; c1 <- sp$car[1]; c2 <- sp$car[2]
  LIN <- matrix(eta, n, J); Fz <- plogis; scl <- rep(1, n)
  switch(sp$sname,
    quad = { LIN <- LIN + s * resid_std(Z[, c1]^2, Z) },
    log = { LIN <- LIN + s * resid_std(log(S$raw[idx, c1]), Z) },
    sqrt = { LIN <- LIN + s * resid_std(sqrt(S$raw[idx, c1]), Z) },
    step = { LIN <- LIN + s * resid_std(as.numeric(X[, c1] > quantile(X[, c1], e$q)), Z) },
    int = { LIN <- LIN + s * resid_std(Z[, c1] * Z[, c2], Z) },
    probit = , cloglog = , loglog = , cauchit = {
      L <- GL[[sp$sname]]; LIN <- LIN * s; Fz <- function(z) L$F(L$m + z * L$iqr / IQR_LOGIT) },
    npo = { g <- seq(-1, 1, length.out = J); LIN <- LIN + s * outer(Z[, c1], g) },
    scale = { scl <- exp(s * Z[, c1]) },
    mixture = { cl <- runif(n) < e$pi; LIN[cl, ] <- LIN[cl, ] + s * drop(Z %*% e$w)[cl] },
    null = NULL)
  G <- Fz((matrix(alpha, n, J, byrow = TRUE) + LIN) / scl)
  nclamp <- if (J >= 2) sum(apply(G, 1, function(r) any(diff(r) < 0))) else 0L
  if (nclamp) G <- t(apply(G, 1, cummax))
  list(y = as.integer(1L + rowSums(runif(n) > G)), nclamp = nclamp)
}

## rivals_inline without brant_gofcat. Loading gofcat pulls in epiR, which takes about 3 GB of memory in every R
## process. The Brant test stays, in the engine's code (checked against gofcat; gofcat's version has the covariance-block bug noted in published_tests.R).
rivals_inline_e <- function(y, Y, X, fit0) {
  K <- ncol(Y)
  out <- setNames(rep(NA_real_, 2 * length(RIV)), c(paste0("p_", RIV), paste0("t_", RIV)))
  run <- function(name, fun, extra = 0) {
    t0 <- proc.time()[["elapsed"]]
    v <- tryCatch(suppressWarnings(suppressMessages(keep_rng(fun()))), error = function(e) NA_real_)
    v <- suppressWarnings(as.numeric(v)[1]); if (!is.finite(v)) v <- NA_real_
    out[[paste0("p_", name)]] <<- v; out[[paste0("t_", name)]] <<- proc.time()[["elapsed"]] - t0 + extra
  }
  if (K >= 3) {
    run("po", function() po_score_p(Y, X, fit0))
    run("brant", function() brant_ord(y, X, K)[["p"]])
    d <- data.frame(y = factor(y, levels = seq_len(K), ordered = TRUE), X)
    fml <- as.formula(paste("y ~", rhs_of(X)))
    t0 <- proc.time()[["elapsed"]]
    pm <- tryCatch(suppressWarnings(keep_rng(do.call(MASS::polr, list(formula = fml, data = d, Hess = TRUE)))),
                   error = function(e) NULL)
    t_polr <- proc.time()[["elapsed"]] - t0
    run("lipsitz", function() generalhoslem::lipsitz.test(pm)$p.value, t_polr)
    run("hlord", function() generalhoslem::logitgof(d$y, fit0$P, g = 10, ord = TRUE)$p.value)
  } else {
    y01 <- as.integer(y == 2L)
    run("hl", function() generalhoslem::logitgof(y01, fit0$P[, 2], g = 10)$p.value)
    run("lecessie", function() {
      db <- data.frame(y = y01, X); fml <- as.formula(paste("y ~", rhs_of(X)))
      fit <- rms::lrm(fml, data = db, x = TRUE, y = TRUE)
      stats::residuals(fit, type = "gof")[["P"]]
    })
  }
  out
}

task_path <- function(pool, i, ext = "bin", sub = pool) file.path(DATA_E, "p2", sub, sprintf("d%08d.%s", i, ext))

one_task <- function(pool, tk, cfg, tabs) {
  i <- tk$i; f <- task_path(pool, i); if (file.exists(f)) return("skip")
  S <- SETS[[tk$set]]
  m <- setNames(rep(NaN, length(META)), META)
  ds <- dseed_e(pool, i); m[c("dseed", "part", "pool")] <- c(ds, 2, POOL_E[[pool]])
  m[c("K", "p", "forced", "nbin")] <- c(S$K, S$p, 0, sum(S$type == "bin"))
  ff <- pp <- rep(0, PMAX_META); ff[seq_len(S$p)] <- ifelse(S$type == "bin", FAM_CODE[["bernoulli"]], 0); pp[seq_len(S$p)] <- seq_len(S$p)
  m[paste0("fam_", seq_len(PMAX_META))] <- ff; m[paste0("perm_", seq_len(PMAX_META))] <- pp
  m[c("car1", "car2")] <- 0
  tryCatch({
    RNGkind("L'Ecuyer-CMRG"); set.seed(ds)
    idx <- draw_rows(S, tk$n); if (pool == "RS") idx <- idx[sample.int(length(idx))]
    X <- S$X[idx, , drop = FALSE]; K <- S$K; n <- length(idx)
    m[["n"]] <- n
    t0 <- proc.time()[["elapsed"]]
    if (pool %in% c("PL", "PC", "PE")) {
      sp <- draw_misfit(S, idx, tk$type, tk$n, tabs)
      m[c("label", "type", "sub", "s")] <- c(as.numeric(sp$sub > 0), TYPE_CODE[[sp$type]], sp$sub, sp$s)
      if (length(sp$car) >= 1) m[["car1"]] <- sp$car[1]
      if (length(sp$car) >= 2) m[["car2"]] <- sp$car[2]
      d <- gen_plasmode(S, idx, sp); y <- d$y; m[["nclamp"]] <- d$nclamp
    } else { y <- S$y[idx]; m[["nclamp"]] <- 0 }
    m[c("fp_y", "fp_x", "fp_rng")] <- c(sum(y * seq_along(y)), sum(X), .Random.seed[2])
    check_fp(m[["fp_y"]], m[["fp_x"]], ds, m[["fp_rng"]])
    Y <- onehot(y, K); fit0 <- fit_cum(Y, X)
    m[["fit_ok"]] <- as.numeric(isTRUE(fit0$ok)); m[["t_data_fit"]] <- proc.time()[["elapsed"]] - t0
    blocks <- list(); kind <- 0L; Xw <- NULL; psi <- NULL
    if (isTRUE(fit0$ok)) {
      Xw <- X; psi <- fit0$psi
      r <- draw_refits(fit0, X, K, B_EVAL); kind <- 1L; blocks <- r$blocks
      m[c("boot_missing", "boot_redraws", "t_boot")] <- c(r$miss, r$redraws, r$t)
      t1 <- proc.time()[["elapsed"]]; rv <- rivals_inline_e(y, Y, X, fit0); m[names(rv)] <- rv
      m[["t_rivals"]] <- proc.time()[["elapsed"]] - t1
      if (cfg$slow && K == 2L) {
        what <- c(SLOW_MAIN, if (cfg$bagoft && tk$rep <= cfg$bagoft_reps) "bagoft")
        rs <- rivals_slow(y, X, ds, what)
        row <- data.frame(file = basename(f), i = i, dseed = ds, n = n, K = K, p = S$p, t(rs))
        g <- task_path(pool, i, "csv", paste0(pool, "_main")); dir.create(dirname(g), recursive = TRUE, showWarnings = FALSE)
        write.csv(row, paste0(g, ".part"), row.names = FALSE); file.rename(paste0(g, ".part"), g)
      }
    }
    m[["boot_kind"]] <- kind
    write_set(f, m, Xw, y, psi, blocks, kind)
    if (isTRUE(fit0$ok)) "ok" else "fit_fail"
  }, error = function(e) {
    if (inherits(e, "fp_repeat")) {
      dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE)
      cat(conditionMessage(e), "\n", file = file.path(dirname(f), "FINGERPRINT_FAIL.txt"), append = TRUE)
      stop(e)
    }
    m[["fit_ok"]] <- -1; write_set(f, m, NULL, NULL, NULL, list(), 0L, msg = conditionMessage(e)); "error"
  })
}

## rivals_init() without gofcat (see rivals_inline_e); BAGofT is loaded only when it is used
worker_init_e <- function(code, gof_res, text_data, text_res, bagoft = FALSE) {
  Sys.setenv(GOF_CODE = code, GOF_RES = gof_res, TEXTBOOK_DATA = text_data, TEXTBOOK_RES = text_res)
  source(file.path(code, "simulate_textbook.R"))
  TABS <<- load_tables(2); SETS <<- readRDS(file.path(text_data, "sets.rds"))
  suppressMessages({ library(MASS); library(generalhoslem) })
  for (p in c("rms", "ebrahim.gof", "GRPtests", if (bagoft) "BAGofT"))
    if (!requireNamespace(p, quietly = TRUE)) stop("package ", p, " could not be loaded in a worker")
  # rms 8.1-1 needs Hmisc >= 5.2-5; with an older Hmisc lrm fails and le Cessie would be NA in every data set
  ok <- tryCatch({ d <- data.frame(y = rep(0:1, 10), x1 = seq_len(20))
    is.finite(stats::residuals(rms::lrm(y ~ x1, data = d, x = TRUE, y = TRUE), type = "gof")[["P"]]) }, error = function(e) FALSE)
  if (!isTRUE(ok)) stop("rms::lrm fails in a worker: rms 8.1-1 needs Hmisc >= 5.2-5 (set R_LIBS to the private library)")
  options(ranger.num.threads = 1)
  invisible(try(tools::psnice(value = 15), silent = TRUE))       # below-normal priority: the machine stays usable
  NULL
}

## ---------------------------------------------------------------- main
if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE); MODE <- args[1]
  kv <- strsplit(args[-1], "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1))
  arg <- function(k, def = NULL) if (k %in% names(A)) A[[k]] else if (!is.null(def)) def else stop("missing argument ", k, "=")
  if (!nzchar(DATA_E) || !nzchar(RES_E) || !nzchar(RES)) stop("set TEXTBOOK_DATA, TEXTBOOK_RES and GOF_RES")
  dir.create(DATA_E, recursive = TRUE, showWarnings = FALSE); dir.create(RES_E, recursive = TRUE, showWarnings = FALSE)
  if (MODE == "sets") {
    raw <- c(bin_raw(), ord_raw())
    S <- lapply(raw, prepare_set); names(S) <- vapply(S, `[[`, "", "name")
    tab <- do.call(rbind, lapply(S, function(s) {
      ce <- cells_of_set(s)
      data.frame(set = s$name, fam = s$fam, source = s$source, N = s$N, K = s$K, p = s$p,
                 n_cont = sum(s$type == "cont"), n_ord = sum(s$type == "ord"), n_bin = sum(s$type == "bin"),
                 n_pos = sum(s$pos & s$type == "cont"), counts = s$counts,
                 sd_eta = if (is.null(s$sd_eta)) NA else round(s$sd_eta, 3),
                 plasmode_n = if (s$reason == "") paste(ce$ns, collapse = " ") else "",
                 types = if (s$reason == "") paste(ce$types, collapse = " ") else "",
                 columns = paste(s$names, collapse = " "), note = s$note, dropped = s$dropped, excluded = s$reason)
    }))
    write.csv(tab, file.path(RES_E, "SETS.csv"), row.names = FALSE)
    saveRDS(S[vapply(S, function(s) s$reason == "", TRUE)], file.path(DATA_E, "sets.rds"))
    print(tab[, c("set", "fam", "N", "K", "p", "n_cont", "n_bin", "counts", "sd_eta", "plasmode_n", "excluded")], row.names = FALSE)
  } else if (MODE == "tasks") {
    S <- readRDS(file.path(DATA_E, "sets.rds"))
    R0 <- as.integer(arg("R0", "60")); R1 <- as.integer(arg("R1", "30")); REP <- as.integer(arg("REP", "10"))
    pl <- list(); ro <- list()
    for (s in S) {
      ce <- cells_of_set(s)
      for (n in ce$ns) for (t in c("null", ce$types))
        pl[[length(pl) + 1]] <- data.frame(set = s$name, fam = s$fam, K = s$K, p = s$p, N = s$N, n = n, type = t,
                                           rep = seq_len(if (t == "null") R0 else R1))
      ro[[length(ro) + 1]] <- data.frame(set = s$name, fam = s$fam, K = s$K, p = s$p, N = s$N, n = min(s$N, N_RO),
                                         type = "real", rep = seq_len(REP))
    }
    for (nm in c("PL", "RO", "PC", "PE", "RS")) {
      tt <- do.call(rbind, if (nm %in% c("RO", "RS")) ro else pl); tt <- cbind(i = seq_len(nrow(tt)), file = sprintf("d%08d.bin", seq_len(nrow(tt))), tt)
      tt$dseed <- sprintf("%.0f", dseed_e(nm, tt$i))
      write.csv(tt, file.path(RES_E, paste0("TASKS_", nm, ".csv")), row.names = FALSE)
      cat(nm, ":", nrow(tt), "tasks\n"); print(table(tt$fam, tt$n))
    }
  } else if (MODE == "pool") {
    POOL <- arg("pool"); FROM <- as.integer(arg("from")); TO <- as.integer(arg("to")); NW <- as.integer(arg("workers"))
    cfg <- list(slow = as.integer(arg("slow", "1")) > 0, bagoft = as.integer(arg("bagoft", "0")) > 0,
                bagoft_reps = as.integer(arg("bagoft_reps", "1000000")))
    tt <- read.csv(file.path(RES_E, paste0("TASKS_", POOL, ".csv")), stringsAsFactors = FALSE)
    EVERY <- as.integer(arg("every", "1"))                     # every=K: every K-th task only (smoke and timing runs)
    tt <- tt[tt$i >= FROM & tt$i <= TO & (tt$i - FROM) %% EVERY == 0, ]
    tl <- lapply(seq_len(nrow(tt)), function(r) as.list(tt[r, ]))
    library(parallel); cl <- makeCluster(NW, outfile = file.path(DATA_E, paste0("workers_", POOL, ".log")))
    invisible(clusterCall(cl, worker_init_e, CODE_E, RES, DATA_E, RES_E, cfg$bagoft)); t0 <- Sys.time()
    st <- parLapplyLB(cl, tl, function(tk, pool, cfg) one_task(pool, tk, cfg, TABS), pool = POOL, cfg = cfg, chunk.size = 1)
    stopCluster(cl)
    cat(sprintf("pool %s %d..%d (slow %d, bagoft %d):\n", POOL, FROM, TO, cfg$slow, cfg$bagoft))
    print(table(unlist(st))); print(Sys.time() - t0)
  } else stop("unknown mode ", MODE)
}
