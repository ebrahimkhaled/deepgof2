# simulate_real.R -- training and evaluation pools on the covariates of real data sets (part 5).
#
# Same file layout, META, null fit, refits, training copies, misfit subtypes, strengths and rivals as simulate_broad.R, which
# this file sources. Only the design of a data set is new: the covariates are columns of a real data set of the bank
# (collection.R) instead of draws from parametric families.
#
# One data set (dseed = 1e9 + 1e8 * 5 + 1e7 * code(pool) + i, as simulate_basic.R):
#   1. K, n and the misfit subtype are drawn as in simulate_broad.R (40% binary; 40% without misfit; then a misfit type and a
#      subtype within it), so the shares of the types are those of part 3.
#   2. A data set of the bank with at least n rows is drawn (equal chances), then its variables in random order until
#      the target number of columns, uniform on the range of simulate_broad.R, is reached. Text variables enter as dummy
#      columns. A whole-number variable with 3 to 6 values enters as a number or, with probability 1/2, as a factor. n rows without
#      missing values are drawn without replacement. Columns that are constant, dummy columns with fewer than 3 rows in
#      a class, and columns that depend linearly on the others in these rows are dropped. The design is drawn again (up
#      to 400 times) until it can carry the subtype.
#      With probability .3 the model also holds one to three derived terms, as an analyst would add them: squares, cubes
#      (next to the square) and products of two of the covariates. They are columns of the design like the others and
#      count in the number of columns. A misfit never sits in a term that the model already holds.
#   3. The slopes and cut points: in half of the data sets as in simulate_broad.R (random signs, sizes uniform on [.3, 1] for
#      standardised covariates); in the other half those of the proportional-odds model fitted, on the rows drawn, to
#      another variable of the same data set, cut at random quantiles into K ordered categories (a two-valued variable
#      is used as it is when K = 2). The outcome is then simulated from the model in both halves, with the misfit added.
# Numeric covariates are stored standardised; the misfit terms log and sqrt use the original values.
#
# Groups of the bank: pools T and ST use the group train; W, V, SW, SV, SX and P the group dev; CF the group test.
# META: forced = number of the data set in the bank; the family code of a column is 1 (positive numeric), 4 (other
# numeric with 5 or more values), 6 (numeric with fewer values), 5 (two-valued), 7 (dummy of a factor) or 8 (derived).
#
# Usage: Rscript simulate_real.R <mode> key=value ...   (modes pool and slow, keys as simulate_basic.R; part=5)
# Paths: GOF_CODE, GOF_DATA, GOF_RES as simulate_broad.R; the bank is <GOF_RES>/bank.rds.

this_dir_m <- function() {
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) else getwd()
}
CODE_M <- Sys.getenv("GOF_CODE"); if (!nzchar(CODE_M)) CODE_M <- this_dir_m()
Sys.setenv(GOF_CODE = CODE_M)
source(file.path(CODE_M, "simulate_broad.R"))
FAM_CODE_F <- c(FAM_CODE_F, derived = 8)
P_DERIVED <- 0.3
GROUP_OF <- c(T = "train", ST = "train", W = "dev", V = "dev", SW = "dev", SV = "dev", SX = "dev", P = "dev", CF = "test")

## ---------------------------------------------------------------- the covariates
load_bank <- function(pool) {
  B <- readRDS(file.path(RES, "bank.rds")); k <- which(vapply(B, `[[`, "", "group") == GROUP_OF[[pool]])
  list(sets = B[k], id = k, N = vapply(B[k], `[[`, 1, "N"))
}

# up to m derived terms of the standardised columns Z: a list of columns, each with the base columns it is made of
derive <- function(vars, Z, m) {
  cf <- fam_of_col(vars); cv <- var_of_col(vars); num <- which(cf %in% CONT_F & apply(Z, 2, function(z) length(unique(z))) >= 5)
  out <- list(); seen <- character(0)
  for (t in seq_len(10 * m)) {
    if (length(out) == m) break
    kind <- sample(c("square", "cube", "product"), 1, prob = c(2, 1, 3))
    if (kind == "product") {
      if (length(vars) < 2) next
      v <- sample.int(length(vars), 2); g <- function(a) { w <- which(cv == a); w[sample.int(length(w), 1)] }
      b <- sort(c(g(v[1]), g(v[2])))
    } else { if (!length(num)) next
      b <- rep(num[sample.int(length(num), 1)], if (kind == "cube") 3 else 2) }
    key <- paste(b, collapse = "-"); if (key %in% seen) next
    if (kind == "cube" && !paste(b[1:2], collapse = "-") %in% seen) {      # the square enters first
      if (length(out) + 2L > m) next
      out[[length(out) + 1L]] <- list(b = b[1:2], x = Z[, b[1]]^2); seen <- c(seen, paste(b[1:2], collapse = "-"))
    }
    x <- if (kind == "cube") Z[, b[1]]^3 else Z[, b[1]] * Z[, b[2]]
    out[[length(out) + 1L]] <- list(b = b, x = x); seen <- c(seen, key)
  }
  out
}
# n rows of some variables of data set D with about p columns, nd of them derived; NULL when the rows or the columns do
# not suffice
draw_real_design <- function(D, n, p, nd = 0L) {
  p <- p - nd
  ord <- sample.int(length(D$vars)); take <- integer(0); as_fac <- logical(0); used <- 0L
  for (j in ord) {
    v <- D$vars[[j]]
    fac <- v$type == "fac" || (v$type == "num" && v$whole && v$k <= 6 && runif(1) < 0.5)
    nc <- if (fac) v$k - 1L else 1L
    if (used + nc > p) next
    take <- c(take, j); as_fac <- c(as_fac, fac); used <- used + nc
    if (used == p) break
  }
  if (!length(take)) return(NULL)
  rows <- which(rowSums(is.na(vapply(D$vars[take], `[[`, numeric(D$N), "x"))) == 0)
  if (length(rows) < n) return(NULL)
  rows <- sort(rows[sample.int(length(rows), n)])
  vars <- list(); cols <- list()
  for (m in seq_along(take)) {
    x <- D$vars[[take[m]]]$x[rows]; k <- length(unique(x))
    if (k < 2) next
    if (as_fac[m] && k > 2) {
      lev <- sort(unique(x)); M <- vapply(lev[-1], function(l) as.numeric(x == l), numeric(n)); M <- M[, colSums(M) >= 3, drop = FALSE]
      if (!ncol(M)) next
      if (ncol(M) > 1) { vars[[length(vars) + 1L]] <- list(fam = "factor", par = c(1 - sum(colMeans(M)), colMeans(M)), ncol = ncol(M))
        cols[[length(cols) + 1L]] <- M; next }
      x <- M[, 1]; k <- 2
    }
    if (k == 2) { x <- as.numeric(x == max(x)); if (min(sum(x), n - sum(x)) < 3) next
      vars[[length(vars) + 1L]] <- list(fam = "bernoulli", par = c(p = mean(x)), ncol = 1L)
    } else vars[[length(vars) + 1L]] <- list(fam = if (k < 5) "count" else if (all(x > 0)) "gamma" else "mixnorm", par = 0, ncol = 1L)
    cols[[length(cols) + 1L]] <- matrix(x, n, 1)
  }
  if (!length(vars)) return(NULL)
  dt <- if (nd > 0) derive(vars, scale(do.call(cbind, cols)), nd) else list()
  nb <- sum(vapply(vars, `[[`, 0L, "ncol"))
  for (g in dt) { vars[[length(vars) + 1L]] <- list(fam = "derived", par = 0, ncol = 1L, b = g$b); cols[[length(cols) + 1L]] <- matrix(g$x, n, 1) }
  # columns that depend linearly on earlier ones; a factor that loses a column becomes single dummies
  X <- do.call(cbind, cols); q <- qr(cbind(1, scale(X)), tol = 1e-5)
  keep <- sort(q$pivot[seq_len(q$rank)]); keep <- keep[keep > 1] - 1L
  if (length(keep) < ncol(X)) {
    cv <- var_of_col(vars); new <- list()
    for (v in seq_along(vars)) { w <- which(cv == v); k <- intersect(w, keep)
      if (!length(k)) next
      if (length(k) == length(w)) new[[length(new) + 1L]] <- vars[[v]]
      else for (j in k) new[[length(new) + 1L]] <- list(fam = "bernoulli", par = c(p = mean(X[, j])), ncol = 1L) }
    vars <- new; X <- X[, keep, drop = FALSE]
  } else keep <- seq_len(ncol(X))
  if (!length(vars) || !any(keep <= nb)) return(NULL)
  has <- vapply(Filter(function(v) v$fam == "derived", vars), function(v) paste(sort(match(v$b, keep)), collapse = "-"), "")
  list(vars = vars, X = X, rows = rows, take = take, has = has)
}

# slopes (of the standardised columns, for P(Y <= j) = F(alpha_j + eta)) and category shares at the mean, from a model
# fitted to another variable of the same data set; NULL when no variable serves or the fit fails
real_slopes <- function(D, des, K, probs) {
  rest <- setdiff(seq_along(D$vars), des$take); X <- des$X; n <- nrow(X)
  rest <- rest[vapply(D$vars[rest], function(v) if (v$type == "bin") K == 2L else v$type == "num", TRUE)]
  if (!length(rest)) return(NULL)
  x <- D$vars[[rest[sample.int(length(rest), 1)]]]$x[des$rows]; ok <- !is.na(x)
  if (sum(ok) < max(50, 0.8 * n)) return(NULL)
  y <- if (length(unique(x[ok])) == 2) 1L + (x[ok] == max(x[ok])) else
    1L + findInterval(x[ok], unique(quantile(x[ok], cumsum(probs)[seq_len(K - 1)], type = 1)), left.open = TRUE)
  sh <- tabulate(y, K) / length(y); if (length(sh) != K || min(sh) < 0.05) return(NULL)
  Z <- scale(X[ok, , drop = FALSE]); if (any(!is.finite(Z))) return(NULL)
  f <- fit_cum(onehot(as.integer(y), K), Z); if (!isTRUE(f$ok)) return(NULL)
  b <- f$psi[K - 1 + seq_len(ncol(X))]; th <- f$psi[seq_len(K - 1)]
  pr <- diff(c(0, plogis(th), 1))
  if (sd(drop(Z %*% b)) > 7 || min(pr) < 1e-4) return(NULL)
  list(beta = -b, probs = pr)
}

## ---------------------------------------------------------------- spec of one data set
draw_spec_m <- function(part, tabs) {
  K <- if (runif(1) < 0.4) 2L else sample(3:5, 1)
  n <- NS[sample.int(4, 1)]
  types <- if (K == 2L) setdiff(TYPES, "npo") else TYPES
  sub <- if (runif(1) < 0.4) 0L else {
    t <- types[sample.int(length(types), 1)]; cs <- SUB_F$code[SUB_F$type == t]; cs[sample.int(length(cs), 1)] }
  sname <- SUB_F$sub[SUB_F$code == sub]; type <- SUB_F$type[SUB_F$code == sub]
  lo <- if (sname == "int3") 3L else if (sname %in% c("int", "catint", "npom")) 2L else 1L
  hi <- PMAX2[[as.character(n)]]; big <- which(BANK$N >= n)
  for (try in 1:400) {
    b <- big[sample.int(length(big), 1)]; D <- BANK$sets[[b]]
    p <- lo - 1L + sample.int(hi - lo + 1L, 1)
    nd <- if (p > lo && runif(1) < P_DERIVED) min(sample.int(3, 1), p - lo) else 0L
    des <- draw_real_design(D, n, p, nd); if (is.null(des)) next
    car <- integer(0)
    if (!(type %in% c("null", "link", "mixture"))) {
      e <- eligible(des$vars, sname)
      if (sname %in% c("log", "sqrt")) e <- e[vapply(e, function(j) sd(log(des$X[, j])) > 0.05, TRUE)]
      if (none_left(e)) next
      pick <- function(v) v[sample.int(length(v), 1)]
      car <- if (is.matrix(e)) e[, sample.int(ncol(e), 1)] else if (sname == "npom") {
        cv <- var_of_col(des$vars); ux <- unique(cv); m <- if (length(ux) >= 3 && runif(1) < 0.5) 3L else 2L
        vapply(ux[sample.int(length(ux), m)], function(v) pick(which(cv == v)), 0L)
      } else pick(e)
      if (length(des$has) && sname %in% c("quad", "int", "catint")) {       # a term that the model already holds
        if (paste(sort(if (sname == "quad") c(car, car) else car), collapse = "-") %in% des$has) { car <- integer(0); next }
      }
    }
    break
  }
  if (is.null(des) || (!(type %in% c("null", "link", "mixture")) && !length(car))) stop("no design of the bank can carry ", sname)
  p <- ncol(des$X)
  repeat { g <- rgamma(K, 4); pr <- g / sum(g); if (min(pr) >= 0.07) break }
  sl <- if (runif(1) < 0.5) real_slopes(D, des, K, pr) else NULL
  beta <- if (is.null(sl)) sample(c(-1, 1), p, replace = TRUE) * runif(p, 0.3, 1.0) else sl$beta
  if (!is.null(sl)) pr <- sl$probs
  s <- if (sub == 0) 0 else {
    st <- tabs$strength[tabs$strength$sub == sname & tabs$strength$n == n, ]
    m <- scale_mult(tabs$scale, K, p, type); runif(1, m * st$s_lo, m * st$s_hi) }
  extra <- list(q = runif(1, 0.3, 0.7), pi = runif(1, 0.25, 0.5), w = { v <- rnorm(p); v / sqrt(sum(v^2)) },
                omega = runif(1, 1.5, 3.5), phase = runif(1, 0, 2 * pi),
                lambda = exp(if (runif(1) < 0.5) runif(1, -2.5, -0.7) else runif(1, 0.7, 2)),
                s_eta = runif(1, 1, 3), wn = rnorm(3))
  list(part = part, K = K, n = n, sub = sub, sname = sname, type = type, p = p, vars = des$vars, R = NULL, car = as.integer(car),
       forced = BANK$id[b], beta = beta, probs = pr, s = s, extra = extra, perm = sample.int(p), X = des$X)
}
draw_design <- function(sp, n) sp$X                          # the original values; called by gen_data_f
gen_data_m <- function(sp) {
  d <- gen_data_f(sp)
  for (j in seq_len(ncol(d$X))) if (length(unique(d$X[, j])) > 2) d$X[, j] <- (d$X[, j] - mean(d$X[, j])) / sd(d$X[, j])
  d
}
draw_spec <- draw_spec_m; gen_data <- gen_data_m              # one_set and slow_one of simulate_basic.R call these by name

worker_init_m <- function(code, pool, rivals) {
  Sys.setenv(GOF_CODE = code)
  source(file.path(code, "engine.R")); source(file.path(code, "simulate_real.R"))
  TABS <<- load_tables(5); BANK <<- load_bank(pool)
  if (rivals) rivals_init()
  NULL
}

## ---------------------------------------------------------------- main
if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE); MODE <- args[1]
  kv <- strsplit(args[-1], "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1))
  arg <- function(k, def = NULL) if (k %in% names(A)) A[[k]] else if (!is.null(def)) def else stop("missing argument ", k, "=")
  if (!nzchar(DATA) || !nzchar(RES)) stop("set GOF_DATA and GOF_RES")
  source(file.path(CODE_M, "engine.R"))
  PART <- as.integer(arg("part", "5")); POOL <- arg("pool"); FROM <- as.integer(arg("from")); TO <- as.integer(arg("to"))
  if (PART != 5L || !POOL %in% names(GROUP_OF) || TO - FROM >= 1e7 || FROM < 1) stop("bad part, pool or range")
  NW <- as.integer(arg("workers")); library(parallel); t0 <- Sys.time()
  cl <- makeCluster(NW)
  invisible(clusterCall(cl, worker_init_m, CODE_M, POOL, MODE == "slow" || as.integer(arg("rivals", "0")) > 0))
  if (MODE == "pool") {
    cfg <- list(boot = as.integer(arg("boot", "0")), copies = as.integer(arg("copies", "0")), rivals = as.integer(arg("rivals", "0")))
    st <- parLapplyLB(cl, FROM:TO, function(i, pool, cfg) one_set(5L, pool, i, cfg, TABS), pool = POOL, cfg = cfg, chunk.size = 1)
    cat(sprintf("pool p5/%s %d..%d (boot %d, copies %d, rivals %d):\n", POOL, FROM, TO, cfg$boot, cfg$copies, cfg$rivals))
  } else if (MODE == "slow") {                                # projection.gof and GRPtest on the binary sets
    outdir <- file.path(DATA, "p5", paste0(POOL, "_main"))
    st <- parLapplyLB(cl, FROM:TO, function(i, pool, outdir) {
      f <- fpath(5L, pool, i); if (!file.exists(f)) return("no file")
      if (read_meta(f)[["K"]] != 2) return("not binary")
      slow_one(5L, pool, i, "main", outdir, TABS) }, pool = POOL, outdir = outdir, chunk.size = 1)
    cat(sprintf("slow rivals on p5/%s %d..%d\n", POOL, FROM, TO))
  } else stop("unknown mode ", MODE)
  stopCluster(cl); print(table(unlist(st))); print(Sys.time() - t0)
}
