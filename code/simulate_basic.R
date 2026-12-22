# simulate_basic.R -- the basic family: simulated data sets for ordinal
# (K = 3..5) and binary (K = 2) logistic models, the null fit, bootstrap refits (evaluation pool) or bootstrap copies
# (training pool), and the published rivals. The network side is Python (data_files.py), which reads the files.
#
# Usage: Rscript simulate_basic.R <mode> key=value ...
#   pool   part=P pool=NAME from=I to=J workers=W [boot=B] [copies=M] [rivals=1]
#          data sets I..J of pool NAME -> <GOF_DATA>/p<P>/<NAME>/dNNNNNNNN.bin, one file per data set
#          boot = B refits for the bootstrap-rank p-value (V); copies = M bootstrap copies for training (T)
#   slow   part=2 pool=NAME from=I to=J workers=W what=main|bagoft [nulls=50] [per=20] [limit=N]
#          slow binary rivals on the data regenerated from dseed -> <GOF_DATA>/p2/<NAME>_<what>/dNNNNNNNN.csv
#          main: projection.gof and GRPtest on every binary set; bagoft: BAGofT on a subsample stratified by n and
#          type (the first `nulls` null and `per` sets of each misfit type per n, in index order)
#   specs  part=P pool=NAME from=I to=J   specs only (no data) -> <GOF_DATA>/specs/p<P>_<NAME>_<I>_<J>.rds
# Pools: T train, W checkpoint selection, V evaluation, P rival pilot; ST, SW, SV, SX for the local smoke only;
# CF the evaluation pools of the paper.
# Every mode resumes: a finished file is skipped. Files are written as .part and renamed when complete.
# Paths come from the environment, nothing is hard-coded: GOF_CODE (this folder; default the folder of this
# script), GOF_DATA (data root), GOF_RES (results folder of the study, holds STRENGTH.csv).
#
# Per data set: dseed = 1e9 + 1e8 part + 1e7 code(pool) + i. RNGkind
# L'Ecuyer-CMRG reset, set.seed(dseed); then, in this order: the spec (with the column permutation), the data, the
# null fit, the refits of V. Training copies use the next L'Ecuyer stream of the same seed, so they share no draws
# with any evaluation refit. Fingerprints sum(y * (1:n)) and sum(X); a repeat inside a worker stops the run.
#
# Placement: every covariate position draws its family on its own, so any
# position can be Bernoulli. The misfit's carrier covariate(s) are drawn at random among the eligible ones:
#   smooth quad, step: continuous; smooth log, sqrt: positive (gamma, lognormal, beta); interaction: a pair with at
#   least one continuous member (a product of two Bernoulli columns vanishes whenever one cell is empty);
#   npo, scale: any covariate. If none is eligible, one random position is redrawn from the eligible families.
# After generation the columns are permuted at random. The carriers, each column's family and the permutation are
# stored in the meta so the placement can be audited.
#
# Model form of the generator: P(Y <= j | x) = F(alpha_j + eta), eta = z'beta, z the covariates standardised in the
# sample. The fitted model is always the cumulative logit with all covariates as main effects (engine convention
# P(Y <= j) = F(theta_j - x'b)); with K = 2 it is binary logistic regression.

B_EVAL <- 199L; MAXREDRAW <- 5L; MAGIC <- 20261211L; PMAX_META <- 15L
NS <- c(100, 200, 400, 800)
# CF: the evaluation pools, made with boot=199 rivals=1 like V
POOL_CODE <- c(T = 1, W = 2, V = 3, P = 4, ST = 5, SW = 6, SV = 7, SX = 8, F = 9, CF = 0)
dseed_of <- function(part, pool, i) 1e9 + 1e8 * part + 1e7 * POOL_CODE[[pool]] + i
PMAX2 <- c(`100` = 8L, `200` = 12L, `400` = 15L, `800` = 15L)        # part 2: p uniform on 1..PMAX2(n)

this_dir <- function() {
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) else getwd()
}
CODE <- Sys.getenv("GOF_CODE"); if (!nzchar(CODE)) CODE <- this_dir()
DATA <- Sys.getenv("GOF_DATA"); RES <- Sys.getenv("GOF_RES")
source(file.path(CODE, "published_tests.R"))                       # RIV and the rival wrappers

## ---------------------------------------------------------------- misfit list
SUB <- data.frame(code = 0:12,
  type = c("null", rep("smooth", 4), "interaction", rep("link", 4), "npo", "scale", "mixture"),
  sub  = c("null", "quad", "log", "sqrt", "step", "int", "probit", "cloglog", "loglog", "cauchit", "npo", "scale", "mixture"),
  stringsAsFactors = FALSE)
TYPES <- c("smooth", "interaction", "link", "npo", "scale", "mixture")
TYPE_CODE <- setNames(0:6, c("null", TYPES))
IQR_LOGIT <- 2 * log(3)
GL <- list(probit = list(F = pnorm, m = 0, iqr = 2 * qnorm(0.75)),
           cloglog = list(F = function(z) -expm1(-exp(z)), m = log(log(2)), iqr = log(log(4)) - log(-log(0.75))),
           loglog = list(F = function(z) exp(-exp(-z)), m = -log(log(2)), iqr = -log(-log(0.75)) + log(log(4))),
           cauchit = list(F = pcauchy, m = 0, iqr = 2))

## ---------------------------------------------------------------- covariate families
COVFAM <- c("gamma", "lognormal", "beta", "mixnorm", "bernoulli")
CONT <- c("gamma", "lognormal", "beta", "mixnorm"); POSI <- c("gamma", "lognormal", "beta")
FAM_CODE <- c(gamma = 1, lognormal = 2, beta = 3, mixnorm = 4, bernoulli = 5)
draw_cov_spec <- function(fams) {
  f <- fams[sample.int(length(fams), 1)]
  par <- switch(f,
    gamma = c(shape = runif(1, 1.5, 6)),
    lognormal = c(sdlog = runif(1, 0.3, 0.9)),
    beta = { repeat { ab <- runif(2, 0.7, 3); if (sum(abs(ab - 1)) > 0.5) break }; c(a = ab[1], b = ab[2]) },
    mixnorm = c(w = runif(1, 0.3, 0.7), m1 = runif(1, -2, -0.5), s1 = runif(1, 0.4, 1), m2 = runif(1, 0.5, 2), s2 = runif(1, 0.4, 1)),
    bernoulli = c(p = if (runif(1) < 0.5) runif(1, 0.15, 0.4) else runif(1, 0.6, 0.85)))
  list(fam = f, par = par)
}
draw_cov <- function(cs, n) switch(cs$fam,
  gamma = rgamma(n, cs$par[["shape"]], 1), lognormal = rlnorm(n, 0, cs$par[["sdlog"]]), beta = rbeta(n, cs$par[["a"]], cs$par[["b"]]),
  mixnorm = { k <- runif(n) < cs$par[["w"]]; a <- rnorm(n, cs$par[["m1"]], cs$par[["s1"]]); b <- rnorm(n, cs$par[["m2"]], cs$par[["s2"]]); ifelse(k, a, b) },
  bernoulli = rbinom(n, 1, cs$par[["p"]]))

## ---------------------------------------------------------------- strength
## STRENGTH.csv (pilot): s ~ U(s_lo, s_hi) per subtype and n. Part 2 may scale a range per K group
## (bin, ord), p band (1-3, 4-7, 8-15 or all) and type, from STRENGTH_SCALE_p2.csv (missing rows mean 1).
pband_of <- function(p) if (p <= 3) "1-3" else if (p <= 7) "4-7" else "8-15"
scale_mult <- function(scale, K, p, type) {
  if (is.null(scale) || !nrow(scale)) return(1)
  kg <- if (K == 2) "bin" else "ord"
  r <- scale[scale$kgroup == kg & scale$type == type & scale$pband == pband_of(p), ]
  if (!nrow(r)) r <- scale[scale$kgroup == kg & scale$type == type & scale$pband == "all", ]
  if (nrow(r)) r$mult[1] else 1
}
load_tables <- function(part) {
  st <- read.csv(file.path(RES, "STRENGTH.csv"), stringsAsFactors = FALSE)
  f2 <- file.path(RES, "STRENGTH_SCALE_p2.csv")
  sc <- if (part == 2 && file.exists(f2)) read.csv(f2, stringsAsFactors = FALSE, colClasses = c(pband = "character")) else NULL
  list(strength = st, scale = sc)
}

## ---------------------------------------------------------------- spec of one data set
draw_p <- function(part, n, type) {
  if (part == 1) {                                            # a small family, not used in the paper
    if (runif(1) < 0.8) { if (type == "interaction") sample(2:3, 1) else sample(1:3, 1, prob = c(0.3, 0.4, 0.3)) } else sample(4:6, 1)
  } else {
    lo <- if (type == "interaction") 2L else 1L; hi <- PMAX2[[as.character(n)]]
    lo - 1L + sample.int(hi - lo + 1L, 1)
  }
}
place_misfit <- function(cov, sname, type) {
  p <- length(cov); forced <- 0L
  fams <- function() vapply(cov, `[[`, "", "fam")
  pick <- function(v) v[sample.int(length(v), 1)]
  need <- switch(type, smooth = if (sname %in% c("log", "sqrt")) POSI else CONT, interaction = CONT, NULL)
  if (!is.null(need) && !any(fams() %in% need)) { k <- sample.int(p, 1); cov[[k]] <- draw_cov_spec(need); forced <- 1L }
  f <- fams()
  car <- switch(type,
    smooth = pick(which(f %in% need)),
    interaction = { pr <- combn(p, 2); ok <- f[pr[1, ]] %in% CONT | f[pr[2, ]] %in% CONT; pr[, pick(which(ok))] },
    npo = , scale = sample.int(p, 1),
    integer(0))
  list(cov = cov, car = as.integer(car), forced = forced)
}
draw_spec <- function(part, tabs) {
  K <- if (part == 1) sample(3:5, 1) else if (runif(1) < 0.4) 2L else sample(3:5, 1)
  n <- NS[sample.int(4, 1)]
  types <- if (K == 2L) setdiff(TYPES, "npo") else TYPES      # no npo for binary data
  sub <- if (runif(1) < 0.4) 0L else {
    t <- types[sample.int(length(types), 1)]; cs <- SUB$code[SUB$type == t]; cs[sample.int(length(cs), 1)] }
  sname <- SUB$sub[SUB$code == sub]; type <- SUB$type[SUB$code == sub]
  p <- draw_p(part, n, type)
  cov <- lapply(seq_len(p), function(k) draw_cov_spec(COVFAM))
  pl <- place_misfit(cov, sname, type)
  beta <- sample(c(-1, 1), p, replace = TRUE) * runif(p, 0.3, 1.0)
  repeat { g <- rgamma(K, 4); pr <- g / sum(g); if (min(pr) >= 0.07) break }   # Dirichlet(4, ..., 4), no tiny category
  s <- if (sub == 0) 0 else {
    st <- tabs$strength[tabs$strength$sub == sname & tabs$strength$n == n, ]
    m <- scale_mult(tabs$scale, K, p, type); runif(1, m * st$s_lo, m * st$s_hi) }
  extra <- list(q = runif(1, 0.3, 0.7), pi = runif(1, 0.25, 0.5), w = { v <- rnorm(p); v / sqrt(sum(v^2)) })
  perm <- sample.int(p)                                        # column j of the data is generated column perm[j]
  list(part = part, K = K, n = n, sub = sub, sname = sname, type = type, p = p, cov = pl$cov, car = pl$car,
       forced = pl$forced, beta = beta, probs = pr, s = s, extra = extra, perm = perm)
}
## meta fields that come from the spec; carriers are given as columns after the permutation
spec_meta <- function(sp) {
  fam <- vapply(sp$cov, `[[`, "", "fam")[sp$perm]
  car <- match(sp$car, sp$perm)
  m <- c(label = as.numeric(sp$sub > 0), type = TYPE_CODE[[sp$type]], sub = sp$sub, s = sp$s, n = sp$n, K = sp$K,
         p = sp$p, car1 = if (length(car) >= 1) car[1] else 0, car2 = if (length(car) >= 2) car[2] else 0,
         forced = sp$forced, nbin = sum(fam == "bernoulli"))
  ff <- pp <- rep(0, PMAX_META); ff[seq_len(sp$p)] <- FAM_CODE[fam]; pp[seq_len(sp$p)] <- sp$perm
  c(m, setNames(ff, paste0("fam_", seq_len(PMAX_META))), setNames(pp, paste0("perm_", seq_len(PMAX_META))))
}

## ---------------------------------------------------------------- data of one data set
resid_std <- function(h, Z) {
  r <- resid(lm.fit(cbind(1, Z), h)); s <- sd(r)
  if (!is.finite(s) || s < 1e-10) stop("degenerate misfit term")
  r / s
}
gen_data <- function(sp) {
  n <- sp$n; K <- sp$K; J <- K - 1L; c1 <- sp$car[1]; c2 <- sp$car[2]
  X <- vapply(sp$cov, draw_cov, numeric(n), n = n); X <- matrix(X, n, sp$p)
  Z <- scale(X); Z[!is.finite(Z)] <- 0
  eta <- drop(Z %*% sp$beta); alpha <- qlogis(cumsum(sp$probs)[1:J]); s <- sp$s; e <- sp$extra
  LIN <- matrix(eta, n, J); Fz <- plogis; scl <- rep(1, n)
  switch(sp$sname,
    quad = { LIN <- LIN + s * resid_std(Z[, c1]^2, Z) },
    log = { LIN <- LIN + s * resid_std(log(X[, c1]), Z) },
    sqrt = { LIN <- LIN + s * resid_std(sqrt(X[, c1]), Z) },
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
  y <- 1L + rowSums(runif(n) > G)
  X <- X[, sp$perm, drop = FALSE]; colnames(X) <- paste0("x", seq_len(sp$p))
  list(y = as.integer(y), X = X, nclamp = nclamp)
}

## ---------------------------------------------------------------- fingerprints (a repeat means a broken RNG stream)
# The key holds the stream state after the data as well: with one Bernoulli covariate, sum(y * (1:n)) and sum(X)
# are small integers and two different data sets can share them (T of part 1: dseeds 1110052843 and 1110171902,
# n = 100, K = 4). A broken stream repeats the state too, so it is still caught.
.FPSEEN <- new.env(hash = TRUE)
check_fp <- function(fy, fx, ds, rng = 0) {
  key <- sprintf("%.17g|%.17g|%.0f", fy, fx, rng)
  if (!is.null(.FPSEEN[[key]])) {
    msg <- sprintf("fingerprint repeat: dseed %.0f has the data of dseed %.0f", ds, .FPSEEN[[key]])
    stop(structure(class = c("fp_repeat", "error", "condition"), list(message = msg, call = NULL)))
  }
  assign(key, ds, envir = .FPSEEN)
}

## ---------------------------------------------------------------- refits (V) and training copies (T)
draw_refits <- function(fit0, X, K, B) {
  blocks <- vector("list", B); miss <- 0L; redraws <- 0L; t0 <- proc.time()[["elapsed"]]
  for (b in seq_len(B)) {
    for (tr in 0:MAXREDRAW) {
      ys <- rcat(fit0$P); fb <- fit_cum(onehot(ys, K), X, start = fit0$psi)
      if (isTRUE(fb$ok)) break
      if (tr < MAXREDRAW) redraws <- redraws + 1L
    }
    if (!isTRUE(fb$ok)) miss <- miss + 1L
    blocks[[b]] <- list(ok = isTRUE(fb$ok), ys = ys, psi = if (isTRUE(fb$ok)) fb$psi else rep(NaN, length(fit0$psi)))
  }
  list(blocks = blocks, miss = miss, redraws = redraws, t = proc.time()[["elapsed"]] - t0)
}

## ---------------------------------------------------------------- one data set
META <- c("dseed", "part", "pool", "label", "type", "sub", "s", "n", "K", "p", "fp_y", "fp_x", "fp_rng",
          "car1", "car2", "forced", "nbin", "boot_kind", "boot_missing", "boot_redraws", "nclamp",
          "t_data_fit", "t_boot", "t_rivals", "fit_ok", paste0("p_", RIV), paste0("t_", RIV),
          paste0("fam_", seq_len(PMAX_META)), paste0("perm_", seq_len(PMAX_META)))
fpath <- function(part, pool, i) file.path(DATA, paste0("p", part), pool, sprintf("d%08d.bin", i))

one_set <- function(part, pool, i, cfg, tabs) {
  f <- fpath(part, pool, i); if (file.exists(f)) return("skip")
  m <- setNames(rep(NaN, length(META)), META)
  ds <- dseed_of(part, pool, i); m[c("dseed", "part", "pool")] <- c(ds, part, POOL_CODE[[pool]])
  X <- NULL; y <- NULL; psi <- NULL; blocks <- list(); kind <- 0L
  tryCatch({
    RNGkind("L'Ecuyer-CMRG"); set.seed(ds); s0 <- .Random.seed
    sp <- draw_spec(part, tabs); sm <- spec_meta(sp); m[names(sm)] <- sm
    t0 <- proc.time()[["elapsed"]]
    d <- gen_data(sp); y <- d$y; K <- sp$K; Y <- onehot(y, K); m[["nclamp"]] <- d$nclamp
    m[c("fp_y", "fp_x", "fp_rng")] <- c(sum(y * seq_along(y)), sum(d$X), .Random.seed[2])
    check_fp(m[["fp_y"]], m[["fp_x"]], ds, m[["fp_rng"]])
    fit0 <- fit_cum(Y, d$X)
    m[["fit_ok"]] <- as.numeric(isTRUE(fit0$ok)); m[["t_data_fit"]] <- proc.time()[["elapsed"]] - t0
    if (isTRUE(fit0$ok)) {
      X <- d$X; psi <- fit0$psi
      if (cfg$boot > 0) {
        r <- draw_refits(fit0, X, K, cfg$boot); kind <- 1L; blocks <- r$blocks
        m[c("boot_missing", "boot_redraws", "t_boot")] <- c(r$miss, r$redraws, r$t)
      } else if (cfg$copies > 0) {
        assign(".Random.seed", parallel::nextRNGStream(s0), envir = .GlobalEnv)   # own stream for the copies
        r <- draw_refits(fit0, X, K, cfg$copies); kind <- 2L; blocks <- r$blocks
        m[c("boot_missing", "boot_redraws", "t_boot")] <- c(r$miss, r$redraws, r$t)
      }
      if (cfg$rivals > 0) {
        t1 <- proc.time()[["elapsed"]]; rv <- rivals_inline(y, Y, X, fit0); m[names(rv)] <- rv
        m[["t_rivals"]] <- proc.time()[["elapsed"]] - t1
      }
    }
    m[["boot_kind"]] <- kind
    write_set(f, m, X, y, psi, blocks, kind)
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

## binary layout v2 (little-endian):
##   int32[10]  magic 20261211, version 2, n, K, p, q, Bwritten, status (0 ok, 1 fit_fail, 2 error), nmeta, kind
##              (kind: 0 none, 1 evaluation refits, 2 training copies)
##   float64[nmeta] meta (names META)
##   if ok: float64 X[n*p] (column-major, columns already permuted), int8 y[n], float64 psi[q]
##   Bwritten blocks: int8 ok, int8 ys[n], float64 psi_b[q]
write_set <- function(f, m, X, y, psi, blocks, kind, msg = NULL) {
  dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE)
  tmp <- paste0(f, ".part"); con <- file(tmp, "wb")
  status <- if (!is.null(msg)) 2L else if (is.null(X)) 1L else 0L
  n <- if (status == 0L) nrow(X) else 0L; p <- if (status == 0L) ncol(X) else 0L; q <- if (status == 0L) length(psi) else 0L
  K <- if (is.finite(m[["K"]])) as.integer(m[["K"]]) else 0L
  writeBin(as.integer(c(MAGIC, 2L, n, K, p, q, if (status == 0L) length(blocks) else 0L, status, length(m), kind)),
           con, size = 4, endian = "little")
  writeBin(as.double(m), con, size = 8, endian = "little")
  if (status == 0L) {
    writeBin(as.double(X), con, size = 8, endian = "little"); writeBin(as.integer(y), con, size = 1)
    writeBin(as.double(psi), con, size = 8, endian = "little")
    for (bl in blocks) { writeBin(as.integer(bl$ok), con, size = 1); writeBin(as.integer(bl$ys), con, size = 1)
      writeBin(as.double(bl$psi), con, size = 8, endian = "little") }
  }
  close(con)
  if (!is.null(msg)) writeLines(msg, paste0(f, ".err"))
  file.rename(tmp, f)
}
read_meta <- function(f) {
  con <- file(f, "rb"); on.exit(close(con))
  h <- readBin(con, "integer", 10, size = 4, endian = "little")
  if (h[1] != MAGIC) stop("bad magic in ", f)
  setNames(readBin(con, "double", h[9], size = 8, endian = "little"), META[seq_len(h[9])])
}

## ---------------------------------------------------------------- slow binary rivals on regenerated data
slow_one <- function(part, pool, i, what, outdir, tabs) {
  f <- file.path(outdir, sprintf("d%08d.csv", i)); if (file.exists(f)) return("skip")
  ds <- dseed_of(part, pool, i)
  RNGkind("L'Ecuyer-CMRG"); set.seed(ds)
  sp <- draw_spec(part, tabs)
  # a set the generator rejects (its pool file has a failed status) has no data to test; without this catch one such
  # set would stop the whole run
  d <- tryCatch(gen_data(sp), error = function(e) e)
  if (inherits(d, "error")) return(paste("no data:", conditionMessage(d)))
  fy <- sum(d$y * seq_along(d$y)); fx <- sum(d$X); check_fp(fy, fx, ds, .Random.seed[2])
  r <- if (sp$K == 2L) rivals_slow(d$y, d$X, ds, if (what == "main") SLOW_MAIN else "bagoft") else c()
  row <- data.frame(file = sprintf("d%08d.bin", i), i = i, dseed = ds, fp_y = fy, fp_x = fx, n = sp$n, K = sp$K,
                    p = sp$p, label = as.numeric(sp$sub > 0), type = TYPE_CODE[[sp$type]], sub = sp$sub, s = sp$s, t(r))
  dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
  write.csv(row, paste0(f, ".part"), row.names = FALSE); file.rename(paste0(f, ".part"), f)
  "ok"
}

## ---------------------------------------------------------------- workers
worker_init <- function(code, part, rivals) {
  Sys.setenv(GOF_CODE = code)
  source(file.path(code, "engine.R")); source(file.path(code, "simulate_basic.R"))
  TABS <<- load_tables(part)
  if (rivals) rivals_init()
  NULL
}

## ---------------------------------------------------------------- main
if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE); MODE <- args[1]
  kv <- strsplit(args[-1], "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1))
  arg <- function(k, def = NULL) if (k %in% names(A)) A[[k]] else if (!is.null(def)) def else stop("missing argument ", k, "=")
  if (!nzchar(DATA) || !nzchar(RES)) stop("set GOF_DATA and GOF_RES (and GOF_CODE if this script is not in the code folder)")
  source(file.path(CODE, "engine.R"))
  PART <- as.integer(arg("part")); POOL <- arg("pool"); FROM <- as.integer(arg("from")); TO <- as.integer(arg("to"))
  if (!POOL %in% names(POOL_CODE) || TO - FROM >= 1e7 || FROM < 1) stop("bad pool or range")
  library(parallel)
  if (MODE == "pool") {
    NW <- as.integer(arg("workers")); cfg <- list(boot = as.integer(arg("boot", "0")), copies = as.integer(arg("copies", "0")),
                                                 rivals = as.integer(arg("rivals", "0")))
    cl <- makeCluster(NW)
    invisible(clusterCall(cl, worker_init, CODE, PART, cfg$rivals > 0)); t0 <- Sys.time()
    st <- parLapplyLB(cl, FROM:TO, function(i, part, pool, cfg) one_set(part, pool, i, cfg, TABS),
                      part = PART, pool = POOL, cfg = cfg, chunk.size = 1)
    stopCluster(cl)
    cat(sprintf("pool p%d/%s %d..%d (boot %d, copies %d, rivals %d):\n", PART, POOL, FROM, TO, cfg$boot, cfg$copies, cfg$rivals))
    print(table(unlist(st))); print(Sys.time() - t0)
  } else if (MODE == "slow") {
    NW <- as.integer(arg("workers")); what <- arg("what", "main")
    tabs <- load_tables(PART)
    sp <- lapply(FROM:TO, function(i) { RNGkind("L'Ecuyer-CMRG"); set.seed(dseed_of(PART, POOL, i)); draw_spec(PART, tabs) })
    K <- vapply(sp, `[[`, 0, "K"); n <- vapply(sp, `[[`, 0, "n"); ty <- vapply(sp, `[[`, "", "type"); ids <- FROM:TO
    if (what == "main") ids <- ids[K == 2] else {
      nulls <- as.integer(arg("nulls", "50")); per <- as.integer(arg("per", "20")); keep <- c()
      for (nn in NS) for (tt in c("null", setdiff(TYPES, "npo"))) {
        w <- ids[K == 2 & n == nn & ty == tt]; keep <- c(keep, head(w, if (tt == "null") nulls else per)) }
      ids <- sort(keep)
    }
    ids <- head(ids, as.integer(arg("limit", "1000000")))      # limit=N: the first N of them only (timing runs)
    outdir <- file.path(DATA, paste0("p", PART), paste0(POOL, "_", what))
    cat(sprintf("slow %s on p%d/%s %d..%d: %d binary data sets -> %s\n", what, PART, POOL, FROM, TO, length(ids), outdir))
    cl <- makeCluster(NW)
    invisible(clusterCall(cl, worker_init, CODE, PART, TRUE)); t0 <- Sys.time()
    st <- parLapplyLB(cl, ids, function(i, part, pool, what, outdir) slow_one(part, pool, i, what, outdir, TABS),
                      part = PART, pool = POOL, what = what, outdir = outdir, chunk.size = 1)
    stopCluster(cl)
    print(table(unlist(st))); print(Sys.time() - t0)
  } else if (MODE == "specs") {
    tabs <- load_tables(PART)
    sp <- lapply(FROM:TO, function(i) { RNGkind("L'Ecuyer-CMRG"); set.seed(dseed_of(PART, POOL, i)); draw_spec(PART, tabs) })
    dir.create(file.path(DATA, "specs"), recursive = TRUE, showWarnings = FALSE)
    saveRDS(sp, file.path(DATA, "specs", sprintf("p%d_%s_%d_%d.rds", PART, POOL, FROM, TO)))
  } else stop("unknown mode ", MODE)
}
