# published_tests.R -- the published goodness-of-fit tests used as rivals (sourced by simulate_basic.R).
#
# Every test is called through its own package with the package defaults and its own reference distribution.
# Each call runs inside keep_rng() (some packages call set.seed inside) and inside tryCatch (a failure gives NA,
# never a lost data set). Tests that draw random numbers run under Mersenne-Twister with a seed of their own.
#   ordinal, K >= 3:
#     po            score test of proportional odds (Peterson and Harrell 1990): the engine's efficient score for
#                   category-specific slopes of every covariate, chi-square with p(K - 2) df
#     brant         Brant (1990) Wald test, the engine's code (symmetric covariance; checked against gofcat)
#     brant_gofcat  gofcat::brant.test on MASS::polr, as shipped (gofcat 0.1.2 copies the (u, v) covariance block
#                   into (v, u) without transposing it), omnibus line
#     lipsitz       generalhoslem::lipsitz.test on MASS::polr, package default g = 10
#     hlord         ordinal Hosmer-Lemeshow, generalhoslem::logitgof(ord = TRUE, g = 10) on the fitted probabilities
#   binary, K = 2:
#     hl            Hosmer-Lemeshow, generalhoslem::logitgof(g = 10)
#     lecessie      le Cessie-van Houwelingen, rms::lrm(explicit formula, x = TRUE, y = TRUE), residuals type "gof"
#   binary, slow (run apart from the data, mode "slow" of simulate_basic.R):
#     proj          ebrahim.gof::projection.gof, defaults (B = 1000 model-based bootstrap)
#     grp           GRPtests::GRPtest(X, y, fam = "binomial"), defaults
#     bagoft        BAGofT::BAGofT(testGlmBi(logit), parRF(), nsplits = 100, ne = floor(5 sqrt(n)), nsim = 100);
#                   its p.value (splits combined by the mean), never pmin

RIV <- c("po", "brant", "brant_gofcat", "lipsitz", "hlord", "hl", "lecessie")
SLOW_MAIN <- c("proj", "grp")

rivals_init <- function() {
  suppressMessages({ library(MASS); library(generalhoslem) })        # lipsitz.test needs reshape attached
  for (p in c("gofcat", "rms", "ebrahim.gof", "GRPtests", "BAGofT"))
    if (!requireNamespace(p, quietly = TRUE)) warning("package ", p, " is missing; its rival will be NA")
  options(ranger.num.threads = 1)            # GRPtest grows ranger forests; one thread per R worker
  invisible(NULL)
}

## save and restore the RNG state around a call (a package that seeds itself cannot move our stream)
keep_rng <- function(expr) {
  had <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  old <- if (had) get(".Random.seed", envir = .GlobalEnv, inherits = FALSE) else NULL
  on.exit(if (had) assign(".Random.seed", old, envir = .GlobalEnv)
          else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) rm(".Random.seed", envir = .GlobalEnv))
  expr
}
## a test with its own random numbers: Mersenne-Twister, its own seed, our stream and kind restored afterwards
with_seed_mt <- function(seed, fun) {
  had <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  old <- if (had) get(".Random.seed", envir = .GlobalEnv, inherits = FALSE) else NULL
  kind <- RNGkind()
  on.exit({ RNGkind(kind[1], kind[2], kind[3]); if (had) assign(".Random.seed", old, envir = .GlobalEnv) })
  RNGkind("Mersenne-Twister", "Inversion", "Rejection"); set.seed(seed)
  fun()
}
seed_rival <- function(ds, r) as.integer((ds %% 2e8) * 4 + r)

rhs_of <- function(X) paste(colnames(X), collapse = " + ")

po_score_p <- function(Y, X, fit0) {
  J <- ncol(Y) - 1L; k <- ncol(X) * (J - 1L)
  ev <- cum_eval(c(fit0$psi, rep(0, k)), Y, X, W = X, link = "logit")
  es <- eff_score(ev$U, ev$I, length(fit0$psi) + seq_len(k))
  quad_p(es$S, es$V)[["p"]]
}

## the cheap rivals, computed with the data set in pool mode (V only)
rivals_inline <- function(y, Y, X, fit0) {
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
    t_polr <- proc.time()[["elapsed"]] - t0                  # both polr-based tests pay for the polr fit
    run("brant_gofcat", function() { b <- gofcat::brant.test(pm); pchisq(b$chisq[1], b$df[1], lower.tail = FALSE) }, t_polr)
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

## the slow binary rivals (mode "slow"): projection.gof and GRPtest, or BAGofT
rivals_slow <- function(y, X, ds, what) {
  y01 <- as.integer(y == 2L)
  db <- data.frame(y = y01, X)                                 # a fresh data frame (BAGofT returns p = 0 on a model frame)
  fml <- as.formula(paste("y ~", rhs_of(X)), env = globalenv())
  out <- list()
  run <- function(name, r, fun) {
    t0 <- proc.time()[["elapsed"]]
    v <- tryCatch(suppressWarnings(suppressMessages(with_seed_mt(seed_rival(ds, r), fun))), error = function(e) NA_real_)
    v <- suppressWarnings(as.numeric(v)[1]); if (!is.finite(v)) v <- NA_real_
    out[[paste0("p_", name)]] <<- v; out[[paste0("t_", name)]] <<- proc.time()[["elapsed"]] - t0
  }
  if ("proj" %in% what) run("proj", 1, function() {
    g <- glm(fml, family = binomial, data = db); ebrahim.gof::projection.gof(g)$p.value })
  if ("grp" %in% what) run("grp", 2, function() GRPtests::GRPtest(X, y01, fam = "binomial"))
  if ("bagoft" %in% what) run("bagoft", 3, function() {
    res <- NULL
    invisible(capture.output(res <- BAGofT::BAGofT(testModel = BAGofT::testGlmBi(formula = fml, link = "logit"),
                                                   parFun = BAGofT::parRF(), data = db, nsplits = 100,
                                                   ne = floor(5 * sqrt(nrow(db))), nsim = 100)))
    res$p.value })
  unlist(out)
}
