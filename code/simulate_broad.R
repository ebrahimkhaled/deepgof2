# simulate_broad.R -- the broad family of simulated data sets.
#
# Same file layout, META, null fit, refits, training copies and rivals as simulate_basic.R, which this file sources; only the
# design of a data set and the misfit generator are replaced:
#   * covariates are variables of seven families: gamma, lognormal, beta, two-component normal mixture, count
#     (negative binomial), Bernoulli, and a factor with 3 or 4 levels coded as dummy columns (level 1 = reference).
#     In 70% of the data sets with two or more variables the variables are joined by a Gaussian copula whose
#     correlation matrix comes from a random one- or two-factor model; otherwise they are independent;
#   * seven misfit subtypes are added to the twelve of the basic family (codes 13-19):
#       hinge  (smooth)       max(0, x - x_q), knot at a random quantile q
#       sine   (smooth)       sin(omega z + phase), omega 1.5-3.5
#       catint (interaction)  product of two binary columns of different variables (Bernoulli or factor dummies)
#       int3   (interaction)  product of three columns of different variables, at least one continuous
#       aranda (link)         Aranda-Ordaz asymmetric link, lambda in [.08, .5] or [2, 7.4], quartiles matched to
#                             the logistic, linear predictor times s as for the other links
#       flip   (link)         a share s of the outcomes moved to a neighbouring category (binary: swapped); the
#                             linear predictor is first multiplied by s_eta in [1, 3] so the plateaus can show
#       npom   (npo)          non-proportional odds along a standardised mix of 2 or 3 covariates
#     Every additive term is residualised on the standardised main effects and scaled to unit SD, as in the basic family, so s
#     has the same meaning for every additive subtype.
#
# Usage: Rscript simulate_broad.R <mode> key=value ...   (modes pool, slow and specs, keys as simulate_basic.R; part=3)
# Paths: GOF_CODE (this folder), GOF_DATA (data root), GOF_RES (holds STRENGTH_broad.csv and STRENGTH_SCALE_p2.csv).
# Seeds: dseed = 1e9 + 1e8 * 3 + 1e7 * code(pool) + i.

this_dir_f <- function() {
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) else getwd()
}
CODE_F <- Sys.getenv("GOF_CODE"); if (!nzchar(CODE_F)) CODE_F <- this_dir_f()
Sys.setenv(GOF_CODE = CODE_F)
source(file.path(CODE_F, "simulate_basic.R"))            # META, write_set, resid_std, GL, draw_refits, rivals, one_set ...

SUB_F <- rbind(SUB, data.frame(code = 13:19,
  type = c("smooth", "smooth", "interaction", "interaction", "link", "link", "npo"),
  sub = c("hinge", "sine", "catint", "int3", "aranda", "flip", "npom"), stringsAsFactors = FALSE))

## ---------------------------------------------------------------- covariate variables
COVFAM_F <- c("gamma", "lognormal", "beta", "mixnorm", "count", "bernoulli", "factor")
CONT_F <- c("gamma", "lognormal", "beta", "mixnorm", "count"); POSI_F <- c("gamma", "lognormal", "beta")
BIN_F <- c("bernoulli", "factor")
FAM_CODE_F <- c(gamma = 1, lognormal = 2, beta = 3, mixnorm = 4, bernoulli = 5, count = 6, factor = 7)

draw_var <- function(fams, room) {
  if (room < 2) fams <- setdiff(fams, "factor")
  f <- fams[sample.int(length(fams), 1)]
  par <- switch(f,
    gamma = c(shape = runif(1, 1.5, 6)),
    lognormal = c(sdlog = runif(1, 0.3, 0.9)),
    beta = { repeat { ab <- runif(2, 0.7, 3); if (sum(abs(ab - 1)) > 0.5) break }; c(a = ab[1], b = ab[2]) },
    mixnorm = c(w = runif(1, 0.3, 0.7), m1 = runif(1, -2, -0.5), s1 = runif(1, 0.4, 1), m2 = runif(1, 0.5, 2), s2 = runif(1, 0.4, 1)),
    count = c(mu = runif(1, 1, 12), size = runif(1, 1, 6)),
    bernoulli = c(p = if (runif(1) < 0.5) runif(1, 0.15, 0.4) else runif(1, 0.6, 0.85)),
    factor = { L <- if (room >= 3 && runif(1) < 0.5) 4L else 3L
      repeat { g <- rgamma(L, 3); pr <- g / sum(g); if (min(pr) >= 0.08 && all(abs(pr - 0.5) >= 0.1)) break }; pr })
  list(fam = f, par = par, ncol = if (f == "factor") length(par) - 1L else 1L)
}
draw_vars <- function(p) {
  vars <- list(); used <- 0L
  while (used < p) { v <- draw_var(COVFAM_F, p - used); vars[[length(vars) + 1L]] <- v; used <- used + v$ncol }
  vars
}
var_of_col <- function(vars) rep(seq_along(vars), vapply(vars, `[[`, 0L, "ncol"))
fam_of_col <- function(vars) rep(vapply(vars, `[[`, "", "fam"), vapply(vars, `[[`, 0L, "ncol"))
p1_of_col <- function(vars) unlist(lapply(vars, function(v)            # P(column = 1) of the binary columns
  switch(v$fam, bernoulli = v$par[["p"]], factor = v$par[-1], rep(NA_real_, v$ncol))))

## ---------------------------------------------------------------- misfit placement
# Eligible carriers: a vector of columns (one carrier) or a matrix with one candidate pair or triple per column.
eligible <- function(vars, sname) {
  cf <- fam_of_col(vars); cv <- var_of_col(vars); p <- length(cf)
  cont <- cf %in% CONT_F; bin <- cf %in% BIN_F
  tuples <- function(k) if (p >= k) combn(p, k) else matrix(0L, k, 0)
  switch(sname,
    quad = , step = , hinge = , sine = which(cont),
    log = , sqrt = which(cf %in% POSI_F),
    int = { pr <- tuples(2); pr[, cv[pr[1, ]] != cv[pr[2, ]] & (cont[pr[1, ]] | cont[pr[2, ]]), drop = FALSE] },
    catint = { pr <- tuples(2); q <- p1_of_col(vars); a <- pr[1, ]; b <- pr[2, ]
      cell <- pmin(q[a] * q[b], q[a] * (1 - q[b]), (1 - q[a]) * q[b], (1 - q[a]) * (1 - q[b]))
      pr[, bin[a] & bin[b] & cv[a] != cv[b] & !is.na(cell) & cell >= 0.03, drop = FALSE] },
    int3 = { tr <- tuples(3); a <- tr[1, ]; b <- tr[2, ]; d <- tr[3, ]
      tr[, cv[a] != cv[b] & cv[a] != cv[d] & cv[b] != cv[d] & (cont[a] | cont[b] | cont[d]), drop = FALSE] },
    npom = if (length(vars) >= 2) seq_len(p) else integer(0),
    npo = , scale = seq_len(p),
    integer(0))
}
none_left <- function(e) length(e) == 0 || (is.matrix(e) && ncol(e) == 0)
# One repair step when no carrier is eligible: a random variable is split (a factor becomes single-column variables)
# or redrawn from the families the subtype needs. The number of columns never changes.
repair <- function(vars, sname) {
  need <- switch(sname, log = , sqrt = POSI_F, quad = , step = , hinge = , sine = , int = , int3 = CONT_F,
                 catint = "bernoulli", NULL)
  single <- setdiff(COVFAM_F, "factor")
  k <- sample.int(length(vars), 1); v <- vars[[k]]
  if (v$ncol > 1L) {
    new <- c(list(draw_var(if (is.null(need)) single else need, 1L)), lapply(seq_len(v$ncol - 1L), function(j) draw_var(single, 1L)))
    vars <- c(vars[seq_len(k - 1L)], new, vars[-seq_len(k)])
  } else if (!is.null(need)) vars[[k]] <- draw_var(need, 1L)
  vars
}
place_misfit_f <- function(vars, sname, type) {
  if (type %in% c("null", "link", "mixture")) return(list(vars = vars, car = integer(0), forced = 0L))
  forced <- 0L; e <- eligible(vars, sname)
  while (none_left(e) && forced < 50L) { vars <- repair(vars, sname); forced <- forced + 1L; e <- eligible(vars, sname) }
  if (none_left(e)) stop("no eligible carrier after 50 repairs")
  pick <- function(v) v[sample.int(length(v), 1)]
  car <- if (is.matrix(e)) e[, sample.int(ncol(e), 1)] else if (sname == "npom") {
    cv <- var_of_col(vars); ux <- unique(cv); m <- if (length(ux) >= 3 && runif(1) < 0.5) 3L else 2L
    vapply(ux[sample.int(length(ux), m)], function(v) pick(which(cv == v)), 0L)
  } else pick(e)
  list(vars = vars, car = as.integer(car), forced = forced)
}

## ---------------------------------------------------------------- correlation and the design matrix
draw_corr <- function(V) {
  if (V < 2 || runif(1) < 0.3) return(NULL)
  k <- if (V >= 3 && runif(1) < 0.5) 2L else 1L
  L <- matrix(rnorm(V * k, 0, runif(1, 0.3, 1.2)), V, k)
  cov2cor(L %*% t(L) + diag(V))
}
qmixnorm <- function(u, par) {
  w <- par[["w"]]; m1 <- par[["m1"]]; s1 <- par[["s1"]]; m2 <- par[["m2"]]; s2 <- par[["s2"]]
  g <- seq(min(m1 - 7 * s1, m2 - 7 * s2), max(m1 + 7 * s1, m2 + 7 * s2), length.out = 4001)
  cdf <- w * pnorm(g, m1, s1) + (1 - w) * pnorm(g, m2, s2); keep <- !duplicated(cdf)
  approx(cdf[keep], g[keep], xout = u, rule = 2)$y
}
var_values <- function(v, u) switch(v$fam,
  gamma = qgamma(u, v$par[["shape"]], 1), lognormal = qlnorm(u, 0, v$par[["sdlog"]]),
  beta = qbeta(u, v$par[["a"]], v$par[["b"]]), mixnorm = qmixnorm(u, v$par),
  count = qnbinom(u, size = v$par[["size"]], mu = v$par[["mu"]]),
  bernoulli = as.numeric(u > 1 - v$par[["p"]]),
  factor = { lev <- 1L + findInterval(u, cumsum(v$par)[-length(v$par)])
    vapply(2:length(v$par), function(l) as.numeric(lev == l), numeric(length(u))) })
draw_design <- function(sp, n) {
  V <- length(sp$vars)
  Zl <- matrix(rnorm(n * V), n, V)
  if (!is.null(sp$R)) Zl <- Zl %*% chol(sp$R)
  U <- pnorm(Zl)
  matrix(do.call(cbind, lapply(seq_len(V), function(v) var_values(sp$vars[[v]], U[, v]))), n, sp$p)
}

## ---------------------------------------------------------------- links of the new subtypes
ao_q <- function(u, lam) log(expm1(-lam * log1p(-u)) / lam)           # quantile of the Aranda-Ordaz cdf
ao_F <- function(z, lam) -expm1(-log1p(lam * exp(z)) / lam)            # 1 - (1 + lam e^z)^(-1/lam); lam = 1 is logit

## ---------------------------------------------------------------- spec, meta and data of one data set
load_tables_f <- function(part) {
  list(strength = read.csv(file.path(RES, "STRENGTH_broad.csv"), stringsAsFactors = FALSE),
       scale = read.csv(file.path(RES, "STRENGTH_SCALE_p2.csv"), stringsAsFactors = FALSE, colClasses = c(pband = "character")))
}
draw_spec_f <- function(part, tabs) {
  K <- if (runif(1) < 0.4) 2L else sample(3:5, 1)
  n <- NS[sample.int(4, 1)]
  types <- if (K == 2L) setdiff(TYPES, "npo") else TYPES
  sub <- if (runif(1) < 0.4) 0L else {
    t <- types[sample.int(length(types), 1)]; cs <- SUB_F$code[SUB_F$type == t]; cs[sample.int(length(cs), 1)] }
  sname <- SUB_F$sub[SUB_F$code == sub]; type <- SUB_F$type[SUB_F$code == sub]
  lo <- if (sname == "int3") 3L else if (sname %in% c("int", "catint", "npom")) 2L else 1L
  hi <- PMAX2[[as.character(n)]]; p <- lo - 1L + sample.int(hi - lo + 1L, 1)
  pl <- place_misfit_f(draw_vars(p), sname, type)
  R <- draw_corr(length(pl$vars))
  beta <- sample(c(-1, 1), p, replace = TRUE) * runif(p, 0.3, 1.0)
  repeat { g <- rgamma(K, 4); pr <- g / sum(g); if (min(pr) >= 0.07) break }
  s <- if (sub == 0) 0 else {
    st <- tabs$strength[tabs$strength$sub == sname & tabs$strength$n == n, ]
    m <- scale_mult(tabs$scale, K, p, type); runif(1, m * st$s_lo, m * st$s_hi) }
  extra <- list(q = runif(1, 0.3, 0.7), pi = runif(1, 0.25, 0.5), w = { v <- rnorm(p); v / sqrt(sum(v^2)) },
                omega = runif(1, 1.5, 3.5), phase = runif(1, 0, 2 * pi),
                lambda = exp(if (runif(1) < 0.5) runif(1, -2.5, -0.7) else runif(1, 0.7, 2)),
                s_eta = runif(1, 1, 3), wn = rnorm(3))
  perm <- sample.int(p)                                        # column j of the data is generated column perm[j]
  list(part = part, K = K, n = n, sub = sub, sname = sname, type = type, p = p, vars = pl$vars, R = R, car = pl$car,
       forced = pl$forced, beta = beta, probs = pr, s = s, extra = extra, perm = perm)
}
spec_meta_f <- function(sp) {
  cf <- fam_of_col(sp$vars)[sp$perm]
  car <- match(sp$car, sp$perm)
  m <- c(label = as.numeric(sp$sub > 0), type = TYPE_CODE[[sp$type]], sub = sp$sub, s = sp$s, n = sp$n, K = sp$K,
         p = sp$p, car1 = if (length(car) >= 1) car[1] else 0, car2 = if (length(car) >= 2) car[2] else 0,
         forced = sp$forced, nbin = sum(cf %in% BIN_F))
  ff <- pp <- rep(0, PMAX_META); ff[seq_len(sp$p)] <- FAM_CODE_F[cf]; pp[seq_len(sp$p)] <- sp$perm
  c(m, setNames(ff, paste0("fam_", seq_len(PMAX_META))), setNames(pp, paste0("perm_", seq_len(PMAX_META))))
}
gen_data_f <- function(sp) {
  n <- sp$n; K <- sp$K; J <- K - 1L; car <- sp$car; c1 <- car[1]; c2 <- car[2]
  X <- draw_design(sp, n)
  Z <- scale(X); Z[!is.finite(Z)] <- 0
  eta <- drop(Z %*% sp$beta); alpha <- qlogis(cumsum(sp$probs)[1:J]); s <- sp$s; e <- sp$extra
  LIN <- matrix(eta, n, J); Fz <- plogis; scl <- rep(1, n)
  switch(sp$sname,
    quad = { LIN <- LIN + s * resid_std(Z[, c1]^2, Z) },
    log = { LIN <- LIN + s * resid_std(log(X[, c1]), Z) },
    sqrt = { LIN <- LIN + s * resid_std(sqrt(X[, c1]), Z) },
    step = { LIN <- LIN + s * resid_std(as.numeric(X[, c1] > quantile(X[, c1], e$q)), Z) },
    hinge = { LIN <- LIN + s * resid_std(pmax(X[, c1] - quantile(X[, c1], e$q), 0), Z) },
    sine = { LIN <- LIN + s * resid_std(sin(e$omega * Z[, c1] + e$phase), Z) },
    int = { LIN <- LIN + s * resid_std(Z[, c1] * Z[, c2], Z) },
    catint = { LIN <- LIN + s * resid_std(X[, c1] * X[, c2], Z) },
    int3 = { LIN <- LIN + s * resid_std(Z[, car[1]] * Z[, car[2]] * Z[, car[3]], Z) },
    probit = , cloglog = , loglog = , cauchit = {
      L <- GL[[sp$sname]]; LIN <- LIN * s; Fz <- function(z) L$F(L$m + z * L$iqr / IQR_LOGIT) },
    aranda = { lam <- e$lambda; m0 <- ao_q(0.5, lam); iq <- ao_q(0.75, lam) - ao_q(0.25, lam)
      LIN <- LIN * s; Fz <- function(z) ao_F(m0 + z * iq / IQR_LOGIT, lam) },
    flip = { LIN <- LIN * e$s_eta },
    npo = { g <- seq(-1, 1, length.out = J); LIN <- LIN + s * outer(Z[, c1], g) },
    npom = { g <- seq(-1, 1, length.out = J); v <- drop(Z[, car, drop = FALSE] %*% e$wn[seq_along(car)])
      sv <- sd(v); if (!is.finite(sv) || sv < 1e-10) stop("degenerate misfit term")
      LIN <- LIN + s * outer(v / sv, g) },
    scale = { scl <- exp(s * Z[, c1]) },
    mixture = { cl <- runif(n) < e$pi; LIN[cl, ] <- LIN[cl, ] + s * drop(Z %*% e$w)[cl] },
    null = NULL)
  G <- Fz((matrix(alpha, n, J, byrow = TRUE) + LIN) / scl)
  nclamp <- if (J >= 2) sum(apply(G, 1, function(r) any(diff(r) < 0))) else 0L
  if (nclamp) G <- t(apply(G, 1, cummax))
  y <- 1L + rowSums(runif(n) > G)
  if (sp$sname == "flip") {                                    # misclassification after the outcome is drawn
    fl <- runif(n) < s; up <- runif(n) < 0.5
    to <- ifelse(y == 1L, 2L, ifelse(y == K, K - 1L, ifelse(up, y + 1L, y - 1L)))
    y[fl] <- to[fl]
  }
  X <- X[, sp$perm, drop = FALSE]; colnames(X) <- paste0("x", seq_len(sp$p))
  list(y = as.integer(y), X = X, nclamp = nclamp)
}

# one_set, slow_one and the readers of simulate_basic.R call these by name
draw_spec <- draw_spec_f; spec_meta <- spec_meta_f; gen_data <- gen_data_f; load_tables <- load_tables_f

worker_init_f <- function(code, part, rivals) {
  Sys.setenv(GOF_CODE = code)
  source(file.path(code, "engine.R")); source(file.path(code, "simulate_broad.R"))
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
  source(file.path(CODE_F, "engine.R"))
  PART <- as.integer(arg("part")); POOL <- arg("pool"); FROM <- as.integer(arg("from")); TO <- as.integer(arg("to"))
  if (PART != 3L) stop("the broad family is part 3")
  if (!POOL %in% names(POOL_CODE) || TO - FROM >= 1e7 || FROM < 1) stop("bad pool or range")
  library(parallel)
  if (MODE == "pool") {
    NW <- as.integer(arg("workers")); cfg <- list(boot = as.integer(arg("boot", "0")), copies = as.integer(arg("copies", "0")),
                                                 rivals = as.integer(arg("rivals", "0")))
    cl <- makeCluster(NW)
    invisible(clusterCall(cl, worker_init_f, CODE_F, PART, cfg$rivals > 0)); t0 <- Sys.time()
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
    ids <- head(ids, as.integer(arg("limit", "1000000")))
    outdir <- file.path(DATA, paste0("p", PART), paste0(POOL, "_", what))
    cat(sprintf("slow %s on p%d/%s %d..%d: %d binary data sets -> %s\n", what, PART, POOL, FROM, TO, length(ids), outdir))
    cl <- makeCluster(NW)
    invisible(clusterCall(cl, worker_init_f, CODE_F, PART, TRUE)); t0 <- Sys.time()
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
