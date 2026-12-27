# misfit_types.R -- from a rejection to the type of the misfit.
#
#   After a rejection the package names a covariate and a pair of covariates, those with the largest shares of the evidence. The next
#   step of an analyst is to add terms there. For every textbook data set with a misfit that the test rejects, this program takes the
#   covariate and the pair that the package names and computes one score test for each type of misfit:
#     curve    a restricted cubic spline of the covariate with four knots (two terms; the square if there are too few values)
#     product  the product of the pair
#     slopes   a slope of its own at every cut point for the covariate (ordinal models)
#     scale    the covariate times the linear predictor at each cut point
#     link     the square and the cube of the linear predictor at each cut point
#   The type with the smallest p-value is the guess. The rule was written down before the program ran on the pool.
#
# Usage: Rscript misfit_types.R list=<csv with i, K> out=<folder> [workers=5] [first=N] [lib=<library with deepgof>]
#        Rscript misfit_types.R test       compares the score tests with likelihood-ratio tests of glm and ordinal::clm
# Environment variables as in published_test_discrete.R. One row for each data set; a finished block is skipped.

here <- function() { a <- grep("^--file=", commandArgs(FALSE), value = TRUE); dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) }

# A: for every row i and category k the scores of the cumulative logits, times the square root of the probability of k.
# A direction g with the values g_ij then has the information sum of (A g)^2, and its score is the sum of (A g)_ik / sqrt(prob_ik) at k = y_i.
row_scores <- function(eta) {
  n <- nrow(eta); J <- ncol(eta); f <- dlogis(eta); P <- cbind(plogis(eta), 1) - cbind(0, plogis(eta)); P <- pmax(P, 1e-12); r <- sqrt(P)
  list(P = P, up = f / r[, 1:J, drop = FALSE], down = -f / r[, 2:(J + 1), drop = FALSE], n = n, J = J)
}
apply_scores <- function(S, g) {                                             # g: n x J, value: n x K as one long vector
  a <- matrix(0, S$n, S$J + 1); a[, 1:S$J] <- S$up * g; a[, 2:(S$J + 1)] <- a[, 2:(S$J + 1)] + S$down * g; as.vector(a)
}
score_tests <- function(y, X, psi, terms) {
  n <- length(y); J <- length(psi) - ncol(X); eta <- outer(-drop(X %*% psi[-(1:J)]), psi[1:J], "+"); S <- row_scores(eta)
  Z <- scale(X); base <- cbind(sapply(1:J, function(j) { g <- matrix(0, n, J); g[, j] <- 1; apply_scores(S, g) }), apply(Z, 2, function(z) apply_scores(S, matrix(z, n, J))))
  Q <- qr(base); at <- (y - 1) * n + seq_len(n); w <- 1 / sqrt(S$P[cbind(seq_len(n), y)])
  vapply(terms(Z, eta), function(G) {                                        # G: list of n x J matrices, the terms of one test
    if (!length(G)) return(NA_real_)
    H <- qr.resid(Q, sapply(G, function(g) apply_scores(S, g))); H <- as.matrix(H); U <- colSums(H[at, , drop = FALSE] * w); V <- crossprod(H)
    e <- eigen(V, symmetric = TRUE); ok <- e$values > 1e-7 * n; if (!any(ok)) return(NA_real_)
    x <- sum(crossprod(e$vectors[, ok, drop = FALSE], U)^2 / e$values[ok]); pchisq(x, sum(ok), lower.tail = FALSE, log.p = TRUE) / log(10)
  }, 0)
}
spline_terms <- function(z) {
  u <- length(unique(z)); if (u < 3) return(NULL)
  k <- unique(quantile(z, c(.05, .35, .65, .95), names = FALSE)); if (length(k) < 4) return(list(z^2))
  q <- function(a) pmax(z - a, 0)^3
  lapply(1:2, function(j) (q(k[j]) - q(k[3]) * (k[4] - k[j]) / (k[4] - k[3]) + q(k[4]) * (k[3] - k[j]) / (k[4] - k[3])) / (k[4] - k[1])^2)
}
candidate_terms <- function(c1, pair) function(Z, eta) {
  n <- nrow(Z); J <- ncol(eta); all <- function(v) matrix(v, n, J); z <- Z[, c1]
  list(curve = lapply(spline_terms(z), all), product = list(all(Z[, pair[1]] * Z[, pair[2]])),
       slopes = if (J > 1) lapply(1:J, function(j) { g <- matrix(0, n, J); g[, j] <- z; g }) else list(),
       scale = list(z * eta), link = list(eta^2, eta^3))
}

one_type <- function(pool, i, K) {
  d <- make_set(pool, i); X <- as.matrix(d$X); p <- ncol(X); colnames(X) <- paste0("v", seq_len(p)); y <- d$y
  D <- data.frame(y = if (K == 2) y - 1L else factor(y, seq_len(K), ordered = TRUE), X); f <- fit_cum(onehot(y, K), X)
  t <- suppressWarnings(deepgof::deepgof(y ~ ., data = D, nsim = 199, seed = i, quiet = TRUE)); P <- t$places
  one <- P[P$kind == "covariate", ]; two <- P[P$kind == "pair", ]; id <- function(s) as.integer(sub("v", "", strsplit(s, " : ", fixed = TRUE)[[1]]))
  c1 <- id(one$place[which.max(one$share)]); pr <- id(two$place[which.max(two$share)])
  g <- score_tests(y, X, f$psi, candidate_terms(c1, pr)); names(g) <- paste0("lp_", names(g)); s <- tapply(P$share, P$kind, sum)
  best <- which.min(ifelse(is.na(P$p.adjusted), 2, P$p.adjusted) - 1e-6 * P$log_bf)
  data.frame(i = i, n = length(y), K = K, p = p, p_now = t$p.value, named = c1, pair1 = pr[1], pair2 = pr[2], top_share = max(one$share), top_pair = max(two$share),
             p_named = one$p.adjusted[which.max(one$share)], p_pair = two$p.adjusted[which.max(two$share)], best_kind = P$kind[best], best_place = gsub(" ", "", P$place[best]), p_best = P$p.adjusted[best],
             as.list(g), kinds = paste(names(s), round(s, 4), sep = "=", collapse = "|"))
}

check_scores <- function() {
  set.seed(3, "Mersenne-Twister", "Inversion", "Rejection"); worst <- 0
  for (r in 1:6) {
    n <- 4000; K <- c(2, 4)[r %% 2 + 1]; X <- cbind(rnorm(n), rexp(n), rbinom(n, 1, .4)); colnames(X) <- paste0("v", 1:3); e <- .6 * X[, 1] - .4 * X[, 2] + .5 * X[, 3] + .06 * X[, 1]^2
    y <- if (K == 2) 1L + (runif(n) < plogis(e)) else cut(e + rlogis(n), c(-Inf, -1, 0, 1.2, Inf), labels = FALSE); D <- data.frame(y = factor(y, ordered = TRUE), X); Z <- scale(X)
    D$sq <- unlist(spline_terms(Z[, 1])[[1]]); D$s2 <- spline_terms(Z[, 1])[[2]]; D$pr <- Z[, 1] * Z[, 2]
    m0 <- ordinal::clm(y ~ v1 + v2 + v3, data = D); psi <- c(m0$alpha, m0$beta); g <- score_tests(y, X, psi, candidate_terms(1, c(1, 2)))
    lr <- function(m, df) pchisq(2 * as.numeric(logLik(m) - logLik(m0)), df, lower.tail = FALSE, log.p = TRUE) / log(10)
    v <- c(curve = lr(update(m0, . ~ . + sq + s2), 2), product = lr(update(m0, . ~ . + pr), 1), slopes = if (K > 2) lr(ordinal::clm(y ~ v2 + v3, nominal = ~ v1, data = D), K - 2) else NA)
    print(round(rbind(score = g[1:3], ratio = v), 3)); worst <- max(worst, abs(g[1:3] - v), na.rm = TRUE)
  }
  cat("largest difference of the log10 p-values:", round(worst, 3), "\n"); stopifnot(worst < 1)
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE); if (identical(args[1], "test")) { check_scores(); quit("no") }
  kv <- strsplit(args, "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1)); opt <- function(k, def) if (k %in% names(A)) A[[k]] else def
  code <- here(); out <- opt("out", "types"); dir <- file.path(out, "rows"); dir.create(dir, recursive = TRUE, showWarnings = FALSE); lib <- opt("lib", .libPaths()[1])
  Sys.setenv(GOF_CODE = code); source(file.path(code, "published_test_discrete.R")); dll <- normalizePath(build_disc(out), winslash = "/")
  L <- read.csv(opt("list", "list.csv")); set.seed(1, "Mersenne-Twister", "Inversion", "Rejection"); L <- L[sample.int(nrow(L)), ]; L <- head(L, as.numeric(opt("first", "Inf")))
  block <- (seq_len(nrow(L)) - 1L) %/% 25L; ch <- split(L[, c("i", "K")], block); f <- file.path(dir, sprintf("c%05d.csv", as.integer(names(ch)))); todo <- which(!file.exists(f))
  cat(format(Sys.time()), nrow(L), "data sets,", length(todo), "blocks to do\n"); if (!length(todo)) quit("no")
  me <- file.path(code, "misfit_types.R"); cl <- parallel::makeCluster(as.integer(opt("workers", "5")), outfile = file.path(out, "workers.log")); t0 <- Sys.time()
  invisible(parallel::clusterCall(cl, function(code, dll, me, lib) { Sys.setenv(GOF_CODE = code); source(file.path(code, "published_test_discrete.R")); start_disc(code, "PE", dll, "", ""); source(me); loadNamespace("deepgof", lib.loc = lib); NULL }, code, dll, me, lib))
  st <- parallel::parLapplyLB(cl, todo, function(k, ch, files) {
    r <- do.call(rbind, lapply(seq_len(nrow(ch[[k]])), function(j) tryCatch(one_type("PE", ch[[k]]$i[j], ch[[k]]$K[j]), error = function(e) { cat(ch[[k]]$i[j], conditionMessage(e), "\n"); NULL })))
    if (is.null(r)) return("nothing")
    write.csv(r, paste0(files[k], ".part"), row.names = FALSE); file.rename(paste0(files[k], ".part"), files[k]); if (nrow(r) < nrow(ch[[k]])) "some failed" else "ok" }, ch = ch, files = f, chunk.size = 1)
  parallel::stopCluster(cl); print(table(unlist(st))); print(Sys.time() - t0)
}
