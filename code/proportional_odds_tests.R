# proportional_odds_tests.R -- four tests of proportional odds on the same ordinal data sets without misfit.
#
#   score     the efficient score test of the partial proportional-odds model with free slopes at every cut point (Peterson and
#             Harrell 1990), with the expected information at the proportional-odds fit; this is the test of the paper (p_po)
#   observed  the same scores with the observed information (second derivatives at the data)
#   ratio     the likelihood-ratio test of the same two models. The log-likelihood of the model with free slopes is concave, so Newton
#             steps find its supremum, also if no maximum exists because a small category is separated by the covariates (column edge)
#   brant     the Wald test of Brant (1990) on separate binary fits
#   All four have p (K - 2) degrees of freedom. Every data set is made again from its seed; the score test must agree with the
#   stored p-value.
#
# Usage: Rscript proportional_odds_tests.R list=<csv with pool, i, K, p_po> out=<file.csv>        (environment variables as in published_test_discrete.R)

here <- function() { a <- grep("^--file=", commandArgs(FALSE), value = TRUE); dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) }
kv <- strsplit(commandArgs(TRUE), "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1)); code <- here(); Sys.setenv(GOF_CODE = code)

## free slopes: eta_ij = z_i'b_j with z = (1, x); value, scores and second derivatives of the log-likelihood of the observed categories
free_eval <- function(y, X, eta, K) {
  n <- length(y); J <- K - 1L; p <- ncol(X); f <- cbind(0, dlogis(eta), 0); F <- cbind(0, plogis(eta), 1); at <- cbind(seq_len(n), y)
  up <- y <= J; lo <- y >= 2L; e1 <- ifelse(up, eta[cbind(seq_len(n), pmin(y, J))], Inf); e0 <- ifelse(lo, eta[cbind(seq_len(n), pmax(y - 1L, 1L))], -Inf)
  pr <- ifelse(e1 + e0 > 0, plogis(e0, lower.tail = FALSE) - plogis(e1, lower.tail = FALSE), plogis(e1) - plogis(e0)); pr[is.nan(pr)] <- F[cbind(seq_len(n), y + 1L)][is.nan(pr)] - F[at][is.nan(pr)]; if (any(pr <= 0)) return(NULL); a <- f[cbind(seq_len(n), y + 1L)]; b <- f[at]                               # upper and lower cut point of the observed category
  da <- a * (1 - 2 * F[cbind(seq_len(n), y + 1L)]); db <- b * (1 - 2 * F[at])
  s <- matrix(0, n, J); W <- array(0, c(n, J, J)); i <- seq_len(n)
  s[cbind(i, y)[up, , drop = FALSE]] <- (a / pr)[up]; s[cbind(i, y - 1L)[lo, , drop = FALSE]] <- -(b / pr)[lo]
  W[cbind(i, y, y)[up, , drop = FALSE]] <- ((a / pr)^2 - da / pr)[up]; W[cbind(i, y - 1L, y - 1L)[lo, , drop = FALSE]] <- ((b / pr)^2 + db / pr)[lo]
  m <- up & lo; W[cbind(i, y, y - 1L)[m, , drop = FALSE]] <- -(a * b / pr^2)[m]; W[cbind(i, y - 1L, y)[m, , drop = FALSE]] <- -(a * b / pr^2)[m]
  Z <- cbind(1, X); q <- p + 1L; U <- numeric(J * q); I <- matrix(0, J * q, J * q); at <- function(j) (j - 1L) * q + seq_len(q)   # a cut point and slopes of its own for every j
  for (j in 1:J) { U[at(j)] <- colSums(Z * s[, j]); for (k in 1:J) I[at(j), at(k)] <- crossprod(Z * W[, j, k], Z) }
  list(ll = sum(log(pr)), U = U, I = I)
}
observed_p <- function(y, X, psi, K) {
  J <- K - 1L; p <- ncol(X); q <- p + 1L; at <- function(j) (j - 1L) * q + seq_len(q); v <- free_eval(y, X, outer(-drop(X %*% psi[-(1:J)]), psi[1:J], "+"), K); U <- v$U; I <- v$I
  B <- matrix(0, J * q, J + p); for (j in 1:J) { B[at(j)[1], j] <- 1; B[at(j)[-1], J + seq_len(p)] <- diag(p) }                 # the proportional-odds model inside it
  st <- drop(crossprod(U, solve(I, U))) - drop(crossprod(crossprod(B, U), solve(crossprod(B, I %*% B), crossprod(B, U))))
  if (st < 0 || min(eigen(I, symmetric = TRUE, only.values = TRUE)$values) <= 0) NA else pchisq(st, p * (J - 1L), lower.tail = FALSE)
}

free_sup <- function(y, X, psi, K, tol = 1e-5) {                              # supremum of the log-likelihood with free slopes, from the proportional-odds fit
  J <- K - 1L; Z <- cbind(1, X); b <- rbind(psi[1:J], matrix(-psi[-(1:J)], ncol(X), J)); v <- free_eval(y, X, Z %*% b, K); far <- FALSE
  for (it in 1:300) {
    d <- diag(v$I); st <- solve(v$I + diag(1e-9 * max(d) + 1e-10, length(d)), v$U); gain <- sum(st * v$U) / 2; if (gain < tol) break
    h <- 1; repeat { w <- free_eval(y, X, Z %*% (b + h * matrix(st, ncol = J)), K); if (!is.null(w) && w$ll >= v$ll + 1e-4 * h * gain) break; h <- h / 2; if (h < 1e-8) return(list(ll = v$ll, ok = FALSE, edge = NA)) }
    b <- b + h * matrix(st, ncol = J); v <- w
  }
  list(ll = v$ll, ok = it < 300, edge = max(abs(b)) > 25 || rcond(v$I) < 1e-10)
}

four_tests <- function(pool, i, K) {
  d <- make_set(pool, i); X <- scale(as.matrix(d$X)); y <- d$y; Y <- onehot(y, K); f <- fit_cum(Y, X); p <- ncol(X); q <- function(e) tryCatch(suppressWarnings(as.numeric(e)), error = function(e) NA_real_)
  g <- tryCatch(free_sup(y, X, f$psi, K), error = function(e) list(ll = NA, ok = FALSE, edge = NA))
  data.frame(pool = pool, i = i, n = length(y), K = K, p = p, smallest = min(tabulate(y, K)), p_score = q(po_score_p(Y, X, f)), p_observed = q(observed_p(y, X, f$psi, K)),
             p_ratio = pchisq(max(0, 2 * (g$ll - f$ll)), p * (K - 2), lower.tail = FALSE), sup_ok = g$ok, edge = g$edge, p_brant = q(brant_ord(y, X, K)[["p"]]))
}

L <- read.csv(A[["list"]]); source(file.path(code, "published_test_discrete.R")); dll <- normalizePath(build_disc(dirname(A[["out"]])), winslash = "/"); R <- list(); t0 <- proc.time()[[3]]
for (pool in unique(L$pool)) {
  start_disc(code, pool, dll, "", ""); q <- L[L$pool == pool, ]
  R[[pool]] <- do.call(rbind, lapply(seq_len(nrow(q)), function(k) tryCatch(four_tests(pool, q$i[k], q$K[k]), error = function(e) { cat(pool, q$i[k], conditionMessage(e), "\n"); NULL })))
  write.csv(do.call(rbind, R), A[["out"]], row.names = FALSE); cat(pool, nrow(R[[pool]]), "of", nrow(q), "after", round(proc.time()[[3]] - t0), "seconds\n")
}
r <- merge(do.call(rbind, R), L[, c("pool", "i", "p_po")], by = c("pool", "i")); cat("largest difference to the stored score test:", signif(max(abs(r$p_score - r$p_po), na.rm = TRUE), 2), "\n")
for (v in c("p_score", "p_observed", "p_ratio", "p_brant")) cat(sprintf("%-11s %.4f (SE %.4f), %d data sets\n", v, mean(r[[v]] <= .05, na.rm = TRUE), sqrt(mean(r[[v]] <= .05, na.rm = TRUE) * mean(r[[v]] > .05, na.rm = TRUE) / sum(!is.na(r[[v]]))), sum(!is.na(r[[v]]))))
cat("supremum found in", mean(r$sup_ok), "of the data sets; no maximum in", mean(r$edge, na.rm = TRUE), "\n")
