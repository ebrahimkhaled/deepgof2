# proportional_odds_ratio.R -- the likelihood-ratio test of proportional odds when every fitted probability must be >= 0.
#
#   The model with free slopes at every cut point has the likelihood of the observed categories only. If a category was not
#   observed at some covariate values, nothing keeps its fitted probability above zero there, and the other probabilities can add up
#   to more than one. proportional_odds_tests.R computes that supremum (column p_ratio), as common software does. Here:
#   valid     the likelihood-ratio statistic over the parameters for which all n K fitted probabilities are >= 0. The log-likelihood
#             is concave and so is the set. Every category that was not observed in a row gets a tiny weight mu, which goes to zero
#             (1e-2, 1e-3, ...), and Newton steps find the maximum for each mu.
#   negative  the smallest fitted probability at the supremum without the constraint, and the largest sum of the positive ones in a row
#
# Usage: Rscript proportional_odds_ratio.R list=<csv with pool, i, K, p_po> out=<file.csv>      (environment variables as in proportional_odds_tests.R)

here <- function() { a <- grep("^--file=", commandArgs(FALSE), value = TRUE); dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) }
kv <- strsplit(commandArgs(TRUE), "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1)); code <- here(); Sys.setenv(GOF_CODE = code)

# log-likelihood, scores and information with weight W[i, c] on category c of row i; eta: n x J, P(y <= j) = plogis(eta[, j])
all_eval <- function(eta, W, Z, order = TRUE) {
  n <- nrow(eta); J <- ncol(eta); K <- J + 1L; q <- ncol(Z); lo <- cbind(-Inf, eta); up <- cbind(eta, Inf)
  pr <- ifelse(lo + up > 0, plogis(-lo) - plogis(-up), plogis(up) - plogis(lo)); pr[, 1] <- plogis(eta[, 1]); pr[, K] <- plogis(-eta[, J])
  use <- W > 0; if (any(pr[use] <= 0)) return(NULL)
  lp <- matrix(0, n, K); lp[use] <- log(pr[use]); ll <- sum(W * lp); if (!order) return(list(ll = ll, pr = pr))
  f <- dlogis(eta); df <- f * (1 - 2 * plogis(eta)); r <- matrix(0, n, K); r[use] <- 1 / pr[use]
  a <- f * r[, 1:J, drop = FALSE]; b <- f * r[, 2:K, drop = FALSE]; Wa <- W[, 1:J, drop = FALSE]; Wb <- W[, 2:K, drop = FALSE]
  s <- Wa * a - Wb * b; D <- Wa * (a^2 - df * r[, 1:J, drop = FALSE]) + Wb * (b^2 + df * r[, 2:K, drop = FALSE])
  U <- as.vector(crossprod(Z, s)); I <- matrix(0, J * q, J * q); at <- function(j) (j - 1L) * q + seq_len(q)
  for (j in 1:J) I[at(j), at(j)] <- crossprod(Z * D[, j], Z)
  if (J > 1) for (j in 1:(J - 1L)) { C <- -crossprod(Z * (W[, j + 1L] * b[, j] * a[, j + 1L]), Z); I[at(j), at(j + 1L)] <- C; I[at(j + 1L), at(j)] <- t(C) }
  list(ll = ll, U = U, I = I, pr = pr)
}
climb <- function(b, W, Z, tol, maxit = 80) {
  v <- all_eval(Z %*% b, W, Z); q <- nrow(b)
  for (it in seq_len(maxit)) {
    d <- diag(v$I); st <- solve(v$I + diag(1e-10 * max(d) + 1e-12, length(d)), v$U, tol = 1e-300); gain <- sum(st * v$U) / 2; if (gain < tol) break
    h <- 1; ok <- TRUE
    repeat { w <- all_eval(Z %*% (b + h * matrix(st, q)), W, Z, FALSE); if (!is.null(w) && w$ll >= v$ll + 1e-4 * h * gain) break; h <- h / 2; if (h < 1e-9) { ok <- FALSE; break } }
    if (!ok) break
    b <- b + h * matrix(st, q); v <- all_eval(Z %*% b, W, Z)
  }
  list(b = b, it = it)
}
valid_ratio <- function(y, X, psi, K) {
  J <- K - 1L; Z <- cbind(1, X); n <- length(y); Y <- outer(y, 1:K, "==") * 1; b0 <- rbind(psi[1:J], matrix(-psi[-(1:J)], ncol(X), J))
  ll <- function(b) all_eval(Z %*% b, Y, Z, FALSE); start <- ll(b0)$ll
  f <- list(b = b0); steps <- 0; for (mu in 10^-(2:8)) { f <- climb(f$b, Y + mu * (1 - Y), Z, 1e-6); steps <- steps + f$it }
  e <- ll(f$b); g <- climb(b0, Y, Z, 1e-6, 300); u <- ll(g$b)                                           # with and without the constraint
  c(valid = 2 * (e$ll - start), free = 2 * (u$ll - start), least = min(u$pr), sum = max(rowSums(pmax(u$pr, 0))), least_valid = min(e$pr), steps = steps)
}

L <- read.csv(A[["list"]]); source(file.path(code, "published_test_discrete.R")); dll <- normalizePath(build_disc(dirname(A[["out"]])), winslash = "/"); R <- list(); t0 <- proc.time()[[3]]
for (pool in unique(L$pool)) {
  start_disc(code, pool, dll, "", ""); q <- L[L$pool == pool, ]
  R[[pool]] <- do.call(rbind, lapply(seq_len(nrow(q)), function(k) tryCatch({
    d <- make_set(pool, q$i[k]); X <- scale(as.matrix(d$X)); K <- q$K[k]; f <- fit_cum(onehot(d$y, K), X); v <- valid_ratio(d$y, X, f$psi, K); df <- ncol(X) * (K - 2)
    data.frame(pool = pool, i = q$i[k], n = length(d$y), K = K, p = ncol(X), smallest = min(tabulate(d$y, K)), p_score = po_score_p(onehot(d$y, K), X, f),
               p_valid = pchisq(max(0, v[["valid"]]), df, lower.tail = FALSE), p_free = pchisq(max(0, v[["free"]]), df, lower.tail = FALSE), valid = v[["valid"]], free = v[["free"]], least = v[["least"]], sum = v[["sum"]], least_valid = v[["least_valid"]], steps = v[["steps"]])
  }, error = function(e) { cat(pool, q$i[k], conditionMessage(e), "\n"); NULL })))
  write.csv(do.call(rbind, R), A[["out"]], row.names = FALSE); cat(pool, nrow(R[[pool]]), "of", nrow(q), "after", round(proc.time()[[3]] - t0), "seconds\n")
}
r <- merge(do.call(rbind, R), L[, c("pool", "i", "p_po")], by = c("pool", "i")); cat("largest difference to the stored score test:", signif(max(abs(r$p_score - r$p_po), na.rm = TRUE), 2), "\n")
for (v in c("p_score", "p_valid", "p_free")) cat(sprintf("%-8s %.4f (SE %.4f), %d data sets\n", v, mean(r[[v]] <= .05, na.rm = TRUE), sqrt(mean(r[[v]] <= .05, na.rm = TRUE) * mean(r[[v]] > .05, na.rm = TRUE) / sum(!is.na(r[[v]]))), sum(!is.na(r[[v]]))))
cat("a negative probability without the constraint:", mean(r$least < -1e-8), "\n")
