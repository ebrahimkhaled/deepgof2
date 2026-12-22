# engine.R -- fits and tests for proportional-odds (cumulative link) models; two categories give logistic regression.
#
# The model gives, for each row i, the category probabilities pi_ik and their derivatives D_ik = d pi_ik / d psi. Then, for any
# parameter vector psi:
#   score  U = sum_i sum_k (y_ik / pi_ik) D_ik
#   info   I = sum_i sum_k D_ik D_ik' / pi_ik      (expected Fisher information)
# Fits use Fisher scoring with step halving. Score tests evaluate U and I at the null fit with the extra parameters
# set to zero, and use the efficient score U_e - I_en I_nn^-1 U_n with V = I_ee - I_en I_nn^-1 I_ne.
#
# P(Y <= j | x) = F(theta_j - x'beta - w'delta_j), j = 1..c-1, delta_1 = 0 (the same sign convention as MASS::polr). The w
# columns carry category-specific slopes (partial proportional odds).

LINKS <- list(
  logit   = list(F = plogis, Fb = function(z) plogis(z, lower.tail = FALSE), f = dlogis, Q = qlogis),
  probit  = list(F = pnorm, Fb = function(z) pnorm(z, lower.tail = FALSE), f = dnorm, Q = qnorm),
  cloglog = list(F = function(z) -expm1(-exp(z)), Fb = function(z) exp(-exp(z)), f = function(z) exp(z - exp(z)),
                 Q = function(p) log(-log1p(-p))))

onehot <- function(y, nc) { Y <- matrix(0, length(y), nc); Y[cbind(seq_along(y), y)] <- 1; Y }

## ---------------------------------------------------------------- cumulative link model
## psi = (theta[1..J], beta[1..p], vec(delta) with delta a pw x (J-1) matrix for j = 2..J)
cum_eval <- function(psi, Y, X, W = NULL, link = "logit", info = TRUE) {
  L <- LINKS[[link]]; n <- nrow(X); p <- ncol(X); nc <- ncol(Y); J <- nc - 1L
  pw <- if (is.null(W)) 0L else ncol(W)
  th <- psi[1:J]; be <- psi[J + seq_len(p)]
  de <- if (pw > 0 && J >= 2) matrix(psi[J + p + seq_len(pw * (J - 1))], pw, J - 1) else NULL
  q <- length(psi); eta0 <- drop(X %*% be)
  gam <- matrix(0, n, J); gbar <- matrix(0, n, J); G <- vector("list", J)
  for (j in 1:J) {
    e <- if (!is.null(de) && j >= 2) eta0 + drop(W %*% de[, j - 1]) else eta0
    z <- th[j] - e; gam[, j] <- L$F(z); gbar[, j] <- L$Fb(z); fz <- L$f(z)
    if (info) {
      Gj <- matrix(0, n, q); Gj[, j] <- fz; Gj[, J + seq_len(p)] <- -fz * X
      if (!is.null(de) && j >= 2) Gj[, J + p + (j - 2) * pw + seq_len(pw)] <- -fz * W
      G[[j]] <- Gj
    }
  }
  ## category probabilities from the lower tail where it is below 1/2 and from the upper tail otherwise (no
  ## cancellation when a row sits far in one tail)
  P <- cbind(gam, 1) - cbind(0, gam); Pu <- cbind(1, gbar) - cbind(gbar, 0)
  up <- cbind(0, gam) > 0.5; P[up] <- Pu[up]
  if (any(!is.finite(P)) || any(P <= 0)) return(list(ok = FALSE))
  ll <- sum(log(P[Y > 0]))
  if (!info) return(list(ok = TRUE, P = P, ll = ll))
  U <- numeric(q); I <- matrix(0, q, q)
  for (k in 1:nc) {
    Dk <- if (k == 1) G[[1]] else if (k == nc) -G[[J]] else G[[k]] - G[[k - 1]]
    U <- U + colSums(Dk * (Y[, k] / P[, k]))
    I <- I + crossprod(Dk / sqrt(P[, k]))
  }
  list(ok = TRUE, P = P, ll = ll, U = U, I = I)
}

cum_start <- function(Y, X, W, link) {
  J <- ncol(Y) - 1L; cp <- cumsum(colSums(Y))[1:J] / nrow(Y)
  c(LINKS[[link]]$Q(pmin(pmax(cp, 1e-3), 1 - 1e-3)), rep(0, ncol(X)), rep(0, if (is.null(W)) 0 else ncol(W) * (J - 1)))
}

## Fisher scoring. Returns ok = FALSE (with a reason) on an empty category, a singular information or no convergence.
fit_cum <- function(Y, X, W = NULL, link = "logit", start = NULL, maxit = 200L) {
  if (any(colSums(Y) == 0)) return(list(ok = FALSE, why = "empty_category"))
  psi <- if (is.null(start)) cum_start(Y, X, W, link) else start
  cur <- cum_eval(psi, Y, X, W, link)
  if (!cur$ok) { psi <- cum_start(Y, X, W, link); cur <- cum_eval(psi, Y, X, W, link) }
  if (!cur$ok) return(list(ok = FALSE, why = "bad_start"))
  for (it in 1:maxit) {
    st <- tryCatch(solve(cur$I, cur$U), error = function(e) NULL)
    if (is.null(st)) return(list(ok = FALSE, why = "singular_info"))
    h <- 1; acc <- FALSE
    for (hh in 1:40) {
      new <- cum_eval(psi + h * st, Y, X, W, link)
      if (new$ok && new$ll >= cur$ll - 1e-10) { acc <- TRUE; break }
      h <- h / 2
    }
    if (!acc) return(fail_last("no_ascent", cur, psi, link))
    psi <- psi + h * st; dll <- new$ll - cur$ll; cur <- new
    if (max(abs(h * st)) < 1e-9 || (abs(dll) < 1e-12 && max(abs(cur$U)) < 1e-6)) break
  }
  if (diverged(psi, cur$I)) return(fail_last("divergent_coef", cur, psi, link))
  if (max(abs(cur$U)) >= 1e-4) return(fail_last("no_convergence", cur, psi, link))
  c(cur, list(psi = psi, iter = it, link = link))
}

## a failed fit that still has a last iterate: ok = FALSE, but psi, P and ll of that iterate are kept, so tests can
## be computed "at the last iteration" (used only for the reproduction check)
fail_last <- function(why, cur, psi, link) list(ok = FALSE, why = why, ll_last = cur$ll, maxU = max(abs(cur$U)),
                                                last = list(ok = TRUE, psi = psi, P = cur$P, ll = cur$ll, U = cur$U, I = cur$I, link = link))
## (quasi-)separation: the MLE does not exist; coefficients run off and the information becomes singular
diverged <- function(psi, I) max(abs(psi)) > 25 || rcond(I) < 1e-12

## log-likelihood of an alternative fit for an LR statistic: the converged value, or, when the refit is separated
## (coefficients diverging), the value at the last iterate, which approaches the supremum
lr_ll <- function(f) if (f$ok) f$ll else if (identical(f$why, "divergent_coef")) f$ll_last else NA_real_

## ---------------------------------------------------------------- score tests
## efficient score and efficient information of the parameters 'ext' (the rest are nuisance, fitted under the null)
eff_score <- function(U, I, ext) {
  nu <- setdiff(seq_along(U), ext); k <- length(ext)
  A <- tryCatch(solve(I[nu, nu], cbind(I[nu, ext, drop = FALSE], U[nu])), error = function(e) NULL)
  if (is.null(A)) return(list(S = rep(NA_real_, k), V = matrix(NA_real_, k, k)))
  list(S = U[ext] - drop(I[ext, nu, drop = FALSE] %*% A[, k + 1]),
       V = I[ext, ext, drop = FALSE] - I[ext, nu, drop = FALSE] %*% A[, 1:k, drop = FALSE])
}
quad_p <- function(S, V) {
  R <- if (anyNA(S) || anyNA(V)) NA_real_ else tryCatch(drop(crossprod(S, solve(V, S))), error = function(e) NA_real_)
  c(R = R, df = length(S), p = pchisq(R, length(S), lower.tail = FALSE))
}
## ---------------------------------------------------------------- grouping tests
## equal-size groups by a sorting score (as generalhoslem's ordinal HL and Lipsitz: cut(1:n, g) on the sorted order)
grp_rank <- function(s, g) { o <- order(s); gr <- integer(length(s)); gr[o] <- as.integer(cut(seq_along(s), breaks = g, include.lowest = TRUE)); gr }
pearson_tab <- function(Y, P, gr) {
  O <- rowsum(Y, gr); E <- rowsum(P, gr)
  c(chi = sum((O - E)^2 / E), dev = 2 * sum(ifelse(O > 0, O * log(O / E), 0)), G = nrow(O))
}
ord_score <- function(P) drop(P %*% seq_len(ncol(P)))

## ordinal HL (Fagerland-Hosmer 2013): g groups by the ordinal score; df (g-2)(c-1) + (c-2)
hl_ord <- function(Y, P, g = 10) {
  t <- pearson_tab(Y, P, grp_rank(ord_score(P), g)); nc <- ncol(Y)
  df <- (t[["G"]] - 2) * (nc - 1) + nc - 2
  c(stat = t[["chi"]], df = df, p = pchisq(t[["chi"]], df, lower.tail = FALSE))
}
## Lipsitz et al. (1996): add g-1 group indicators (groups by the ordinal score) and refit; LR on g-1 df
lipsitz_ord <- function(Y, X, fit0, g = 10) {
  gr <- grp_rank(ord_score(fit0$P), g); D <- outer(gr, 2:max(gr), "==") * 1
  f1 <- fit_cum(Y, cbind(X, D), link = fit0$link, start = c(fit0$psi, rep(0, ncol(D))))
  ll1 <- lr_ll(f1); if (is.na(ll1)) return(c(stat = NA, df = ncol(D), p = NA))
  st <- 2 * (ll1 - fit0$ll)
  c(stat = st, df = ncol(D), p = pchisq(st, ncol(D), lower.tail = FALSE))
}
## Brant (1990) omnibus Wald test of proportional odds from the c-1 separate binary logits of 1(y > j)
brant_ord <- function(y, X, nc) {
  J <- nc - 1L; Xi <- cbind(1, X); p <- ncol(X); b <- vector("list", J); pr <- matrix(0, nrow(X), J)
  for (u in 1:J) {
    f <- suppressWarnings(glm.fit(Xi, as.numeric(y > u), family = binomial()))
    if (!f$converged) return(c(stat = NA, df = (J - 1) * p, p = NA))
    b[[u]] <- f$coefficients; pr[, u] <- f$fitted.values
  }
  Minv <- lapply(1:J, function(u) solve(crossprod(Xi * (pr[, u] * (1 - pr[, u])), Xi)))
  V <- matrix(0, J * (p + 1), J * (p + 1))
  for (u in 1:J) for (v in u:J) {
    w <- pr[, v] - pr[, u] * pr[, v]
    B <- Minv[[u]] %*% crossprod(Xi * w, Xi) %*% Minv[[v]]
    iu <- (u - 1) * (p + 1) + 1:(p + 1); iv <- (v - 1) * (p + 1) + 1:(p + 1)
    V[iu, iv] <- B; if (u != v) V[iv, iu] <- t(B)
  }
  bs <- unlist(b); sl <- unlist(lapply(1:J, function(u) (u - 1) * (p + 1) + 1 + 1:p))
  D <- matrix(0, (J - 1) * p, J * p)
  for (u in 2:J) for (k in 1:p) { D[(u - 2) * p + k, k] <- 1; D[(u - 2) * p + k, (u - 1) * p + k] <- -1 }
  d <- D %*% bs[sl]; st <- drop(crossprod(d, solve(D %*% V[sl, sl] %*% t(D), d)))
  c(stat = st, df = (J - 1) * p, p = pchisq(st, (J - 1) * p, lower.tail = FALSE))
}

## draw categorical y from a probability matrix
rcat <- function(P) 1L + rowSums(runif(nrow(P)) > t(apply(P, 1, cumsum))[, -ncol(P), drop = FALSE])
