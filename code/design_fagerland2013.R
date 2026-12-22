# design_fagerland2013.R -- simulation designs of Fagerland and Hosmer (2013), Statistics in Medicine 32:2235-2249, for
# proportional-odds models.
#
# gen_cell(cell) draws one data set: the response y (1..K) and the covariates X of the fitted model. A cell is a list with
#   block  null (models 11 to 13 of the paper), quad, int, dint, logx, npo or nominal (its sections 5.1 to 5.6)
#   model  the number of the model, for the block null
#   dist   U010 uniform on (0, 10), N53 normal with mean 5, N53POS the same with positive values only
#   par1   the strength of the misfit, n the number of rows
# Where the paper leaves a detail open, a comment gives the choice made here.

DISTS <- list(
  U010 = function(n) runif(n, 0, 10),
  N53 = function(n) rnorm(n, 5, 3),                       # N(5, 3) read as standard deviation 3
  N53POS = function(n) { x <- rnorm(n, 5, 3); while (any(k <- x <= 0)) x[k] <- rnorm(sum(k), 5, 3); x })

## ---------------------------------------------------------------- generators
## cumulative model in the form of the paper: P(Y <= j | x) = F(alpha_j + LIN[, j])
ord_draw <- function(alpha, LIN) {
  J <- length(alpha); n <- nrow(LIN)
  G <- plogis(matrix(alpha, n, J, byrow = TRUE) + LIN)
  nclamp <- sum(apply(G, 1, function(g) any(diff(g) < 0)))
  if (nclamp) G <- t(apply(G, 1, cummax))                  # where the curves cross, the category between them gets probability zero
  list(y = 1L + rowSums(runif(n) > G), nclamp = nclamp)
}
## categories without order: ETA = n x (K - 1) logits of the categories 2..K against category 1
nominal_draw <- function(ETA) { P <- cbind(1, exp(ETA)); P <- P / rowSums(P); rcat(P) }

gen_cell <- function(cl) {
  n <- cl$n
  x <- DISTS[[cl$dist]](n); d <- rbinom(n, 1, 0.5)
  X <- cbind(x = x, d = d)
  if (cl$block == "null") {
    cf <- switch(as.character(cl$model), "11" = c(-0.25, 0.5), "12" = c(-0.2, 0.5), "13" = c(-0.25, 0.5))
    alpha <- switch(as.character(cl$model), "11" = c(0.5, 2.0), "12" = c(0, 1, 2), "13" = c(0, 1, 2, 3))
    lin <- cf[1] * x + cf[2] * d
    dr <- ord_draw(alpha, matrix(lin, n, length(alpha)))
  } else if (cl$block == "quad") {
    dr <- ord_draw(c(0, 2.0, 2.5), matrix(-0.25 * x + 0.5 * d + cl$par1 * x^2, n, 3))
  } else if (cl$block == "int") {
    dr <- ord_draw(c(0, 2.0, 3.0), matrix(-0.25 * x - 1.0 * d + cl$par1 * x * d, n, 3))
  } else if (cl$block == "dint") {
    d1 <- d; d2 <- rbinom(n, 1, 0.5)                        # the paper does not give the law of the second binary covariate
    X <- cbind(x = x, d1 = d1, d2 = d2)
    dr <- ord_draw(c(-3.0, 0, 1.0), matrix(-0.2 * x + 1.0 * d1 - 2.5 * d2 + cl$par1 * d1 * d2, n, 3))
  } else if (cl$block == "logx") {
    dr <- ord_draw(c(0, 0.5, 3.0), matrix(-0.5 * log(x) + 0.5 * d, n, 3))
  } else if (cl$block == "npo") {
    LIN <- cbind(-0.25 * x + 0.5 * d, -(0.25 - cl$par1) * x + 0.5 * d)
    dr <- ord_draw(c(0.5, 2.0), LIN)
  } else if (cl$block == "nominal") {
    y <- nominal_draw(cbind(0.5 - 0.2 * x + 0.5 * d, -0.2 + 0.1 * x - 0.25 * d))     # reference category 1
    dr <- list(y = y, nclamp = 0L)
  } else stop("unknown block ", cl$block)
  list(y = dr$y, X = X, nclamp = dr$nclamp)
}
