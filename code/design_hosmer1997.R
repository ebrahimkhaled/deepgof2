# design_hosmer1997.R -- the Hosmer, Hosmer, le Cessie and Lemeshow (1997) design,
# as run again by Hosmer and Hjort (2002).
#
# Sources
#   H97  = Hosmer D, Hosmer T, le Cessie S, Lemeshow S (1997). Stat Med 16:965-980.
#          Null designs: Table III, p. 971. Power models: p. 973 (text) and Table V.
#   HH02 = Hosmer DW, Hjort NL (2002). Stat Med 21:2723-2738, doi 10.1002/sim.1200.
#          Normal-Bernoulli null: Table II, p. 2728. Power models: p. 2730.
#   S88  = Stukel TA (1988). JASA 83:426-431 (generalized logistic model).
#
# Usage
#   source("design_hosmer1997.R")
#   d <- make_hosmer97("Q_J0.10", n = 100, seed = 2100001)
#   fit <- glm(d$fit_formula, family = binomial(), data = cbind(d$x, y = d$y))
#
# Every call resets the generator to L'Ecuyer-CMRG before set.seed(), so a data set
# depends only on (cell, n, seed).

# ---------------------------------------------------------------------------
# Coefficients from the published anchor probabilities
# ---------------------------------------------------------------------------

# Quadratic family: logit = b0 + b1 x + b2 x^2 with pi(-1.5) = .05, pi(3) = .95,
# pi(-3) = J (H97 p. 973; HH02 p. 2730).
quad_coef <- function(J) {
  A <- rbind(c(1, -1.5, 2.25),
             c(1,  3.0, 9.00),
             c(1, -3.0, 9.00))
  b <- qlogis(c(0.05, 0.95, J))
  setNames(solve(A, b), c("b0", "b1", "b2"))
}

# Interaction family: logit = b0 + b1 x + b2 d + b3 x d with pi(-3,0) = .1,
# pi(-3,1) = .1, pi(3,0) = .2, pi(3,1) = .2 + I (H97 p. 973; HH02 p. 2730).
inter_coef <- function(I) {
  A <- rbind(c(1, -3, 0,  0),
             c(1, -3, 1, -3),
             c(1,  3, 0,  0),
             c(1,  3, 1,  3))
  b <- qlogis(c(0.1, 0.1, 0.2, 0.2 + I))
  setNames(solve(A, b), c("b0", "b1", "b2", "b3"))
}

# Stukel (1988) generalized logistic transform h_alpha(eta); P = plogis(h).
# eta >= 0 is shaped by a1 (upper tail), eta < 0 by a2 (lower tail).
stukel_h <- function(eta, a1, a2) {
  h <- eta
  up <- eta >= 0
  lo <- !up
  if (a1 > 0) h[up] <- (exp(a1 * eta[up]) - 1) / a1
  if (a1 < 0) h[up] <- -log(1 - a1 * eta[up]) / a1
  ae <- abs(eta[lo])
  if (a2 > 0) h[lo] <- -(exp(a2 * ae) - 1) / a2
  if (a2 < 0) h[lo] <- log(1 - a2 * ae) / a2
  h
}

# ---------------------------------------------------------------------------
# The cell table
# ---------------------------------------------------------------------------

# Link cells (H97 Table V). The cloglog a2 is -0.037 in H97 Table V and in S88;
# the HH02 digest prints +0.037 (Canary et al. 2015, Table 2b of the PDF, prints -0.037). hosmer97_check.R settles the sign
# from the link formula itself; the default below is the H97 / S88 value.
HOSMER97_LINKS <- list(
  L_probit  = c(a1 =  0.165, a2 =  0.165),
  L_cloglog = c(a1 =  0.620, a2 = -0.037),
  L_long    = c(a1 = -1.000, a2 = -1.000),
  L_short   = c(a1 =  1.000, a2 =  1.000),
  L_asym    = c(a1 = -1.000, a2 =  1.000)
)

HOSMER97_J <- c(0.01, 0.05, 0.10, 0.20, 0.40)
HOSMER97_I <- c(0.10, 0.30, 0.50, 0.70)

hosmer97_cells <- function() {
  pub  <- "100;500"
  ext  <- "50;100;200;500"
  rows <- list()
  add <- function(id, family, parameter, fit, source, note = "") {
    rows[[length(rows) + 1]] <<- data.frame(
      cell_id = id, family = family, parameter = parameter,
      n_published = pub, n_list = ext, fitted_formula = fit,
      source = source, note = note, stringsAsFactors = FALSE)
  }
  t3 <- "Hosmer et al. 1997, Table III, p. 971"
  add("N1_U6",    "null", "x ~ U(-6,6); b0 = 0, b1 = 0.8",       "y ~ x", t3)
  add("N2_U4.5",  "null", "x ~ U(-4.5,4.5); b0 = 0, b1 = 0.8",   "y ~ x", t3)
  add("N3_U3",    "null", "x ~ U(-3,3); b0 = 0, b1 = 0.8",       "y ~ x", t3)
  add("N4_U1",    "null", "x ~ U(-1,1); b0 = 0, b1 = 0.8",       "y ~ x", t3)
  add("N5_N1.5",  "null", "x ~ N(0, sd 1.5); b0 = 0, b1 = 0.8",  "y ~ x", t3,
      "1.5 read as the sd: checked against the Table III quantiles in hosmer97_check.R")
  add("N6_chi4",  "null", "x ~ chi2(4); b0 = -4.9, b1 = 0.65",   "y ~ x", t3)
  add("N7_3U6",   "null", "x1,x2,x3 iid U(-6,6); b0 = 0, b = 0.8/3 each",
      "y ~ x1 + x2 + x3", t3)
  add("N8_3N1.5", "null", "x1,x2,x3 iid N(0, sd 1.5); b0 = 0, b = 0.8/3 each",
      "y ~ x1 + x2 + x3", t3)
  add("N9_mixed", "null", "x1 ~ U(-6,6), x2 ~ N(0, sd 1.5), x3 ~ chi2(4); b0 = -1.3, b1 = b2 = 0.8/3, b3 = 0.65/3",
      "y ~ x1 + x2 + x3", t3)
  add("NB_HH02",  "null", "D ~ B(.5); (x1,x2 | D=d) ~ N((2d,2d), var 6, corr .5); b0 = 0, b1 = 0.8, b2 = -0.8, b3 = log 2",
      "y ~ x1 + x2 + d", "Hosmer and Hjort 2002, Table II, p. 2728")
  for (J in HOSMER97_J)
    add(sprintf("Q_J%.2f", J), "quadratic", sprintf("J = %.2f", J), "y ~ x",
        "Hosmer et al. 1997, p. 973; Hosmer and Hjort 2002, p. 2730",
        "x ~ U(-3,3); pi(-1.5) = .05, pi(3) = .95, pi(-3) = J")
  for (I in HOSMER97_I) {
    add(sprintf("Ia_I%.1f", I), "interaction_a", sprintf("I = %.1f", I), "y ~ x",
        "Hosmer et al. 1997, p. 973 (d and x*d omitted)",
        "x ~ U(-3,3), d ~ B(.5); pi(-3,0) = pi(-3,1) = .1, pi(3,0) = .2, pi(3,1) = .2 + I")
    add(sprintf("Ib_I%.1f", I), "interaction_b", sprintf("I = %.1f", I), "y ~ x + d",
        "Hosmer and Hjort 2002, p. 2730 (only x*d omitted; whether d was fitted there is unverified)",
        "same truth as interaction_a")
  }
  for (nm in names(HOSMER97_LINKS)) {
    a <- HOSMER97_LINKS[[nm]]
    add(nm, "link", sprintf("a1 = %g, a2 = %g", a[["a1"]], a[["a2"]]), "y ~ x",
        "Hosmer et al. 1997, p. 973 and Table V; Hosmer and Hjort 2002, p. 2730",
        "x ~ U(-3,3), eta = 0.8 x, P = plogis(h_alpha(eta)) (Stukel 1988)")
  }
  do.call(rbind, rows)
}

# ---------------------------------------------------------------------------
# The generator
# ---------------------------------------------------------------------------

make_hosmer97 <- function(cell, n, seed) {
  RNGkind("L'Ecuyer-CMRG")
  set.seed(seed)
  u6  <- function(m) runif(m, -6, 6)
  if (cell == "N1_U6")    { x <- data.frame(x = u6(n));                eta <- 0.8 * x$x; fam <- "null" }
  else if (cell == "N2_U4.5") { x <- data.frame(x = runif(n, -4.5, 4.5)); eta <- 0.8 * x$x; fam <- "null" }
  else if (cell == "N3_U3")   { x <- data.frame(x = runif(n, -3, 3));     eta <- 0.8 * x$x; fam <- "null" }
  else if (cell == "N4_U1")   { x <- data.frame(x = runif(n, -1, 1));     eta <- 0.8 * x$x; fam <- "null" }
  else if (cell == "N5_N1.5") { x <- data.frame(x = rnorm(n, 0, 1.5));    eta <- 0.8 * x$x; fam <- "null" }
  else if (cell == "N6_chi4") { x <- data.frame(x = rchisq(n, 4));        eta <- -4.9 + 0.65 * x$x; fam <- "null" }
  else if (cell == "N7_3U6") {
    x <- data.frame(x1 = u6(n), x2 = u6(n), x3 = u6(n))
    eta <- (0.8 / 3) * (x$x1 + x$x2 + x$x3); fam <- "null"
  } else if (cell == "N8_3N1.5") {
    x <- data.frame(x1 = rnorm(n, 0, 1.5), x2 = rnorm(n, 0, 1.5), x3 = rnorm(n, 0, 1.5))
    eta <- (0.8 / 3) * (x$x1 + x$x2 + x$x3); fam <- "null"
  } else if (cell == "N9_mixed") {
    x <- data.frame(x1 = u6(n), x2 = rnorm(n, 0, 1.5), x3 = rchisq(n, 4))
    eta <- -1.3 + (0.8 / 3) * (x$x1 + x$x2) + (0.65 / 3) * x$x3; fam <- "null"
  } else if (cell == "NB_HH02") {
    d <- rbinom(n, 1, 0.5)
    z1 <- rnorm(n); z2 <- rnorm(n)
    # var 6 and corr .5: x1 = sqrt(6) z1, x2 = sqrt(6) (.5 z1 + sqrt(.75) z2)
    x1 <- 2 * d + sqrt(6) * z1
    x2 <- 2 * d + sqrt(6) * (0.5 * z1 + sqrt(0.75) * z2)
    x <- data.frame(x1 = x1, x2 = x2, d = d)
    eta <- 0.8 * x1 - 0.8 * x2 + log(2) * d; fam <- "null"
  } else if (startsWith(cell, "Q_J")) {
    J <- as.numeric(sub("Q_J", "", cell))
    b <- quad_coef(J)
    x <- data.frame(x = runif(n, -3, 3))
    eta <- b[["b0"]] + b[["b1"]] * x$x + b[["b2"]] * x$x^2; fam <- "quadratic"
  } else if (startsWith(cell, "Ia_I") || startsWith(cell, "Ib_I")) {
    I <- as.numeric(sub("I[ab]_I", "", cell))
    b <- inter_coef(I)
    xx <- runif(n, -3, 3); d <- rbinom(n, 1, 0.5)
    x <- data.frame(x = xx, d = d)
    eta <- b[["b0"]] + b[["b1"]] * xx + b[["b2"]] * d + b[["b3"]] * xx * d
    fam <- if (startsWith(cell, "Ia")) "interaction_a" else "interaction_b"
  } else if (cell %in% names(HOSMER97_LINKS)) {
    a <- HOSMER97_LINKS[[cell]]
    x <- data.frame(x = runif(n, -3, 3))
    lin <- 0.8 * x$x
    eta <- stukel_h(lin, a[["a1"]], a[["a2"]]); fam <- "link"
    b <- a
  } else stop("unknown cell: ", cell)

  p <- plogis(eta)
  # H97 p. 971: y = 1 if u <= pi(x), u ~ U(0,1)
  y <- as.integer(runif(n) <= p)

  fit_formula <- switch(cell,
    N7_3U6 = , N8_3N1.5 = , N9_mixed = y ~ x1 + x2 + x3,
    NB_HH02 = y ~ x1 + x2 + d,
    if (startsWith(cell, "Ib_I")) y ~ x + d else y ~ x)
  d_unobserved <- NULL
  if (fam == "interaction_a") {             # d is unobserved in version a
    d_unobserved <- x$d
    x$d <- NULL
  }

  truth <- list(cell = cell, family = fam, eta = eta, p = p,
                coef = if (exists("b", inherits = FALSE)) b else NULL,
                d_unobserved = d_unobserved)
  list(x = x, y = y, fit_formula = fit_formula, truth = truth)
}
