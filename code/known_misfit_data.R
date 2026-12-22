# known_misfit_data.R -- the real data sets of the study (sourced by known_misfit_simulate.R).
#
# Every data set has a main-effects model that a published analysis corrects (or finds adequate, for the reverse
# question). This file holds the raw data, the coded design of the simple model ("naive"), the design of the corrected
# model ("theory") and the checks on the full data:
#   the likelihood-ratio test of the named terms (inclusion rule: p < .01),
#   whether the corrected model itself is adequate on the full data,
#   a few numbers that show what the correction changes in practice.
# It needs simulate_textbook.R (code_cov, the engine, PMAX2) to be sourced before. No subsample is drawn here.
#
# Coding: code_cov of simulate_textbook.R (factors to 0/1 dummies, two-valued numbers to 0/1, other numbers standardised on the
# full data). Corrections: a product is the product of the coded columns and is added; the square of experience is the
# square of the standardised column and is added; a logarithm, a root or a power that the published model puts in place
# of the raw variable replaces its column and is standardised. A changed link and unequal slopes across the cut points
# are no columns, so these sets have no theory design; their corrected model is only used for the decision effect.

LIB_L <- "data/known/Rlib"; CATH_L <- "data/known/dl/cath.rda"
std <- function(v) (v - mean(v)) / sd(v)
get_data <- function(name, pkg, lib = NULL) { e <- new.env(); data(list = name, package = pkg, lib.loc = lib, envir = e); e[[name]] }

## ---------------------------------------------------------------- corrections (S = the coded set)
cols_of <- function(S, v) which(S$var == v)
prod_cols <- function(S, a, b) {
  ia <- cols_of(S, a); ib <- cols_of(S, b)
  out <- do.call(cbind, lapply(ia, function(i) S$X[, i] * S$X[, ib, drop = FALSE]))
  colnames(out) <- as.vector(t(outer(S$names[ia], S$names[ib], paste, sep = ":"))); out
}
## new = named list of column blocks, one per named term; add them to the naive design or put them in place of a column
add_terms <- function(S, new) list(X = cbind(S$X, do.call(cbind, unname(new))), new = new, swapped = character(0))
swap_terms <- function(S, f) {                                # f = list(variable = function of the raw values)
  X <- S$X; nm <- S$names; new <- list()
  for (v in names(f)) { i <- cols_of(S, v); z <- std(f[[v]](S$raw[, i])); lab <- paste0(names(formals(f[[v]]))[1], "_", v)
    X[, i] <- z; nm[i] <- lab; new[[v]] <- matrix(z, dimnames = list(NULL, lab)) }
  colnames(X) <- nm; list(X = X, new = new, swapped = names(f))
}

## ---------------------------------------------------------------- the raw data
raw_sets <- function() {
  L <- list(); add <- function(...) { s <- list(...); L[[s$name]] <<- s }

  d <- carData::Cowles
  add(name = "cowles", fam = "bin", label = "Volunteering and personality", source = "R package carData, Cowles", licence = "GPL (>= 2)",
      y = as.integer(d$volunteer == "yes"), X = d[, c("sex", "neuroticism", "extraversion")], raw = d, kind = "interaction",
      term = "neuroticism x extraversion", event = "volunteers for a psychology experiment",
      theory = function(S) add_terms(S, list(NxE = prod_cols(S, "neuroticism", "extraversion"))))

  d <- carData::Wells
  add(name = "wells", fam = "bin", label = "Switching wells, Bangladesh", source = "R package carData, Wells", licence = "GPL (>= 2)",
      y = as.integer(d$switch == "yes"), X = d[, c("arsenic", "distance", "education", "association")], raw = d, kind = "log",
      term = "log(arsenic) in place of arsenic", event = "household switches to a safe well",
      theory = function(S) swap_terms(S, list(arsenic = function(log) base::log(log))))

  d <- get_data("PSID1976", "AER", LIB_L); d$nwifeinc <- (d$fincome - d$hours * d$wage) / 1000
  add(name = "mroz", fam = "bin", label = "Work of married women, USA", source = "R package AER, PSID1976", licence = "GPL-2 | GPL-3",
      y = as.integer(d$participation == "yes"), X = d[, c("nwifeinc", "education", "experience", "age", "youngkids", "oldkids")],
      raw = d, kind = "square", term = "square of experience", event = "wife in the labour force",
      theory = function(S) { z <- S$X[, cols_of(S, "experience"), drop = FALSE]^2; colnames(z) <- "experience_sq"; add_terms(S, list(exp2 = z)) })

  b <- data.frame(logdose = c(1.6907, 1.7242, 1.7552, 1.7842, 1.8113, 1.8369, 1.8610, 1.8839),
                  n = c(59, 60, 62, 56, 63, 59, 62, 60), dead = c(6, 13, 18, 28, 52, 53, 61, 60))
  d <- b[rep(1:8, b$n), "logdose", drop = FALSE]; rownames(d) <- NULL
  add(name = "beetles", fam = "bin", label = "Beetles and carbon disulphide", source = "Bliss (1935), table as in Dobson (2002, Table 7.2)",
      licence = "published table", y = unlist(lapply(1:8, function(i) rep(1:0, c(b$dead[i], b$n[i] - b$dead[i])))), X = d, raw = b,
      kind = "link", term = "complementary log-log link", event = "beetle is killed", theory = NULL, alt = "cloglog")

  d <- aplore3::burn1000
  add(name = "burn", fam = "bin", label = "Death after burn injury", source = "R package aplore3, burn1000", licence = "GPL-3",
      y = as.integer(d$death == "Dead"), X = d[, c("age", "tbsa", "race", "inh_inj")], raw = d, kind = "power",
      term = "age squared in place of age and sqrt(burn area) in place of burn area", event = "death in hospital",
      theory = function(S) swap_terms(S, list(age = function(sq) sq^2, tbsa = function(sqrt) base::sqrt(sqrt))))

  d <- get_data("Evans", "lbreg", LIB_L); names(d)[names(d) == "CDH"] <- "CHD"
  add(name = "evans", fam = "bin", label = "Evans County heart study", source = "R package lbreg, Evans", licence = "GPL-2",
      y = as.integer(d$CHD), X = d[, c("CAT", "AGE", "ECG", "SMK", "CHL", "HPT")], raw = d, kind = "interaction",
      term = "CAT x CHL and CAT x HPT", event = "coronary heart disease",
      theory = function(S) add_terms(S, list(CATxCHL = prod_cols(S, "CAT", "CHL"), CATxHPT = prod_cols(S, "CAT", "HPT"))))

  e <- new.env(); load(CATH_L, envir = e); d <- as.data.frame(e$cath); src <- "hbiostat.org/data (acath), copy in medicaldata, cath"
  lic <- "MIT (medicaldata); the source page lets anyone use the data with an acknowledgement"
  k <- complete.cases(d[, c("sigdz", "sex", "age", "choleste")]); d1 <- d[k, ]
  add(name = "cath", fam = "bin", label = "Significant coronary disease", source = src, licence = lic,
      y = as.integer(d1$sigdz), X = d1[, c("sex", "age", "choleste")], raw = d1, kind = "interaction",
      term = "age x cholesterol and sex x age", event = "significant coronary disease",
      theory = function(S) add_terms(S, list(AGExCHOL = prod_cols(S, "age", "choleste"), SEXxAGE = prod_cols(S, "sex", "age"))))

  d2 <- d[which(d$sigdz == 1 & !is.na(d$tvdlm)), ]
  add(name = "duration", fam = "bin", label = "Severe coronary disease and duration of symptoms", source = src, licence = lic,
      y = as.integer(d2$tvdlm), X = d2[, "cad_dur", drop = FALSE], raw = d2, kind = "log",
      term = "log10(months + 1) in place of months", event = "three-vessel or left main disease",
      theory = function(S) swap_terms(S, list(cad_dur = function(log) log10(log + 1))))

  d <- carData::Womenlf
  add(name = "womenlf", fam = "ord", label = "Work of married women, Canada", source = "R package carData, Womenlf", licence = "GPL (>= 2)",
      y = factor(d$partic, levels = c("not.work", "parttime", "fulltime")), X = d[, c("hincome", "children")], raw = d, kind = "npo",
      term = "different slopes at the two cut points", event = "works for pay, part or full time", cut = 2, theory = NULL, alt = "separate")

  d <- carData::WVS
  add(name = "wvs", fam = "ord", label = "Attitude to poverty policy, four countries", source = "R package carData, WVS", licence = "GPL (>= 2)",
      y = d$poverty, X = d[, c("religion", "degree", "country", "age", "gender")], raw = d, kind = "interaction", term = "country x age",
      event = "says the government does enough or too much", cut = 2,
      theory = function(S) add_terms(S, list(COUNTRYxAGE = prod_cols(S, "country", "age"))))

  d <- VGAM::pneumo; w <- c(d$normal, d$mild, d$severe)
  add(name = "pneumo", fam = "ord", label = "Lung disease of coal miners", source = "R package VGAM, pneumo", licence = "GPL-3",
      y = factor(rep(rep(1:3, each = nrow(d)), w)), X = data.frame(years = rep(rep(d$exposure.time, 3), w)), raw = d, kind = "log",
      term = "log(years of exposure) in place of years", event = "mild or severe disease", cut = 2,
      theory = function(S) swap_terms(S, list(years = function(log) base::log(log))))

  d <- MASS::housing; h <- d[rep(seq_len(nrow(d)), d$Freq), ]
  add(name = "housing", fam = "ord", label = "Satisfaction with housing, Copenhagen", source = "R package MASS, housing", licence = "GPL-2 | GPL-3",
      y = h$Sat, X = h[, c("Infl", "Type", "Cont")], raw = d, kind = "interaction", term = "influence x type of housing",
      event = "high satisfaction", cut = 3, theory = function(S) add_terms(S, list(INFLxTYPE = prod_cols(S, "Infl", "Type"))))

  M <- matrix(c(64, 94, 58, 46, 57, 94, 54, 40, 57, 105, 65, 60, 72, 141, 77, 94, 36, 97, 54, 78, 21, 71, 54, 71), 6, 4, byrow = TRUE)
  add(name = "mental", fam = "ord", label = "Mental health and parents' status, Manhattan", source = "Srole et al. (1962), table in Agresti (1989, Table 5)",
      licence = "published table", y = factor(rep(1:4, colSums(M))), X = data.frame(status = rep(rep(1:6, 4), as.vector(M))), raw = M,
      kind = "none", term = "none: the simple model is adequate", event = "moderate symptoms or impaired", cut = 3, theory = NULL)
  L
}

## ---------------------------------------------------------------- fits and likelihood-ratio tests on the full data
ll_fit <- function(Y, X, W = NULL) lr_ll(fit_cum(Y, X, W = W))
indep_cols <- function(X, Z) {                                # the columns of Z that add something to (1, X)
  Q <- qr(cbind(1, X, Z), tol = 1e-9); k <- ncol(X) + 1L; piv <- Q$pivot[seq_len(Q$rank)]
  Z[, sort(piv[piv > k]) - k, drop = FALSE]
}
lr_test <- function(Y, X, Z, l0 = NULL) {
  if (is.null(l0)) l0 <- ll_fit(Y, X)
  Z <- indep_cols(X, Z); if (!ncol(Z)) return(NULL)
  l1 <- ll_fit(Y, cbind(X, Z)); s <- max(0, 2 * (l1 - l0)); c(LR = s, df = ncol(Z), p = pchisq(s, ncol(Z), lower.tail = FALSE))
}

## Is a fitted model adequate on the full data? Squares of every variable with more than two values and all two-way
## products of the variables that the model does not hold yet, one at a time and together; the square of the fitted
## predictor (a wrong link shows there); for ordered outcomes slopes that differ between the cut points. Likelihood-ratio
## tests only, none of the goodness-of-fit tests under study.
adequacy <- function(Y, X, V) {                               # V = list of the variables, each a matrix of coded columns
  l0 <- ll_fit(Y, X); T <- list(); nv <- names(V)
  for (a in nv) if (ncol(V[[a]]) == 1 && length(unique(V[[a]][, 1])) > 2) T[[paste0(a, "^2")]] <- V[[a]]^2
  if (length(nv) > 1) for (i in seq_len(length(nv) - 1)) for (j in (i + 1):length(nv))
    T[[paste(nv[i], nv[j], sep = " x ")]] <- do.call(cbind, lapply(seq_len(ncol(V[[i]])), function(a) V[[i]][, a] * V[[j]]))
  one <- do.call(rbind, lapply(names(T), function(t) { r <- lr_test(Y, X, T[[t]], l0); if (is.null(r)) NULL else data.frame(term = t, t(r)) }))
  joint <- if (length(T)) lr_test(Y, X, do.call(cbind, T), l0) else NULL
  f <- fit_cum(Y, X); eta <- drop(X %*% f$psi[-seq_len(ncol(Y) - 1L)]); link <- lr_test(Y, X, cbind(std(eta)^2), l0)
  npo <- if (ncol(Y) > 2) { s <- 2 * (ll_fit(Y, X, W = X) - l0); d <- ncol(X) * (ncol(Y) - 2L)
    c(LR = s, df = d, p = pchisq(s, d, lower.tail = FALSE)) } else NULL
  pv <- function(r) if (is.null(r)) NA else r[["p"]]
  out <- list(one = one, joint = joint, link = link, npo = npo, p_joint = pv(joint), p_min_bonf = if (is.null(one)) NA else min(1, min(one$p) * nrow(one)),
              p_link = pv(link), p_npo = pv(npo), worst = if (is.null(one)) "" else one$term[which.min(one$p)])
  out$ok <- all(unlist(out[c("p_joint", "p_min_bonf", "p_link", "p_npo")]) > 0.05, na.rm = TRUE); out
}

## asymmetric link family of Aranda-Ordaz (1981): lambda = 1 logit, lambda -> 0 complementary log-log; one covariate
aranda_ordaz <- function(y01, x) {
  ll <- function(lam) { nll <- function(th) { e <- exp(pmin(th[1] + th[2] * x, 700)); p <- if (lam < 1e-6) -expm1(-e) else 1 - (1 + lam * e)^(-1 / lam)
                        p <- pmin(pmax(p, 1e-12), 1 - 1e-12); -sum(y01 * log(p) + (1 - y01) * log(1 - p)) }
                        -optim(c(0.5, 2), nll, method = "BFGS", control = list(reltol = 1e-12, maxit = 500))$value }
  g <- c(0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5); v <- vapply(g, ll, 1); k <- which.max(v)
  o <- optimize(ll, c(g[max(1, k - 1)], g[min(length(g), k + 1)]), maximum = TRUE, tol = 1e-3)
  m <- max(v, o$objective); s <- max(0, 2 * (m - ll(1))); c(LR = s, df = 1, p = pchisq(s, 1, lower.tail = FALSE), lambda = if (o$objective > max(v)) o$maximum else g[k])
}

## ---------------------------------------------------------------- the corrected model as a predictor of the event
## P(event) for the rows of X; the event is Y >= cut (binary: Y = 2)
prob_cum <- function(psi, K, X, cut) plogis(drop(X %*% psi[-seq_len(K - 1L)]) - psi[cut - 1L])
## the logits of categories 2..c against category 1, each with its own coefficients: the corrected model when the slopes differ
## between the cut points (the work of married women in Canada)
## Xs = list of design matrices, one per non-reference category (2..c); psi = c(b_2, ..., b_c)
separate_eval <- function(psi, Y, Xs, info = TRUE) {
  n <- nrow(Y); nc <- ncol(Y); ps <- vapply(Xs, ncol, 1L); off <- c(0L, cumsum(ps))
  E <- matrix(0, n, nc)
  for (l in 2:nc) E[, l] <- drop(Xs[[l - 1]] %*% psi[off[l - 1] + seq_len(ps[l - 1])])
  E <- E - apply(E, 1, max); P <- exp(E); P <- P / rowSums(P)
  if (any(!is.finite(P)) || any(P <= 0)) return(list(ok = FALSE))
  ll <- sum(log(P[Y > 0]))
  if (!info) return(list(ok = TRUE, P = P, ll = ll))
  q <- off[nc]; U <- numeric(q); I <- matrix(0, q, q)
  for (l in 2:nc) {
    il <- off[l - 1] + seq_len(ps[l - 1])
    U[il] <- colSums(Xs[[l - 1]] * (Y[, l] - P[, l]))
    for (m in l:nc) {
      im <- off[m - 1] + seq_len(ps[m - 1])
      w <- if (m == l) P[, l] * (1 - P[, l]) else -P[, l] * P[, m]
      B <- crossprod(Xs[[l - 1]] * w, Xs[[m - 1]])
      I[il, im] <- B; if (m != l) I[im, il] <- t(B)
    }
  }
  list(ok = TRUE, P = P, ll = ll, U = U, I = I)
}

fit_separate <- function(Y, Xs, start = NULL, maxit = 200L) {
  if (any(colSums(Y) == 0)) return(list(ok = FALSE, why = "empty_category"))
  q <- sum(vapply(Xs, ncol, 1L))
  psi <- if (is.null(start)) rep(0, q) else start
  cur <- separate_eval(psi, Y, Xs)
  if (!cur$ok) return(list(ok = FALSE, why = "bad_start"))
  for (it in 1:maxit) {
    st <- tryCatch(solve(cur$I, cur$U), error = function(e) NULL)
    if (is.null(st)) return(list(ok = FALSE, why = "singular_info"))
    h <- 1; acc <- FALSE
    for (hh in 1:40) {
      new <- separate_eval(psi + h * st, Y, Xs)
      if (new$ok && new$ll >= cur$ll - 1e-10) { acc <- TRUE; break }
      h <- h / 2
    }
    if (!acc) return(fail_last("no_ascent", cur, psi, NULL))
    psi <- psi + h * st; dll <- new$ll - cur$ll; cur <- new
    if (max(abs(h * st)) < 1e-9 || (abs(dll) < 1e-12 && max(abs(cur$U)) < 1e-6)) break
  }
  if (diverged(psi, cur$I)) return(fail_last("divergent_coef", cur, psi, NULL))
  if (max(abs(cur$U)) >= 1e-4) return(fail_last("no_convergence", cur, psi, NULL))
  c(cur, list(psi = psi, iter = it))
}

fit_alt <- function(alt, y, Y, X) {
  if (alt == "cloglog") {
    g <- suppressWarnings(glm.fit(cbind(1, X), as.integer(y == 2L), family = binomial("cloglog")))
    list(ok = g$converged && max(abs(g$coefficients)) < 25, alt = alt, b = g$coefficients)
  } else { f <- fit_separate(Y, rep(list(cbind(1, X)), ncol(Y) - 1L)); list(ok = isTRUE(f$ok), alt = alt, b = f$psi, K = ncol(Y)) }
}
prob_alt <- function(m, X, cut) {
  if (m$alt == "cloglog") return(-expm1(-exp(drop(cbind(1, X) %*% m$b))))
  E <- cbind(0, cbind(1, X) %*% matrix(m$b, ncol(X) + 1L)); P <- exp(E - apply(E, 1, max)); P <- P / rowSums(P)
  rowSums(P[, cut:m$K, drop = FALSE])
}

## ---------------------------------------------------------------- one prepared set
prepare_l <- function(s) {
  yy <- if (s$fam == "bin") as.integer(s$y) + 1L else as.integer(droplevels(factor(s$y)))
  cv <- code_cov(s$X, yy); y <- cv$y; K <- if (s$fam == "bin") 2L else max(y); X <- cv$X
  var <- vapply(cv$names, function(n) { h <- names(s$X)[n == names(s$X) | startsWith(n, paste0(names(s$X), "_"))]; h[which.max(nchar(h))] }, "")
  S <- list(name = s$name, label = s$label, fam = s$fam, source = s$source, licence = s$licence, kind = s$kind, term = s$term,
            event = s$event, cut = if (is.null(s$cut)) 2L else as.integer(s$cut), N = nrow(X), K = K, p = ncol(X), X = X, raw = cv$raw,
            type = cv$type, names = cv$names, var = unname(var), y = y, counts = tabulate(y, K), data = s$raw, dropped = cv$dropped, alt = s$alt)
  Y <- onehot(y, K); f0 <- fit_cum(Y, X); stopifnot(isTRUE(f0$ok)); S$psi0 <- f0$psi; S$rate <- mean(y >= S$cut)
  V <- lapply(split(seq_along(S$var), factor(S$var, unique(S$var))), function(j) X[, j, drop = FALSE])
  if (!is.null(s$theory)) {
    th <- s$theory(S); f1 <- fit_cum(Y, th$X); stopifnot(isTRUE(f1$ok))
    S$X2 <- th$X; S$names2 <- colnames(th$X); S$p2 <- ncol(th$X); S$psi1 <- f1$psi; S$swapped <- th$swapped
    S$type2 <- ifelse(apply(th$X, 2, function(v) length(unique(v)) <= 2), "bin", "cont")
    S$Z <- do.call(cbind, unname(th$new))                     # the named terms, for the nested likelihood-ratio test
    S$test <- lr_test(Y, X, S$Z, f0$ll); S$test1 <- lapply(th$new, function(z) lr_test(Y, X, z, f0$ll))
    if (length(th$swapped)) {
      S$back <- lr_test(Y, th$X, X[, S$var %in% th$swapped, drop = FALSE], f1$ll)
      for (v in th$swapped) V[[v]] <- th$new[[v]]
    }
    S$ad <- adequacy(Y, th$X, V)
  } else {
    S$p2 <- NA
    if (s$kind == "none") S$ad <- adequacy(Y, X, V)
    if (s$kind == "link") S$test <- aranda_ordaz(as.integer(y == 2L), X[, 1])
    if (s$kind == "npo") S$test <- c(p = po_score_p(Y, X, f0), p_brant = brant_ord(y, X, K)[["p"]])
    if (!is.null(s$alt)) { S$fit_alt <- fit_alt(s$alt, y, Y, X); stopifnot(S$fit_alt$ok) }
  }
  S$ns <- NS[NS <= S$N / 2 & S$p <= PMAX2[as.character(NS)]]
  S$ns2 <- if (is.null(s$theory)) integer(0) else S$ns[S$p2 <= PMAX2[as.character(S$ns)]]
  S$prob0 <- prob_cum(S$psi0, K, X, S$cut)                    # fits to all N rows: the simple and the corrected model
  S$ref <- if (!is.null(s$theory)) prob_cum(S$psi1, K, S$X2, S$cut) else if (!is.null(s$alt)) prob_alt(S$fit_alt, X, S$cut) else NULL
  S$include <- s$kind == "none" || S$test[["p"]] < 0.01
  S
}

## ---------------------------------------------------------------- what the correction changes, on the full data
## One line per quantity: the value under the simple model, under the corrected model and, where it exists, in the data.
practice <- function(S) {
  d <- S$data; out <- list()
  add <- function(q, naive, theory, obs = NA) out[[length(out) + 1]] <<- data.frame(set = S$name, quantity = q, simple = signif(unname(naive), 3),
                                                                                  corrected = signif(unname(theory), 3), observed = signif(unname(obs), 3))
  pr <- function(m, nd) unname(predict(m, nd, type = "response"))
  if (S$name == "cowles") {
    a <- glm(volunteer == "yes" ~ sex + neuroticism + extraversion, binomial, d); b <- update(a, . ~ . + neuroticism:extraversion)
    for (N in c(3, 20)) add(sprintf("odds ratio of volunteering for 5 more points of extraversion, neuroticism %d", N),
                            exp(5 * coef(a)["extraversion"]), exp(5 * (coef(b)["extraversion"] + N * coef(b)["neuroticism:extraversion"])))
  } else if (S$name == "wells") {
    a <- glm(switch == "yes" ~ arsenic + distance + education + association, binomial, d); b <- update(a, . ~ . - arsenic + log(arsenic))
    for (v in c(0.5, 1.3, 5)) { nd <- data.frame(arsenic = v, distance = median(d$distance), education = median(d$education), association = "no")
      add(sprintf("probability of switching at arsenic %.1f, other covariates at their medians", v), pr(a, nd), pr(b, nd)) }
  } else if (S$name == "mroz") {
    a <- glm(participation == "yes" ~ nwifeinc + education + experience + age + youngkids + oldkids, binomial, d); b <- update(a, . ~ . + I(experience^2))
    for (v in c(0, 10, 35)) { nd <- data.frame(nwifeinc = median(d$nwifeinc), education = 12, experience = v, age = 45, youngkids = 0, oldkids = 1)
      add(sprintf("probability of work after %d years of experience (age 45, 12 years of school)", v), pr(a, nd), pr(b, nd)) }
  } else if (S$name == "beetles") {
    x <- S$raw[, 1]; y <- as.integer(S$y == 2L); a <- glm(y ~ x, binomial); b <- glm(y ~ x, binomial("cloglog"))
    for (q in c(.5, .9, .99)) add(sprintf("dose (mg/l) that kills %g%% of the beetles", 100 * q), 10^((qlogis(q) - coef(a)[1]) / coef(a)[2]),
                                  10^((log(-log(1 - q)) - coef(b)[1]) / coef(b)[2]))
  } else if (S$name == "burn") {
    a <- glm(death == "Dead" ~ age + tbsa + race + inh_inj, binomial, d); b <- glm(death == "Dead" ~ I(age^2) + sqrt(tbsa) + race + inh_inj, binomial, d)
    for (v in list(c(30, 60), c(70, 5), c(70, 30))) { nd <- data.frame(age = v[1], tbsa = v[2], race = "White", inh_inj = "No")
      add(sprintf("probability of death, age %d, burn area %d%%, white, no inhalation injury", v[1], v[2]), pr(a, nd), pr(b, nd)) }
  } else if (S$name == "evans") {
    a <- glm(CHD ~ CAT + AGE + ECG + SMK + CHL + HPT, binomial, d); b <- update(a, . ~ . + CAT:CHL + CAT:HPT)
    for (v in list(c(200, 0), c(200, 1), c(240, 0), c(240, 1)))
      add(sprintf("odds ratio of high catecholamine, cholesterol %d, %s", v[1], if (v[2]) "hypertension" else "no hypertension"),
          exp(coef(a)["CAT"]), exp(coef(b)["CAT"] + v[1] * coef(b)["CAT:CHL"] + v[2] * coef(b)["CAT:HPT"]))
  } else if (S$name == "cath") {
    a <- glm(sigdz ~ sex + age + choleste, binomial, d); b <- update(a, . ~ . + age:choleste + sex:age)
    for (v in c(35, 50, 65)) add(sprintf("odds ratio for 50 mg/dl more cholesterol at age %d", v), exp(50 * coef(a)["choleste"]),
                                 exp(50 * (coef(b)["choleste"] + v * coef(b)["age:choleste"])))
  } else if (S$name == "duration") {
    a <- glm(tvdlm ~ cad_dur, binomial, d); b <- glm(tvdlm ~ log10(cad_dur + 1), binomial, d)
    for (v in list(c(0, 0), c(6, 12), c(120, 180))) { k <- d$cad_dur >= v[1] & d$cad_dur <= v[2]
      add(sprintf("mean probability of severe disease, symptoms for %g to %g months", v[1], v[2]), mean(pr(a, d[k, ])), mean(pr(b, d[k, ])), mean(d$tvdlm[k])) }
  } else if (S$name == "womenlf") {
    f <- fit_cum(onehot(S$y, 3), S$X); m <- S$fit_alt; k <- S$X[, cols_of(S, "children")] == 1
    for (g in c(FALSE, TRUE)) for (cut in 2:3) { w <- k == g
      add(sprintf("share %s, %s", if (cut == 2) "in paid work" else "in full-time work", if (g) "with children" else "no children"),
          mean(prob_cum(f$psi, 3, S$X, cut)[w]), mean(prob_alt(m, S$X, cut)[w]), mean(S$y[w] >= cut)) }
  } else if (S$name == "wvs") {
    a <- MASS::polr(poverty ~ religion + degree + country + age + gender, d); b <- update(a, . ~ . + country:age)
    for (v in levels(d$country)) { i <- paste0("country", v, ":age")
      add(sprintf("odds ratio for 20 more years of age, %s", v), exp(20 * coef(a)["age"]), exp(20 * (coef(b)["age"] + if (i %in% names(coef(b))) coef(b)[i] else 0))) }
    P <- predict(a, d, type = "probs")[, 3]
    for (v in levels(d$country)) add(sprintf("share who say 'too much' is done, %s (unequal slopes, not the named term)", v), mean(P[d$country == v]), NA, mean(d$poverty[d$country == v] == "Too Much"))
  } else if (S$name == "pneumo") {
    x <- S$raw[, 1]; y <- factor(S$y, ordered = TRUE); a <- MASS::polr(y ~ x); b <- MASS::polr(y ~ log(x))
    for (q in c(.05, .10, .25)) add(sprintf("years of exposure at a %g%% risk of mild or severe disease", 100 * q), (a$zeta[1] - qlogis(1 - q)) / coef(a),
                                    exp((b$zeta[1] - qlogis(1 - q)) / coef(b)))
  } else if (S$name == "housing") {
    h <- d[rep(seq_len(nrow(d)), d$Freq), ]; a <- MASS::polr(Sat ~ Infl + Type + Cont, h); b <- update(a, . ~ . + Infl:Type)
    for (v in c("Tower", "Apartment", "Atrium", "Terrace")) { nd <- data.frame(Infl = c("Low", "High"), Type = v, Cont = "High"); lo <- function(m) qlogis(predict(m, nd, type = "probs")[, 3])
      add(sprintf("odds ratio of high satisfaction, high against low influence, %s", tolower(v)), exp(diff(lo(a))), exp(diff(lo(b)))) }
  }
  if (length(out)) do.call(rbind, out) else NULL
}
