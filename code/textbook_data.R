# textbook_data.R -- public data sets with a binary response for the textbook pool: which ones are used, and how they are prepared.
#   Rscript textbook_data.R A        data sets of the R packages aplore3 and mlbench
#   Rscript textbook_data.R B        data sets of PMLB, files data/textbook_raw/pmlb/<name>.tsv.gz (download_collections.sh fetches them)
# Writes data/textbook_raw/datasets.csv: one row per data set with its size after preparation and, if it was left out, the reason.
# simulate_textbook.R reads this file and the functions below.

CENSUS_DIR <- "data/textbook_raw"

# ---------------------------------------------------------------------------
# Data sets
# ---------------------------------------------------------------------------
yes <- function(f, lev) as.integer(f == lev)
part_A <- function() {
  suppressWarnings(suppressPackageStartupMessages({ library(aplore3); library(mlbench) }))
  e <- new.env()
  L <- list()
  add <- function(name, source, licence, stratum, y, X, dropped) {
    L[[length(L) + 1]] <<- list(name = name, source = source, licence = licence, stratum = stratum,
                                 y = y, X = X, dropped = dropped)
  }
  a3 <- "aplore3 (GPL-3)"
  d <- aplore3::lowbwt;  add("lowbwt", "aplore3", a3, "clinical", yes(d$low, "< 2500 g"), d[, c("age","lwt","race","smoke","ptl","ht","ui","ftv")], "id, bwt")
  d <- aplore3::icu;     add("icu", "aplore3", a3, "clinical", yes(d$sta, "Died"), d[, setdiff(names(d), c("id","sta"))], "id")
  d <- aplore3::chdage;  add("chdage", "aplore3", a3, "clinical", yes(d$chd, "Yes"), d[, "age", drop = FALSE], "id, agegrp")
  d <- aplore3::glow500; add("glow500", "aplore3", a3, "clinical", yes(d$fracture, "Yes"),
                             d[, c("priorfrac","age","weight","height","premeno","momfrac","armassist","smoke","raterisk")],
                             "sub_id, site_id, phy_id, fracscore, bmi")
  d <- aplore3::myopia;  add("myopia", "aplore3", a3, "clinical", yes(d$myopic, "Yes"),
                             d[, setdiff(names(d), c("id","studyyear","myopic","diopterhr"))], "id, studyyear, diopterhr")
  d <- aplore3::burn1000; add("burn1000", "aplore3", a3, "clinical", yes(d$death, "Dead"),
                              d[, c("age","gender","race","tbsa","inh_inj","flame")], "id, facility")
  d <- aplore3::nhanes;  ok <- !is.na(d$obese)
  d <- d[ok, ];          add("nhanes", "aplore3", a3, "clinical", yes(d$obese, "Yes"),
                             d[, setdiff(names(d), c("id","samplewt","psu","strata","bmi","wt","ht","obese"))],
                             "id, samplewt, psu, strata, bmi, wt, ht")
  mb <- "mlbench (GPL-2)"
  data(PimaIndiansDiabetes2, package = "mlbench", envir = e); d <- e$PimaIndiansDiabetes2
  add("PimaIndiansDiabetes2", "mlbench", mb, "clinical", yes(d$diabetes, "pos"), d[, setdiff(names(d), "diabetes")], "")
  data(BreastCancer, package = "mlbench", envir = e); d <- e$BreastCancer
  X <- as.data.frame(lapply(d[, 2:10], function(v) as.numeric(as.character(v))))
  add("BreastCancer", "mlbench", mb, "clinical", yes(d$Class, "malignant"), X, "Id")
  data(HouseVotes84, package = "mlbench", envir = e); d <- e$HouseVotes84
  add("HouseVotes84", "mlbench", mb, "ML", yes(d$Class, "republican"), d[, -1], "")
  data(Ionosphere, package = "mlbench", envir = e); d <- e$Ionosphere
  add("Ionosphere", "mlbench", mb, "ML", yes(d$Class, "good"), d[, setdiff(names(d), c("V2","Class"))], "V2 (constant)")
  data(Sonar, package = "mlbench", envir = e); d <- e$Sonar
  add("Sonar", "mlbench", mb, "ML", yes(d$Class, "M"), d[, setdiff(names(d), "Class")], "")
  L
}

PMLB_CLIN <- c("appendicitis","biomed","breast_cancer","breast_cancer_wisconsin_diagnostic","dis","haberman",
               "heart_disease_cleveland","heart_disease_hungarian","heart_disease_va_long_beach",
               "heart_disease_zurich","hepatitis","horse_colic_surgery","hypothyroid","saheart","spect")
# magic (19,020 rows) keeps the rules, too, but it is not used: a later step of the first screening took too long on it
PMLB_ML <- c("analcatdata_boxing1","analcatdata_boxing2","analcatdata_creditscore","analcatdata_lawsuit",
             "credit_approval_australia","credit_approval_germany","irish","phoneme","prnn_crabs",
             "profb","titanic")
part_B <- function() {
  L <- list()
  for (nm in c(PMLB_CLIN, PMLB_ML)) {
    f <- file.path(CENSUS_DIR, "pmlb", paste0(nm, ".tsv.gz"))
    if (!file.exists(f)) { message("missing ", f); next }
    d <- read.delim(gzfile(f))
    y <- d$target; X <- d[, setdiff(names(d), "target"), drop = FALSE]
    lev <- sort(unique(y)); yy <- as.integer(y == lev[2])
    if (mean(yy) > 0.5) yy <- 1L - yy                        # event = minority class
    # integer-coded nominal columns (3-9 distinct integer values) become factors
    for (v in names(X)) {
      u <- unique(X[[v]][!is.na(X[[v]])])
      if (length(u) >= 3 && length(u) <= 9 && all(u == round(u))) X[[v]] <- factor(X[[v]])
    }
    # if the dummies would push p above 30, revert factors (most levels first) to numeric
    pcount <- function(X) sum(vapply(X, function(v) if (is.factor(v)) nlevels(droplevels(v)) - 1L else 1L, 1L))
    while (pcount(X) > 30 && any(vapply(X, is.factor, TRUE))) {
      fv <- names(X)[vapply(X, is.factor, TRUE)]
      big <- fv[which.max(vapply(X[fv], nlevels, 1L))]
      X[[big]] <- as.numeric(as.character(X[[big]]))
    }
    L[[length(L) + 1]] <- list(name = nm, source = "PMLB", licence = "PMLB (MIT; source licence varies)",
                               stratum = if (nm %in% PMLB_CLIN) "clinical" else "ML", y = yy, X = X, dropped = "")
  }
  L
}

# ---------------------------------------------------------------------------
# Preparation and rules for inclusion
# ---------------------------------------------------------------------------
prep <- function(s) {
  X <- s$X; y <- s$y
  miss <- vapply(X, function(v) mean(is.na(v)), 1)
  dropNA <- names(X)[miss > 0.20]
  X <- X[, miss <= 0.20, drop = FALSE]
  cc <- complete.cases(X) & !is.na(y); X <- X[cc, , drop = FALSE]; y <- y[cc]
  cols <- list(); type <- character(); var <- character()
  for (v in names(X)) {
    u <- X[[v]]
    if (is.factor(u) || is.character(u)) {
      u <- droplevels(factor(u)); nl <- nlevels(u)
      if (nl < 2) next
      if (nl == 2) { cols[[v]] <- as.numeric(u == levels(u)[2]); type[v] <- "bin"; var[v] <- v }
      else for (l in levels(u)[-1]) { nm <- paste0(v, "_", make.names(l)); cols[[nm]] <- as.numeric(u == l); type[nm] <- "bin"; var[nm] <- v }
    } else {
      nu <- length(unique(u))
      if (nu < 2) next
      if (nu == 2) { cols[[v]] <- as.numeric(u == max(u)); type[v] <- "bin" }
      else { cols[[v]] <- (u - mean(u)) / sd(u); type[v] <- if (nu >= 5) "cont" else "ord" }
      var[v] <- v
    }
  }
  Xs <- do.call(cbind, cols); colnames(Xs) <- names(cols)
  keep <- apply(Xs, 2, function(c) length(unique(c)) > 1)
  Xs <- Xs[, keep, drop = FALSE]; type <- type[colnames(Xs)]; var <- var[colnames(Xs)]
  colnames(Xs) <- make.names(colnames(Xs), unique = TRUE); names(type) <- names(var) <- colnames(Xs)
  n <- nrow(Xs); p <- ncol(Xs); minority <- min(sum(y), n - sum(y))
  reason <- ""
  if (n < 100) reason <- "n < 100"
  else if (minority < 20) reason <- "minority < 20"
  else if (p > 30) reason <- "p > 30"
  fit <- NULL
  if (reason == "") {
    warn <- FALSE
    fit <- withCallingHandlers(glm(y ~ Xs, family = binomial()),
                               warning = function(w) { warn <<- TRUE; invokeRestart("muffleWarning") })
    b <- coef(fit)
    if (!fit$converged || warn || any(!is.finite(b)) || any(abs(b[-1]) > 15)) reason <- "separation / no convergence"
  }
  list(Xs = Xs, y = y, type = type, var = var, n = n, p = p, minority = minority, reason = reason,
       dropNA = paste(dropNA, collapse = " "))
}

# ---------------------------------------------------------------------------
describe <- function(s) {
  pr <- prep(s)
  data.frame(set = s$name, source = s$source, licence = s$licence, stratum = s$stratum, n_raw = length(s$y), p_raw = ncol(s$X), n = pr$n, p = pr$p,
             n_cont = sum(pr$type == "cont"), n_ord = sum(pr$type == "ord"), n_bin = sum(pr$type == "bin"), minority = pr$minority,
             dropped = s$dropped, dropped_missing = pr$dropNA, included = pr$reason == "", reason = pr$reason, stringsAsFactors = FALSE)
}
if (sys.nframe() == 0L) {
  part <- commandArgs(TRUE)[1]; dir.create(CENSUS_DIR, recursive = TRUE, showWarnings = FALSE); f <- file.path(CENSUS_DIR, "datasets.csv")
  d <- do.call(rbind, lapply(if (identical(part, "B")) part_B() else part_A(), describe))
  if (file.exists(f)) { old <- read.csv(f, stringsAsFactors = FALSE); d <- rbind(old[!old$set %in% d$set, names(d)], d) }
  write.csv(d, f, row.names = FALSE); print(d[, c("set", "n", "p", "included", "reason")])
}
