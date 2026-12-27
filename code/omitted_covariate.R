# omitted_covariate.R -- a covariate that matters is not in the model.
#
#   A goodness-of-fit test asks about the probabilities given the covariates of the model. If a covariate w is left out, these are
#   averages over w, and the logistic form can hold nearly for them. Here w has coefficient 1 per standard deviation and is
#     free     independent of the covariates in the model
#     line     correlated with the first one (0.7)
#     square   correlated with the square of the first one (0.7)
#   The model has four covariates (two normal, one lognormal, one binary) and n = 400; two or four categories.
#
# Usage: Rscript omitted_covariate.R out=<folder> part=<1..parts> [parts=3] [sets=2000] [lib=<library with deepgof>]
#        Rscript omitted_covariate.R report out=<folder>
# One seed for each data set, one row for each data set; a finished file is skipped. Columns: p_test, the p-value of the test for the
# model without w (199 draws), and p_w, the likelihood-ratio test of w.

args <- commandArgs(TRUE); kv <- strsplit(args[grepl("=", args)], "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1))
opt <- function(k, def) if (k %in% names(A)) A[[k]] else def
out <- opt("out", "leftout"); dir.create(out, recursive = TRUE, showWarnings = FALSE)

one_set <- function(kind, K, r) {
  set.seed(1000000L * match(kind, c("free", "line", "square")) + 100000L * K + r, "Mersenne-Twister", "Inversion", "Rejection"); n <- 400
  X <- cbind(x1 = rnorm(n), x2 = rnorm(n), x3 = rlnorm(n, 0, .5), x4 = rbinom(n, 1, .5)); e <- rnorm(n)
  w <- switch(kind, free = e, line = .7 * X[, 1] + sqrt(.51) * e, square = .7 * (X[, 1]^2 - 1) / sqrt(2) + sqrt(.51) * e)
  eta <- .7 * X[, 1] - .5 * X[, 2] + .8 * (X[, 3] - exp(.125)) + .5 * (X[, 4] - .5) + w
  z <- eta + rlogis(n); y <- if (K == 2) as.integer(z > 0) else factor(cut(z, c(-Inf, -1.6, 0, 1.6, Inf), labels = FALSE), levels = 1:4, ordered = TRUE); D <- data.frame(y = y, X, w = w)
  t <- suppressWarnings(deepgof::deepgof(y ~ x1 + x2 + x3 + x4, data = D, nsim = 199, seed = r, quiet = TRUE))
  f <- function(v) if (K == 2) logLik(glm(v, family = binomial, data = D)) else logLik(MASS::polr(v, data = D))
  l <- 2 * as.numeric(f(y ~ x1 + x2 + x3 + x4 + w) - f(y ~ x1 + x2 + x3 + x4))
  data.frame(kind = kind, K = K, r = r, smallest = min(table(y)), p_test = t$p.value, p_w = pchisq(l, 1, lower.tail = FALSE))
}

if ("report" %in% args) {
  d <- do.call(rbind, lapply(list.files(out, "^part.*csv$", full.names = TRUE), read.csv)); stopifnot(!anyDuplicated(d[, c("kind", "K", "r")]))
  g <- do.call(rbind, lapply(split(d, list(d$K, d$kind)), function(q) data.frame(K = q$K[1], kind = q$kind[1], sets = nrow(q), rate = mean(q$p_test <= .05), se = sqrt(mean(q$p_test <= .05) * mean(q$p_test > .05) / nrow(q)), rate_w = mean(q$p_w <= .05), smallest = min(q$smallest))))
  rownames(g) <- NULL; print(g, digits = 4); write.csv(g, file.path(out, "leftout.csv"), row.names = FALSE); quit("no")
}
invisible(loadNamespace("deepgof", lib.loc = opt("lib", .libPaths()[1]))); invisible(try(tools::psnice(value = 15), silent = TRUE))
part <- as.integer(opt("part", "1")); parts <- as.integer(opt("parts", "3")); sets <- as.integer(opt("sets", "2000")); f <- file.path(out, sprintf("part%d_of_%d.csv", part, parts)); t0 <- proc.time()[[3]]
done <- if (file.exists(f)) nrow(read.csv(f)) else 0L
todo <- expand.grid(kind = c("free", "line", "square"), K = c(2L, 4L), r = seq_len(sets), stringsAsFactors = FALSE); todo <- todo[(todo$r - 1L) %% parts + 1L == part, ]
if (done < nrow(todo)) for (b in split(seq(done + 1L, nrow(todo)), (seq(done + 1L, nrow(todo)) - 1L) %/% 60L)) {
  q <- do.call(rbind, lapply(b, function(k) one_set(todo$kind[k], todo$K[k], todo$r[k]))); write.table(q, f, sep = ",", row.names = FALSE, col.names = !file.exists(f), append = file.exists(f))
}
cat("part", part, "of", parts, "finished,", nrow(todo), "data sets,", round(proc.time()[[3]] - t0), "seconds\n")
