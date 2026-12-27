## examples.R -- the two examples of the paper, run with the R package deepgof, and the figure of the second one.
## Usage: Rscript examples.R <folder of the paper> [leverage=FALSE] [lib=<library with deepgof>]
## Writes figures/burn.pdf and tables/numbers_bf_example.tex.
args <- commandArgs(TRUE); kv <- grepl("=", args); A <- strsplit(args[kv], "=", fixed = TRUE); A <- setNames(vapply(A, `[`, "", 2), vapply(A, `[`, "", 1))
opt <- function(k, d) if (k %in% names(A)) A[[k]] else d
tex <- args[!kv][1]; lev <- as.logical(opt("leverage", "FALSE")); .libPaths(c(strsplit(opt("lib", ""), ";")[[1]], .libPaths()))
suppressPackageStartupMessages({ library(deepgof); library(MASS) })
NSIM <- 9999; M <- list(); f3 <- function(v) formatC(v, digits = 3, format = "f"); pv <- function(v) ifelse(v < .001, "p < 0.001", paste("p =", f3(v))); f2 <- function(v) sub("-", "$-$", formatC(unname(v), digits = 2, format = "f"))
test <- function(f, ...) deepgof(f, seed = 1, nsim = NSIM, leverage = lev, ...)
at <- function(g, nm) g$places[g$places$place == nm, ]

## 1. work of married women in Canada
W <- carData::Womenlf; W$partic <- factor(W$partic, levels = c("not.work", "parttime", "fulltime"), ordered = TRUE)
f <- polr(partic ~ hincome + children + region, data = W, Hess = TRUE); g <- test(f); k <- at(g, "childrenpresent"); stopifnot(g$places$place[which.max(g$places$share)] == "childrenpresent")
W$works <- W$partic != "not.work"; W$full <- W$partic == "fulltime"; V <- W[W$works, ]
b1 <- glm(works ~ hincome + children + region, binomial, W); b2 <- glm(full ~ hincome + children + region, binomial, W); b3 <- glm(full ~ hincome + children + region, binomial, V)
M <- c(M, ExWomenP = pv(g$p.value), ExWomenShare = round(100 * k$share), ExWomenPlaceP = pv(k$p.value), ExWomenPlaceAdj = f3(k$p.adjusted), ExWomenSlope = f2(coef(f)["childrenpresent"]), ExWomenSlopeAny = f2(coef(b1)["childrenpresent"]),
       ExWomenSlopeFull = f2(coef(b2)["childrenpresent"]), ExWomenAnyP = pv(test(b1)$p.value), ExWomenGivenP = pv(test(b3)$p.value), ExWomenGivenN = nrow(V), ExWomenPlaces = sum(!is.na(g$places$p.value)))

if (!is.null(g$fixed)) M <- c(M, ExWomenFixedShare = round(100 * g$fixed$share))                     # version with fixed places
w <- at(g, "whole row"); M <- c(M, ExWomenRowAdj = f3(w$p.adjusted), ExWomenRowShare = round(100 * w$share), ExWomenSignificant = sum(g$places$p.adjusted <= .05, na.rm = TRUE))
pr <- vapply(levels(W$region), function(l) test(polr(partic ~ hincome + children + relevel(region, ref = l), data = W, Hess = TRUE))$p.value, 0)
M <- c(M, ExWomenRefMin = f3(min(pr)), ExWomenRefMax = f3(max(pr))); print(pr)

## 2. death after burn injury
B <- aplore3::burn1000; B$dead <- B$death == "Dead"
s0 <- glm(dead ~ age + tbsa + race + inh_inj, binomial, B); s1 <- glm(dead ~ I(age^2) + sqrt(tbsa) + race + inh_inj, binomial, B); g <- test(s0); h <- test(s1)
top <- g$places[order(-g$places$share), ]; i <- at(g, "inh_injYes"); t <- at(g, "tbsa"); a <- at(g, "age")
M <- c(M, ExBurnN = format(nrow(B), big.mark = "{,}"), ExBurnP = pv(g$p.value), ExBurnCorrectedP = pv(h$p.value), ExBurnShareInj = round(100 * i$share), ExBurnSharePair = round(100 * at(g, "age : inh_injYes")$share), ExBurnTbsaP = pv(t$p.value), ExBurnAgeP = pv(a$p.value), ExBurnShareTbsa = formatC(100 * t$share, digits = 1, format = "f"), ExBurnShareAge = formatC(100 * a$share, digits = 1, format = "f"), ExBurnTbsaAdj = f3(t$p.adjusted), ExBurnAgeAdj = f3(a$p.adjusted))
if (!is.null(g$fixed)) M <- c(M, ExBurnFixedShare = round(100 * g$fixed$share), ExBurnCorrectedFixedShare = round(100 * h$fixed$share))
w <- fitted(s0) * (1 - fitted(s0)); free <- function(v, x) residuals(lm(v ~ x, weights = w))          # without the straight line that the model can fit itself
curve_of <- function(nm, pub) { d <- as.data.frame(misfit_shape(g, nm)); d <- d[order(d$row), ]; x <- B[[nm]]; o <- order(x); list(x = x[o], est = free(d$estimate, x)[o], sd = d$sd[o], pub = free(pub, x)[o], w = w[o]) }
P <- list(tbsa = curve_of("tbsa", coef(s1)["sqrt(tbsa)"] * sqrt(B$tbsa)), age = curve_of("age", coef(s1)["I(age^2)"] * B$age^2))
for (nm in names(P)) { r <- cov.wt(cbind(P[[nm]]$est, P[[nm]]$pub), P[[nm]]$w, cor = TRUE)$cor[1, 2]; M[[paste0("ExBurnCor", c(tbsa = "Tbsa", age = "Age")[[nm]])]] <- f2(r) }
blue <- "#215E97"; orange <- "#BA5412"
pdf(file.path(tex, "figures", "burn.pdf"), width = 6.1, height = 2.5, pointsize = 9, family = "Times"); par(mfrow = c(1, 2), cex = 1, mar = c(3.4, 3.6, .6, .4), mgp = c(2.35, .6, 0), tcl = -.25, las = 1)
for (nm in names(P)) { q <- P[[nm]]; e <- loess.smooth(q$x, q$est, span = .35, evaluation = 200)
  plot(q$x, q$est, type = "n", xlab = c(tbsa = "Burn area (% of body surface)", age = "Age (years)")[[nm]], ylab = "Missing part (log odds)", ylim = range(q$est, q$pub), bty = "l")
  abline(h = 0, col = "grey75", lwd = .8); points(q$x, q$est, pch = 16, cex = .35, col = adjustcolor(blue, .25)); lines(e, col = blue, lwd = 1.8); lines(q$x, q$pub, col = orange, lwd = 1.8, lty = 2)
  if (nm == "age") legend("top", c("DeepGOF\u00ad2", "Published correction"), col = c(blue, orange), lty = 1:2, lwd = 1.8, bty = "n", cex = .9) }
invisible(dev.off())
writeLines(c("% written by code/examples.R", sprintf("\\newcommand{\\bf%s}{%s}", names(M), vapply(M, function(v) as.character(unname(v)), ""))), file.path(tex, "tables", "numbers_bf_example.tex"))
print(head(top[, c("place", "log_bf", "p.value", "p.adjusted", "share")], 6)); print(top[top$place %in% c("age", "tbsa"), c("place", "log_bf", "p.value", "p.adjusted", "share")])
