# penalized_fit.R -- type I error rate of the test with the penalized fit of the R package deepgof, on data sets without misfit whose
# maximum likelihood fit fails (Online Appendix 1, section on the fit).
#
# Usage: Rscript penalized_fit.R <bin|ord> <out.csv> [want=450] [minutes=60] [worker=1] [workers=1]
#   bin   covariates and sizes of all binary cells of the textbook pool; six of its data sets gave fits that failed
#   ord   lowbwt_bwt4 and Womenlf_partic with 100 rows
#   want  stop after this many data sets without a fit
# Needs the settings of simulate_textbook.R (GOF_CODE, GOF_RES, TEXTBOOK_DATA, TEXTBOOK_RES) and its file sets.rds. The responses are drawn
# from the main-effects model fitted to the real responses. Each row of the output is a data set without a maximum likelihood fit:
# p_draws is the p-value with 199 draws, p_leverage the one with the leverage factor.
args <- commandArgs(TRUE); kv <- grepl("=", args); A <- strsplit(args[kv], "=", fixed = TRUE); A <- setNames(vapply(A, `[`, "", 2), vapply(A, `[`, "", 1))
opt <- function(k, d) as.numeric(if (k %in% names(A)) A[[k]] else d)
kind <- args[!kv][1]; out <- args[!kv][2]; want <- opt("want", 450); minutes <- opt("minutes", 60); worker <- opt("worker", 1); workers <- opt("workers", 1)
CODE_P <- Sys.getenv("GOF_CODE"); DATA_P <- Sys.getenv("TEXTBOOK_DATA"); if (!nzchar(CODE_P) || !nzchar(DATA_P)) stop("set GOF_CODE, GOF_RES, TEXTBOOK_DATA and TEXTBOOK_RES")
commandArgs <- function(...) c("po", "1", "1")            # the generator is loaded for its functions only
suppressMessages({ library(deepgof); sys.source(file.path(CODE_P, "simulate_textbook.R"), envir = globalenv()) })
SETS <- readRDS(file.path(DATA_P, "sets.rds")); if (is.null(names(SETS))) names(SETS) <- vapply(SETS, `[[`, "", "name")
make <- function(S, n, seed) {
  RNGkind("Mersenne-Twister"); set.seed(seed); idx <- draw_rows(S, n); sp <- draw_misfit(S, idx, "null", n, NULL)
  list(X = S$X[idx, , drop = FALSE], y = gen_plasmode(S, idx, sp)$y)
}
cells <- if (kind == "bin") do.call(rbind, lapply(Filter(function(S) S$fam == "bin" && S$reason == "", SETS), function(S) { n <- cells_of_set(S)$ns; if (length(n)) data.frame(set = S$name, n = n) })) else
  data.frame(set = c("lowbwt_bwt4", "Womenlf_partic"), n = 100)
if (kind == "bin") cells <- cells[order(cells$set, cells$n, method = "radix"), ]
t0 <- Sys.time(); got <- 0; made <- 0; pass <- 0
repeat {
  pass <- pass + 1
  for (c in which(seq_len(nrow(cells)) %% workers == worker - 1 | nrow(cells) < workers)) {
    S <- SETS[[cells$set[c]]]; n <- cells$n[c]; key <- (pass - 1) * nrow(cells) + c + worker * 1e6
    d <- tryCatch(make(S, n, 1.95e9 + key), error = function(e) NULL); if (is.null(d) || length(unique(d$y)) < S$K) next
    made <- made + 1; K <- S$K
    if (deepgof:::dg_fit(deepgof:::fit_basis(deepgof:::standardised(d$X)$Z)$B, as.integer(d$y), K)$status == 0) next
    data <- if (K == 2) data.frame(y = d$y - 1L, d$X) else data.frame(y = factor(d$y, levels = seq_len(K), ordered = TRUE), d$X)
    p <- function(lev) tryCatch(suppressWarnings(deepgof(y ~ ., data, nsim = 199, seed = key %% 1e6, penalised = TRUE, leverage = lev, quiet = TRUE))$p.value, error = function(e) NA)
    row <- data.frame(key = key, set = S$name, n = n, p = S$p, K = K, p_draws = p(FALSE), p_leverage = p(TRUE)); got <- got + 1
    write.table(row, out, sep = ",", row.names = FALSE, col.names = !file.exists(out), append = file.exists(out))
  }
  if (got >= want || as.numeric(difftime(Sys.time(), t0, units = "mins")) > minutes) break
}
cat("data sets made:", made, " without a maximum likelihood fit:", got, "\n")
