# simulate_hard.R -- data sets without misfit whose slopes are zero or small, with the observed fit and
# 199 refits.
#
# Usage: Rscript simulate_hard.R part=2|3 cond=a|b|c from=1 to=500 workers=5      (or ids=1,501,1001 in place of from, to)
# Paths: GOF_CODE (this folder), GOF_DATA (data root), GOF_RES (the generator's strength tables, which draw_spec reads).
#
# part 2 is the basic family (simulate_basic.R), part 3 the broad family (simulate_broad.R); neither file is changed. Set i has
# n = 100, 200, 400 or 800 for i in 1-500, 501-1000, 1001-1500, 1501-2000. Its spec is the family's own draw_spec,
# called until it gives a null spec with this n (and p >= 2 in condition c). Then the slopes change:
#   a  all zero
#   b  C_LOCAL * sqrt(100 / n) times the drawn slopes
#   c  the drawn slopes with one of them, chosen at random, set to zero
# Data, observed fit, refits and file layout are those of simulate_basic.R one_set with boot = 199 and no rivals; the refits
# come from a copy of draw_refits that also counts why each failed attempt failed (same draws).
# Seeds: dseed = 1.67e9 + 1e6 c + 1e5 part + i, c = 1, 2, 3 for a, b, c; RNGkind L'Ecuyer-CMRG reset, set.seed(dseed);
# then the spec draws, the zero slope of c, the data, the observed fit and the refits.
# Each set writes <GOF_DATA>/<cond>/p<part>/d<i>.csv (its side row) and then d<i>.bin; a set whose .bin exists is
# skipped, so a rerun resumes.

this_dir_k <- function() {
  a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]), winslash = "/")) else getwd()
}
CODE_K <- Sys.getenv("GOF_CODE"); if (!nzchar(CODE_K)) CODE_K <- this_dir_k()

C_LOCAL <- 0.25
COND <- c(a = 1, b = 2, c = 3)
WHY <- c("empty_category", "bad_start", "singular_info", "no_ascent", "divergent_coef", "no_convergence", "other")
SIDE <- c("file", "i", "dseed", "cond", "part", "n", "K", "p", "tries", "zero_col", "scale", "beta_min", "beta_max",
          "status", "fit_why", "fp_y", "fp_x", "fp_rng", "boot_missing", "boot_redraws", paste0("why_", WHY),
          "t_data_fit", "t_boot", "error")

dseed_k <- function(part, cond, i) 1.67e9 + 1e6 * COND[[cond]] + 1e5 * part + i
n_of <- function(i) c(100, 200, 400, 800)[(i - 1) %/% 500 + 1]

# the engine and the family's generator go to the global environment, as in the generator's own workers
load_family <- function(part) {
  Sys.setenv(GOF_CODE = CODE_K)
  source(file.path(CODE_K, "engine.R"))
  source(file.path(CODE_K, if (part == 3) "simulate_broad.R" else "simulate_basic.R"))
  TABS <<- load_tables(part)
  invisible(NULL)
}

k_spec <- function(part, cond, n, tabs) {
  tries <- 0L
  repeat {
    tries <- tries + 1L
    sp <- tryCatch(draw_spec(part, tabs), error = function(e) NULL)   # only a misfit placement can fail
    if (!is.null(sp) && sp$sub == 0 && sp$n == n && (cond != "c" || sp$p >= 2)) break
  }
  zero <- 0L; scale <- 1
  if (cond == "a") { sp$beta <- rep(0, sp$p); scale <- 0 }
  if (cond == "b") { scale <- C_LOCAL * sqrt(100 / n); sp$beta <- scale * sp$beta }
  if (cond == "c") { zero <- sample.int(sp$p, 1); sp$beta[zero] <- 0 }
  sp$tries <- tries; sp$zero <- zero; sp$scale <- scale
  sp
}

draw_refits_k <- function(fit0, X, K, B) {
  blocks <- vector("list", B); miss <- 0L; redraws <- 0L; t0 <- proc.time()[["elapsed"]]
  why <- setNames(integer(length(WHY)), WHY)
  for (b in seq_len(B)) {
    for (tr in 0:MAXREDRAW) {
      ys <- rcat(fit0$P); fb <- fit_cum(onehot(ys, K), X, start = fit0$psi)
      if (isTRUE(fb$ok)) break
      w <- if (!is.null(fb$why) && fb$why %in% WHY) fb$why else "other"
      why[[w]] <- why[[w]] + 1L
      if (tr < MAXREDRAW) redraws <- redraws + 1L
    }
    if (!isTRUE(fb$ok)) miss <- miss + 1L
    blocks[[b]] <- list(ok = isTRUE(fb$ok), ys = ys, psi = if (isTRUE(fb$ok)) fb$psi else rep(NaN, length(fit0$psi)))
  }
  list(blocks = blocks, miss = miss, redraws = redraws, t = proc.time()[["elapsed"]] - t0, why = why)
}

write_side <- function(dir, i, side) {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  row <- setNames(as.list(rep(NA, length(SIDE))), SIDE)
  row[names(side)] <- side
  f <- file.path(dir, sprintf("d%08d.csv", i))
  write.csv(as.data.frame(row, stringsAsFactors = FALSE), paste0(f, ".part"), row.names = FALSE, na = "")
  file.rename(paste0(f, ".part"), f)
}

one_set_k <- function(part, cond, i, tabs) {
  dir <- file.path(DATA, cond, paste0("p", part))
  f <- file.path(dir, sprintf("d%08d.bin", i)); if (file.exists(f)) return("skip")
  m <- setNames(rep(NaN, length(META)), META)
  ds <- dseed_k(part, cond, i); m[c("dseed", "part", "pool")] <- c(ds, part, 20 + COND[[cond]])
  side <- list(file = basename(f), i = i, dseed = sprintf("%.0f", ds), cond = cond, part = part, n = n_of(i))
  X <- NULL; y <- NULL; psi <- NULL; blocks <- list()
  tryCatch({
    RNGkind("L'Ecuyer-CMRG"); set.seed(ds)
    sp <- k_spec(part, cond, n_of(i), tabs); sm <- spec_meta(sp); m[names(sm)] <- sm
    t0 <- proc.time()[["elapsed"]]
    d <- gen_data(sp); y <- d$y; K <- sp$K; Y <- onehot(y, K); m[["nclamp"]] <- d$nclamp
    m[c("fp_y", "fp_x", "fp_rng")] <- c(sum(y * seq_along(y)), sum(d$X), .Random.seed[2])
    check_fp(m[["fp_y"]], m[["fp_x"]], ds, m[["fp_rng"]])
    fit0 <- fit_cum(Y, d$X)
    m[["fit_ok"]] <- as.numeric(isTRUE(fit0$ok)); m[["t_data_fit"]] <- proc.time()[["elapsed"]] - t0
    why <- setNames(integer(length(WHY)), WHY); kind <- 0L
    if (isTRUE(fit0$ok)) {
      X <- d$X; psi <- fit0$psi
      r <- draw_refits_k(fit0, X, K, B_EVAL); blocks <- r$blocks; why <- r$why; kind <- 1L
      m[c("boot_missing", "boot_redraws", "t_boot")] <- c(r$miss, r$redraws, r$t)
    }
    m[["boot_kind"]] <- kind
    b <- sp$beta[sp$perm]                                       # the slopes of the data columns
    side <- c(side, list(K = K, p = sp$p, tries = sp$tries, zero_col = if (sp$zero > 0) match(sp$zero, sp$perm) else 0L,
                         scale = sp$scale, beta_min = if (any(b != 0)) min(abs(b[b != 0])) else 0, beta_max = max(abs(b)),
                         status = if (isTRUE(fit0$ok)) "ok" else "fit_fail", fit_why = if (isTRUE(fit0$ok)) "" else fit0$why,
                         fp_y = sprintf("%.17g", m[["fp_y"]]), fp_x = sprintf("%.17g", m[["fp_x"]]),
                         fp_rng = sprintf("%.0f", m[["fp_rng"]]), boot_missing = m[["boot_missing"]],
                         boot_redraws = m[["boot_redraws"]], t_data_fit = m[["t_data_fit"]], t_boot = m[["t_boot"]]),
              as.list(setNames(why, paste0("why_", WHY))))
    write_side(dir, i, side)
    write_set(f, m, X, y, psi, blocks, kind)
    side$status
  }, error = function(e) {
    if (inherits(e, "fp_repeat")) {
      dir.create(dir, recursive = TRUE, showWarnings = FALSE)
      cat(conditionMessage(e), "\n", file = file.path(dir, "FINGERPRINT_FAIL.txt"), append = TRUE)
      stop(e)
    }
    write_side(dir, i, c(side, list(status = "error", error = conditionMessage(e))))
    m[["fit_ok"]] <- -1; write_set(f, m, NULL, NULL, NULL, list(), 0L, msg = conditionMessage(e)); "error"
  })
}

if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE)
  kv <- strsplit(args, "=", fixed = TRUE); A <- setNames(vapply(kv, `[`, "", 2), vapply(kv, `[`, "", 1))
  PART <- as.integer(A[["part"]]); CND <- A[["cond"]]; NW <- as.integer(A[["workers"]])
  IDS <- if ("ids" %in% names(A)) as.integer(strsplit(A[["ids"]], ",")[[1]]) else as.integer(A[["from"]]):as.integer(A[["to"]])
  if (!PART %in% 2:3 || !CND %in% names(COND) || min(IDS) < 1 || max(IDS) > 2000) stop("bad part, cond or sets")
  load_family(PART)
  if (!nzchar(DATA) || !nzchar(RES)) stop("set GOF_DATA and GOF_RES")
  library(parallel)
  cl <- makeCluster(NW)
  invisible(clusterCall(cl, function(code, part) {
    Sys.setenv(GOF_CODE = code); source(file.path(code, "simulate_hard.R")); load_family(part); NULL }, CODE_K, PART))
  t0 <- Sys.time()
  st <- parLapplyLB(cl, IDS, function(i, part, cond) one_set_k(part, cond, i, TABS), part = PART, cond = CND,
                    chunk.size = 1)
  stopCluster(cl)
  cat(sprintf("design %s part %d, %d sets from %d to %d:\n", CND, PART, length(IDS), min(IDS), max(IDS)))
  print(table(unlist(st))); print(Sys.time() - t0)
}
