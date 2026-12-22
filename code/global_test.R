## global_test.R -- the global test of Goeman and le Cessie as a goodness-of-fit test of fitted binary logistic models
## (Bioconductor package globaltest; Solari, le Cessie and Goeman 2012), on stored data sets.
## Usage: Rscript global_test.R <pool folder with d*.bin> <output folder> [workers=2] [every=1] [lib=<library>] [limit=60]
## Three tests with the package's defaults: p_gtps (P-splines, one smooth function per numeric covariate), p_gtks
## (kernel smoothing over all covariates), p_gtli (all products of two covariates). Asymptotic p-values of the package.
## The outcome is passed as TRUE/FALSE: with a 0/1 outcome the package takes the linear model as its default, and gtKS
## does not hand its argument model on to the test.
## A test that needs more than limit seconds on a set is stopped and recorded as missing (see the column note).
## Writes one csv per 100 sets (kept on a restart). NA = the test does not apply (no numeric covariate, one covariate).
args <- commandArgs(TRUE); kv <- grepl("=", args)
A <- strsplit(args[kv], "=", fixed = TRUE); A <- setNames(vapply(A, `[`, "", 2), vapply(A, `[`, "", 1))
opt <- function(k, def) if (k %in% names(A)) A[[k]] else def
pool <- args[!kv][1]; out <- args[!kv][2]; dir.create(out, recursive = TRUE, showWarnings = FALSE)
limit <- as.numeric(opt("limit", "60")); lib <- opt("lib", ""); every <- as.integer(opt("every", "1"))

read_binary_set <- function(f) {
  con <- file(f, "rb"); on.exit(close(con))
  h <- readBin(con, "integer", 10, size = 4, endian = "little")
  if (h[1] != 20261211L) stop("bad magic in ", f)
  if (h[8] != 0L || h[4] != 2L) return(NULL)                    # no fit, or an ordinal set
  readBin(con, "double", h[9], size = 8, endian = "little")
  X <- matrix(readBin(con, "double", h[3] * h[5], size = 8, endian = "little"), h[3])
  list(X = X, y = readBin(con, "integer", h[3], size = 1) - 1L)
}
three_tests <- function(f) {
  d <- read_binary_set(f); if (is.null(d)) return(NULL)
  colnames(d$X) <- paste0("x", seq_len(ncol(d$X)))
  dat <<- data.frame(d$X, y = d$y == 1)                             # the package evaluates the model's call again
  fit <<- suppressWarnings(glm(y ~ ., binomial, data = dat))
  num <- colnames(d$X)[apply(d$X, 2, function(v) length(unique(v)) > 2)]; msg <- character(0)
  run <- function(expr) { t0 <- proc.time()[[3]]
    setTimeLimit(elapsed = limit, transient = TRUE); on.exit(setTimeLimit())
    p <- tryCatch(as.numeric(p.value(suppressWarnings(expr)))[1], error = function(e) { msg <<- c(msg, conditionMessage(e)); NA_real_ })
    c(p, proc.time()[[3]] - t0) }
  ps <- if (length(num)) run(gtPS(fit, covs = num)) else c(NA, 0)
  ks <- run(gtKS(fit)); li <- if (ncol(d$X) > 1) run(gtLI(fit)) else c(NA, 0)
  data.frame(file = basename(f), p_gtps = ps[1], p_gtks = ks[1], p_gtli = li[1], t_gtps = ps[2], t_gtks = ks[2], t_gtli = li[2],
             note = paste(unique(substr(gsub("[,\"\n]", " ", msg), 1, 80)), collapse = " | "))
}
files <- sort(list.files(pool, "^d[0-9]+\\.bin$", full.names = TRUE)); files <- files[seq(1, length(files), by = every)]
chunks <- split(files, (seq_along(files) - 1) %/% 100)
todo <- chunks[!file.exists(file.path(out, sprintf("gt_%05d_%d.csv", as.integer(names(chunks)), every)))]
cat(length(files), "files,", length(todo), "of", length(chunks), "chunks to do\n")
cl <- parallel::makeCluster(as.integer(opt("workers", "2")))
parallel::clusterExport(cl, c("read_binary_set", "three_tests", "lib", "out", "every", "limit"))
invisible(parallel::clusterEvalQ(cl, { .libPaths(c(lib, .libPaths())); suppressMessages(library(globaltest)); NULL }))
st <- parallel::parLapplyLB(cl, names(todo), function(k, ch) {
  r <- do.call(rbind, lapply(ch[[k]], three_tests)); f <- file.path(out, sprintf("gt_%05d_%d.csv", as.integer(k), every))
  if (is.null(r)) r <- data.frame(file = character(0), p_gtps = numeric(0), p_gtks = numeric(0), p_gtli = numeric(0))
  write.csv(r, paste0(f, ".part"), row.names = FALSE); file.rename(paste0(f, ".part"), f); nrow(r) }, ch = todo, chunk.size = 1)
parallel::stopCluster(cl)
cat("binary sets tested:", sum(unlist(st)), "\n")
