# collection.R -- the collection of public data sets that gives the real covariates (simulate_real.R).
#
# Usage: Rscript collection.R <source folder> <keep-out file> <out folder> [workers]
#   source folder   holds Rdatasets/csv/<package>/<item>.csv and pmlb/<name>.tsv.gz (download_collections.sh downloads them)
#   keep-out file   KEEPOUT.rds (keep_out.R): the numeric columns and the names of the data sets that evaluate
#                   the tests; nothing that repeats them may enter the bank
# Writes <out>/bank.rds (list of data sets) and <out>/COLLECTION.csv (one line per data set read, with its fate).
#
# A data set enters the bank with every column that could serve as a covariate:
#   numeric with three or more values (type "num"), two-valued (type "bin"), text or factor with 3 to 8 levels
#   (type "fac"). Dropped: columns with more than 10% missing values, row numbers and identifiers (whole numbers that
#   only increase, or text with more than 8 values), constants. At most 4,000 rows are kept (drawn at random).
# A data set needs 100 rows, three usable columns and one numeric column. Simulated collections of PMLB (Friedman,
# Feynman, Strogatz, GAMETES, parity, XOR, ...) are left out.
# Copies of one data set under several names form a cluster: equal cleaned names, or one numeric column with 20 or more
# values that is the same up to order. Clusters are dealt at random to the groups train (80%), dev (10%), test (10%), so
# no data set of the development or test pools has a copy in training.
suppressPackageStartupMessages(library(parallel))
a <- commandArgs(TRUE); SRC <- a[1]; KEEP <- readRDS(a[2]); OUT <- a[3]; NW <- if (length(a) > 3) as.integer(a[4]) else 4L
MAXROW <- 4000L; NMIN <- 100L
SIMULATED <- paste0("^(fri_c|[0-9]+_fri_c|feynman|strogatz|gametes|parity|xor|threeof|mux|led|waveform|ring|twonorm|monk|corral|",
                    "flare$|clean|hill_valley|mfeat|agaricus|connect|krkopt|kr_vs|poker|sleep|kddcup|mnist|fars|adult_test|",
                    "dis_sim|friedman|sim|synth|twostage|anscombe|datasaurus|simpsons_paradox|sine)")

clean_name <- function(s) gsub("[^a-z]", "", tolower(sub("^[0-9]+_", "", s)))
key_of <- function(v) { v <- sort(v); paste(length(v), sum(signif(v, 6) * seq_along(v)), signif(v[1], 6), signif(v[length(v)], 6)) }
overlap <- function(x, y) {                              # share of the shorter column that the longer one contains
  tx <- table(signif(x, 6)); ty <- table(signif(y, 6)); k <- intersect(names(tx), names(ty))
  sum(pmin(tx[k], ty[k])) / min(length(x), length(y))
}

read_one <- function(f) {
  pk <- basename(dirname(f)); nm <- sub("\\.(csv|tsv\\.gz)$", "", basename(f)); src <- if (grepl("\\.gz$", f)) "PMLB" else pk
  fate <- function(why, N = NA, p = NA) list(row = data.frame(source = src, set = nm, N = N, vars = p, fate = why), set = NULL)
  tryCatch({
    if (grepl(SIMULATED, tolower(sub("^[0-9]+_", "", nm)))) return(fate("simulated"))
    d <- if (src == "PMLB") read.delim(gzfile(f)) else read.csv(f, stringsAsFactors = FALSE)
    if (src != "PMLB" && ncol(d) && names(d)[1] %in% c("rownames", "X", "")) d <- d[, -1, drop = FALSE]
    N0 <- nrow(d); if (N0 < NMIN) return(fate("fewer than 100 rows", N0))
    if (ncol(d) > 60) d <- d[, seq_len(60), drop = FALSE]
    set.seed(sum(utf8ToInt(paste(src, nm)) * seq_along(utf8ToInt(paste(src, nm)))) %% 1e6)
    if (N0 > MAXROW) d <- d[sort(sample.int(N0, MAXROW)), , drop = FALSE]
    vars <- list()
    for (v in names(d)) {
      u <- d[[v]]; if (is.logical(u)) u <- as.integer(u)
      if (is.character(u)) u[trimws(u) %in% c("", "NA", "?")] <- NA
      if (!(is.numeric(u) || is.character(u))) next
      if (mean(is.na(u)) > 0.10) next
      if (is.numeric(u)) {
        u[!is.finite(u)] <- NA; w <- u[!is.na(u)]; k <- length(unique(w)); whole <- all(w == round(w))
        if (k < 2) next
        if (whole && all(diff(w) >= 0) && k > 0.5 * length(w)) next                       # row number or identifier
        if (whole && k > 0.95 * length(w) && grepl("(^|_|\\.)(id|no|nr|num|code|case|subj)", tolower(v))) next
        vars[[v]] <- if (k == 2) list(type = "bin", x = as.numeric(u == max(w))) else
          list(type = "num", x = as.numeric(u), k = k, whole = whole)
      } else {
        u <- factor(u); k <- nlevels(u); if (k < 2 || k > 8) next
        vars[[v]] <- if (k == 2) list(type = "bin", x = as.numeric(u == levels(u)[2])) else
          list(type = "fac", x = as.integer(u), k = k)
      }
    }
    ty <- vapply(vars, `[[`, "", "type")
    if (length(vars) < 3 || !any(ty == "num")) return(fate("fewer than three usable columns or none numeric", N0, length(vars)))
    nc <- vapply(vars, function(z) sum(!is.na(z$x)), 1)
    list(row = data.frame(source = src, set = nm, N = N0, vars = length(vars), fate = "ok"),
         set = list(name = nm, source = src, N = nrow(d), N0 = N0, vars = vars))
  }, error = function(e) fate(paste("error:", substr(conditionMessage(e), 1, 60))))
}

files <- c(list.files(file.path(SRC, "Rdatasets", "csv"), "\\.csv$", recursive = TRUE, full.names = TRUE),
           list.files(file.path(SRC, "pmlb"), "\\.tsv\\.gz$", full.names = TRUE))
cat(length(files), "files\n")
L <- if (.Platform$OS.type == "unix") mclapply(files, read_one, mc.cores = NW) else lapply(files, read_one)
bad <- vapply(L, function(z) !is.list(z) || is.null(z$row), TRUE); if (any(bad)) cat(sum(bad), "files lost by a worker\n")
L <- L[!bad]; TAB <- do.call(rbind, lapply(L, `[[`, "row")); ok <- which(TAB$fate == "ok"); S <- lapply(L[ok], `[[`, "set")

## ---- nothing that repeats an evaluation data set: by name, by one column that is the same up to order, or by two
## columns whose pairs of values are (for 90% of the rows of the shorter set) those of two columns of the evaluation set
cont_cols <- function(s) lapply(Filter(function(v) v$type == "num" && v$k >= 15, s$vars), function(v) v$x)
repeats_keepout <- function(s) {
  if (clean_name(s$name) %in% KEEP$names || any(vapply(KEEP$patterns, function(p) grepl(p, tolower(s$name)), TRUE))) return("name")
  cc <- cont_cols(s); noNA <- lapply(cc, function(x) x[!is.na(x)]); kc <- vapply(noNA, key_of, "")
  for (k in KEEP$sets) {
    if (any(kc %in% vapply(k$cols, key_of, ""))) return(paste("a column of", k$name))
    if (length(k$cols) < 2 || length(cc) < 2) next
    H <- vapply(k$cols, function(y) vapply(noNA, function(x) length(x) >= 50 && overlap(x, y) >= 0.97, TRUE), logical(length(cc)))
    w <- which(matrix(H, length(cc)), arr.ind = TRUE)
    if (nrow(w) < 2) next
    for (i in seq_len(nrow(w) - 1)) for (j in (i + 1):nrow(w)) if (w[i, 1] != w[j, 1] && w[i, 2] != w[j, 2]) {
      px <- paste(signif(cc[[w[i, 1]]], 6), signif(cc[[w[j, 1]]], 6)); px <- px[!is.na(cc[[w[i, 1]]]) & !is.na(cc[[w[j, 1]]])]
      tx <- table(px); ty <- table(paste(signif(k$cols[[w[i, 2]]], 6), signif(k$cols[[w[j, 2]]], 6))); m <- intersect(names(tx), names(ty))
      if (sum(pmin(tx[m], ty[m])) >= 0.9 * min(sum(tx), sum(ty))) return(paste("two columns of", k$name))
    }
  }
  ""
}
rk <- if (.Platform$OS.type == "unix") unlist(mclapply(S, repeats_keepout, mc.cores = NW)) else vapply(S, repeats_keepout, "")
TAB$fate[ok[rk != ""]] <- paste("evaluation data set:", rk[rk != ""])
S <- S[rk == ""]; ok <- ok[rk == ""]

## ---- clusters of copies, then the three groups
id <- seq_along(S); root <- function(i) { while (id[i] != i) i <- id[i]; i }
join <- function(keys) { for (g in split(seq_along(keys), keys)) if (length(g) > 1) { r <- min(vapply(g, root, 1)); for (j in g) id[root(j)] <<- r } }
join(vapply(S, function(s) clean_name(s$name), ""))
ck <- lapply(seq_along(S), function(i) {
  cc <- Filter(function(x) length(unique(x)) >= 20, lapply(cont_cols(S[[i]]), function(x) x[!is.na(x)]))
  if (length(cc)) data.frame(i = i, key = vapply(cc, key_of, "")) })
ck <- do.call(rbind, ck)
for (g in split(ck$i, ck$key)) if (length(unique(g)) > 1) { r <- min(vapply(g, root, 1)); for (j in unique(g)) id[root(j)] <- r }
cl <- vapply(seq_along(S), root, 1)
set.seed(20261216); u <- sample(unique(cl)); m <- length(u)
grp <- setNames(rep("train", m), u); grp[seq_len(round(0.1 * m))] <- "test"; grp[round(0.1 * m) + seq_len(round(0.1 * m))] <- "dev"
for (i in seq_along(S)) { S[[i]]$cluster <- cl[i]; S[[i]]$group <- grp[[as.character(cl[i])]] }
TAB$cluster <- NA; TAB$group <- ""; TAB$cluster[ok] <- cl; TAB$group[ok] <- vapply(S, `[[`, "", "group")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
saveRDS(S, file.path(OUT, "bank.rds")); write.csv(TAB, file.path(OUT, "COLLECTION.csv"), row.names = FALSE)
cat(length(S), "data sets in", m, "clusters\n"); print(table(TAB$group[ok], TAB$source[ok] == "PMLB"))
print(head(sort(table(sub(":.*", "", TAB$fate)), decreasing = TRUE), 12))
cat("rows:", quantile(vapply(S, `[[`, 1, "N"), c(0, .25, .5, .75, 1)), " columns:", quantile(lengths(lapply(S, `[[`, "vars")), c(0, .25, .5, .75, 1)), "\n")
