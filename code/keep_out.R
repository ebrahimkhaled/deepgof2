# keep_out.R -- what the collection of real covariates (collection.R) must not contain.
#
# Usage: Rscript keep_out.R <sets.rds of simulate_textbook.R> <out.rds>
# The file holds the raw numeric columns (15 or more values) of the data sets on which the tests are evaluated (the 26
# sets prepared by simulate_textbook.R) and name patterns for them, their relatives and the data sets of the real-outcome study.
a <- commandArgs(TRUE); S <- readRDS(a[1])
sets <- lapply(S, function(s) list(name = s$name, N = s$N, cols = {
  k <- which(apply(s$raw, 2, function(v) all(is.finite(v)) && length(unique(v)) >= 15))
  lapply(k, function(j) s$raw[, j]) }))
sets <- Filter(function(s) length(s$cols) > 0, unname(sets))
patterns <- c("glow", "burn", "chdage", "lowbwt", "birthwt", "bwt", "nhanes", "pima", "diabet", "breast", "biopsy", "wbca", "wisconsin",
  "append", "haberman", "heart", "cleve", "hungarian", "horse", "colic", "boxing", "german", "credit_approval", "phoneme", "profb",
  "wvs", "womenlf", "housing", "retinop", "beps", "knee", "saheart", "south_african",
  # data sets of the real-outcome study
  "cowles", "^wells", "wells$", "framing", "mroz", "psid1976", "beetle", "bliss", "pneumo", "chd")
saveRDS(list(sets = sets, names = unique(gsub("[^a-z]", "", tolower(names(S)))), patterns = patterns), a[2])
cat(length(sets), "data sets with numeric columns,", sum(lengths(lapply(sets, `[[`, "cols"))), "columns,", length(patterns), "patterns\n")
