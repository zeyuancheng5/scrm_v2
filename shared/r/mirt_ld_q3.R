#!/usr/bin/env Rscript
# Fit mirt model and write local-dependence diagnostics (Q3 + LD).
#
# Args:
#   1: response_csv
#   2: itemtype  (nominal | gpcm)
#   3: out_prefix
#
# Writes:
#   {prefix}_fit.csv
#   {prefix}_Q3.csv          — full Q3 matrix
#   {prefix}_Q3_pairs.csv    — upper-triangle pairs
#   {prefix}_Q3_summary.csv
#   {prefix}_LD.csv          — Chen-Thissen LD (signed Cramer's V upper)
#   {prefix}_LD_pairs.csv
#   {prefix}_LD_summary.csv

suppressPackageStartupMessages(library(mirt))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3L) {
  stop("Usage: Rscript mirt_ld_q3.R <response.csv> <itemtype> <out_prefix>")
}
resp_path <- args[[1]]
itemtype <- args[[2]]
out_prefix <- args[[3]]

X <- as.data.frame(read.csv(resp_path, check.names = FALSE))
for (j in seq_along(X)) X[[j]] <- as.integer(X[[j]])
keep <- vapply(X, function(x) length(unique(x[!is.na(x)])) > 1L, logical(1))
if (!all(keep)) {
  message("Dropping constant items: ", paste(which(!keep), collapse = ","))
  X <- X[, keep, drop = FALSE]
}
if (ncol(X) < 2L) stop("Need >=2 items for LD/Q3")

mod <- mirt(
  data = X,
  model = 1,
  itemtype = itemtype,
  SE = FALSE,
  verbose = FALSE,
  technical = list(NCYCLES = 2000)
)

ll <- as.numeric(extract.mirt(mod, "logLik"))
fit <- data.frame(
  itemtype = itemtype,
  LogLik = ll,
  AIC = as.numeric(extract.mirt(mod, "AIC")),
  BIC = as.numeric(extract.mirt(mod, "BIC")),
  param_count = tryCatch(as.integer(extract.mirt(mod, "nest")), error = function(e) NA_integer_),
  P = nrow(X),
  N_items = ncol(X),
  converged = isTRUE(extract.mirt(mod, "converged")),
  stringsAsFactors = FALSE
)
write.csv(fit, paste0(out_prefix, "_fit.csv"), row.names = FALSE)

# ---- helpers ----
pair_table <- function(M, ids) {
  n <- nrow(M)
  rows <- list()
  k <- 1L
  for (i in seq_len(n - 1L)) {
    for (j in (i + 1L):n) {
      rows[[k]] <- data.frame(
        item_i = ids[i],
        item_j = ids[j],
        value = as.numeric(M[i, j]),
        stringsAsFactors = FALSE
      )
      k <- k + 1L
    }
  }
  do.call(rbind, rows)
}

summarize_vals <- function(vals, thresh = 0.2) {
  vals <- vals[is.finite(vals)]
  data.frame(
    n_pairs = length(vals),
    mean = mean(vals),
    median = median(vals),
    min = min(vals),
    max = max(vals),
    max_abs = max(abs(vals)),
    n_abs_ge_0.2 = sum(abs(vals) >= 0.2),
    n_abs_ge_0.3 = sum(abs(vals) >= 0.3),
    mean_adj_max_abs = max(abs(vals - mean(vals))),
    n_star_abs_ge_0.2 = sum(abs(vals - mean(vals)) >= 0.2),
    stringsAsFactors = FALSE
  )
}

ids <- colnames(X)

# ---- Q3 ----
Theta <- fscores(mod, method = "EAP", full.scores = TRUE, rotate = "none")
if (is.matrix(Theta) || is.data.frame(Theta)) {
  # keep latent columns only if multiple
  cn <- colnames(Theta)
  if (!is.null(cn) && any(grepl("^F|^Theta|^theta", cn, ignore.case = TRUE))) {
    keep_th <- grepl("^F|^Theta|^theta", cn, ignore.case = TRUE)
    Theta <- as.matrix(Theta[, keep_th, drop = FALSE])
  } else {
    Theta <- as.matrix(Theta)
  }
} else {
  Theta <- matrix(as.numeric(Theta), ncol = 1L)
}

Q <- tryCatch(
  residuals(mod, type = "Q3", Theta = Theta, verbose = FALSE),
  error = function(e) {
    message("Q3 failed: ", conditionMessage(e))
    NULL
  }
)
if (!is.null(Q)) {
  Qm <- as.matrix(Q)
  # drop diag for summary
  iu <- upper.tri(Qm, diag = FALSE)
  qs <- summarize_vals(Qm[iu])
  qs$stat <- "Q3"
  write.csv(Qm, paste0(out_prefix, "_Q3.csv"))
  pq <- pair_table(Qm, ids)
  names(pq)[3] <- "Q3"
  pq$Q3_star <- pq$Q3 - mean(pq$Q3, na.rm = TRUE)
  write.csv(pq, paste0(out_prefix, "_Q3_pairs.csv"), row.names = FALSE)
  write.csv(qs, paste0(out_prefix, "_Q3_summary.csv"), row.names = FALSE)
  message("Q3 max|Q3|=", round(qs$max_abs, 3), " n>=0.2=", qs$n_abs_ge_0.2)
}

# ---- Chen-Thissen LD ----
LD <- tryCatch(
  residuals(mod, type = "LD", verbose = FALSE),
  error = function(e) {
    message("LD failed: ", conditionMessage(e))
    NULL
  }
)
if (!is.null(LD)) {
  Lm <- as.matrix(LD)
  # mirt stores standardized residual (signed Cramer's V) in upper triangle
  iu <- upper.tri(Lm, diag = FALSE)
  ls <- summarize_vals(Lm[iu])
  ls$stat <- "LD"
  write.csv(Lm, paste0(out_prefix, "_LD.csv"))
  pl <- pair_table(Lm, ids)
  names(pl)[3] <- "LD"
  write.csv(pl, paste0(out_prefix, "_LD_pairs.csv"), row.names = FALSE)
  write.csv(ls, paste0(out_prefix, "_LD_summary.csv"), row.names = FALSE)
  message("LD max|LD|=", round(ls$max_abs, 3), " n>=0.2=", ls$n_abs_ge_0.2)
}

message("OK ", out_prefix)
