#!/usr/bin/env Rscript
# Fit mirt nested logit (Suh & Bolt 2/3/4PLNRM) or dichotomous 2PL on SA MC.
#
# Args:
#   1: response_csv   (integer categories 1..K, or 0/1 for 2PL)
#   2: itemtype       (2PLNRM | 3PLNRM | 4PLNRM | 2PL)
#   3: out_prefix
#   4: key_csv        (optional; required for *PLNRM; columns item,key)
#
# Writes: {prefix}_eap.csv, {prefix}_fit.csv

suppressPackageStartupMessages(library(mirt))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3L) {
  stop("Usage: Rscript fit_nestedlogit_once.R <resp.csv> <itemtype> <out_prefix> [key.csv]")
}
resp_path <- args[[1]]
itemtype <- args[[2]]
out_prefix <- args[[3]]
key_path <- if (length(args) >= 4L) args[[4]] else NULL

X <- as.data.frame(read.csv(resp_path, check.names = FALSE))
for (j in seq_along(X)) X[[j]] <- as.integer(X[[j]])

keep <- vapply(X, function(x) length(unique(x[!is.na(x)])) > 1L, logical(1))
if (!all(keep)) {
  message("Dropping constant items: ", paste(which(!keep), collapse = ","))
  X <- X[, keep, drop = FALSE]
}
if (ncol(X) < 1L) stop("No usable items")

key <- NULL
needs_key <- grepl("PLNRM$", itemtype) || grepl("^nested", itemtype)
if (needs_key) {
  if (is.null(key_path)) stop("*PLNRM itemtype requires key.csv")
  key_df <- read.csv(key_path, stringsAsFactors = FALSE)
  # align key to (possibly dropped) columns
  if (!all(c("item", "key") %in% names(key_df))) {
    stop("key.csv must have columns: item, key")
  }
  rownames(key_df) <- key_df$item
  miss <- setdiff(names(X), rownames(key_df))
  if (length(miss)) stop("key missing for: ", paste(miss, collapse = ","))
  key <- as.integer(key_df[names(X), "key"])
}

t0 <- proc.time()[["elapsed"]]
mod <- mirt(
  data = X,
  model = 1,
  itemtype = itemtype,
  key = key,
  SE = FALSE,
  verbose = TRUE,
  technical = list(NCYCLES = 2000)
)
elapsed <- proc.time()[["elapsed"]] - t0

ll <- as.numeric(extract.mirt(mod, "logLik"))
aic <- as.numeric(extract.mirt(mod, "AIC"))
bic <- as.numeric(extract.mirt(mod, "BIC"))
nest <- tryCatch(as.integer(extract.mirt(mod, "nest")), error = function(e) NA_integer_)

fs <- fscores(mod, method = "EAP", full.scores = TRUE, full.scores.SE = TRUE)
eap <- as.numeric(fs[, 1])
eap_se <- if (ncol(fs) >= 2L) as.numeric(fs[, 2]) else rep(NA_real_, length(eap))

fit <- data.frame(
  itemtype = itemtype,
  LogLik = ll,
  AIC = aic,
  BIC = bic,
  CAIC = -2 * ll + nest * (log(nrow(X)) + 1),
  param_count = nest,
  runtime_sec = elapsed,
  P = nrow(X),
  N_items = ncol(X),
  converged = isTRUE(extract.mirt(mod, "converged")),
  stringsAsFactors = FALSE
)

write.csv(
  data.frame(eap = eap, eap_se = eap_se),
  paste0(out_prefix, "_eap.csv"),
  row.names = FALSE
)
write.csv(fit, paste0(out_prefix, "_fit.csv"), row.names = FALSE)
message(
  "OK ", out_prefix,
  " LL=", round(ll, 2),
  " nest=", nest,
  " converged=", fit$converged
)
