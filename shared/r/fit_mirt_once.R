#!/usr/bin/env Rscript
# Fit one mirt model (nominal / gpcm / 2PL) from a response CSV.
#
# Args:
#   1: response_csv
#   2: itemtype  (nominal | gpcm | 2PL)
#   3: out_prefix
#
# Writes:
#   {prefix}_eap.csv       — person EAP (kept for construct/role use)
#   {prefix}_fit.csv       — IC + convergence + information-SE summaries
#   {prefix}_testinfo.csv  — θ grid: testinfo, se_asymp = 1/sqrt(I)
#   {prefix}_coef.csv      — per-item nominal slopes/intercepts (nominal only)
#
# Person-level mean(EAP SE) is NOT used as the study SE metric.
# Study SE uses mirt::testinfo → asymptotic SE on a θ grid (same as ana/).

suppressPackageStartupMessages(library(mirt))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3L) {
  stop("Usage: Rscript fit_mirt_once.R <response.csv> <itemtype> <out_prefix> [ic_only]")
}
resp_path <- args[[1]]
itemtype <- args[[2]]
out_prefix <- args[[3]]
ic_only <- length(args) >= 4L && identical(args[[4]], "ic_only")

X <- as.data.frame(read.csv(resp_path, check.names = FALSE))
for (j in seq_along(X)) X[[j]] <- as.integer(X[[j]])

# drop constant columns (mirt fails)
keep <- vapply(X, function(x) length(unique(x[!is.na(x)])) > 1L, logical(1))
if (!all(keep)) {
  message("Dropping constant items: ", paste(which(!keep), collapse = ","))
  X <- X[, keep, drop = FALSE]
}
if (ncol(X) < 1L) stop("No usable items")

t0 <- proc.time()[["elapsed"]]
mod <- mirt(
  data = X,
  model = 1,
  itemtype = itemtype,
  SE = FALSE,
  verbose = FALSE,
  technical = list(NCYCLES = 2000)
)
elapsed <- proc.time()[["elapsed"]] - t0

ll <- as.numeric(extract.mirt(mod, "logLik"))
aic <- as.numeric(extract.mirt(mod, "AIC"))
bic <- as.numeric(extract.mirt(mod, "BIC"))
nest <- tryCatch(as.integer(extract.mirt(mod, "nest")), error = function(e) NA_integer_)
n_cat <- vapply(X, function(x) length(unique(x[!is.na(x)])), integer(1))

if (ic_only) {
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
    n_cat_mean = mean(n_cat),
    converged = isTRUE(extract.mirt(mod, "converged")),
    stringsAsFactors = FALSE
  )
  write.csv(fit, paste0(out_prefix, "_fit.csv"), row.names = FALSE)
  message("OK ", out_prefix, " LL=", round(ll, 2), " nest=", nest, " (ic_only)")
  quit(save = "no", status = 0)
}

# --- information SE on a θ grid (primary precision metric) ---
theta_grid <- seq(-4, 4, length.out = 61)
Theta <- matrix(theta_grid, ncol = 1)
ti <- as.numeric(testinfo(mod, Theta))
se_asymp <- 1 / sqrt(pmax(ti, 1e-12))
mid <- abs(theta_grid) <= 2
se_at_0 <- se_asymp[which.min(abs(theta_grid))]
mean_se_abs_le_2 <- mean(se_asymp[mid])
median_se_abs_le_2 <- median(se_asymp[mid])

# --- person EAP kept for construct analyses (not for SE summary) ---
fs <- fscores(mod, method = "EAP", full.scores = TRUE, full.scores.SE = TRUE)
eap <- as.numeric(fs[, 1])
eap_se <- if (ncol(fs) >= 2L) as.numeric(fs[, 2]) else rep(NA_real_, length(eap))

ll <- as.numeric(extract.mirt(mod, "logLik"))
aic <- as.numeric(extract.mirt(mod, "AIC"))
bic <- as.numeric(extract.mirt(mod, "BIC"))
nest <- tryCatch(as.integer(extract.mirt(mod, "nest")), error = function(e) NA_integer_)
n_cat <- vapply(X, function(x) length(unique(x[!is.na(x)])), integer(1))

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
  n_cat_mean = mean(n_cat),
  converged = isTRUE(extract.mirt(mod, "converged")),
  se_at_0 = se_at_0,
  mean_se_abs_le_2 = mean_se_abs_le_2,
  median_se_abs_le_2 = median_se_abs_le_2,
  stringsAsFactors = FALSE
)

write.csv(
  data.frame(eap = eap, eap_se = eap_se),
  paste0(out_prefix, "_eap.csv"),
  row.names = FALSE
)
write.csv(
  data.frame(theta = theta_grid, testinfo = ti, se_asymp = se_asymp),
  paste0(out_prefix, "_testinfo.csv"),
  row.names = FALSE
)
write.csv(fit, paste0(out_prefix, "_fit.csv"), row.names = FALSE)

if (identical(itemtype, "nominal")) {
  cf_items <- coef(mod, simplify = TRUE)$items
  coef_rows <- list()
  for (i in seq_len(ncol(X))) {
    row <- cf_items[i, , drop = FALSE]
    ak <- as.numeric(row[grep("^ak", colnames(row))])
    d <- as.numeric(row[grep("^d[0-9]+$", colnames(row))])
    ak <- ak[!is.na(ak)]
    d <- d[!is.na(d)]
    if (length(ak) != length(d)) {
      stop("nominal coef length mismatch on item ", i)
    }
    for (k in seq_along(ak)) {
      coef_rows[[length(coef_rows) + 1L]] <- data.frame(
        item = i,
        cat = k - 1L,
        ak = ak[k],
        d = d[k],
        stringsAsFactors = FALSE
      )
    }
  }
  if (length(coef_rows)) {
    write.csv(do.call(rbind, coef_rows), paste0(out_prefix, "_coef.csv"), row.names = FALSE)
  }
}

message(
  "OK ", out_prefix,
  " LL=", round(ll, 2),
  " nest=", nest,
  " se(|θ|≤2)=", round(mean_se_abs_le_2, 4)
)
