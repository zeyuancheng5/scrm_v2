#!/usr/bin/env Rscript
# Persistent mirt worker: library(mirt) once, then sequential EAP-only fits.
#
# Stdin:
#   FITBIN
#   <in.bin path>
#   <out.bin path>
#   QUIT
#
# in.bin / out.bin are worker-private and reused (overwrite, not a new file per model).
# NRM uses 61 quadrature points (mirt 1D default; do not reduce).

Sys.setenv(
  OMP_NUM_THREADS = "1",
  MKL_NUM_THREADS = "1",
  OPENBLAS_NUM_THREADS = "1",
  VECLIB_MAXIMUM_THREADS = "1",
  BLIS_NUM_THREADS = "1",
  NUMEXPR_NUM_THREADS = "1"
)
options(mc.cores = 1L)
suppressPackageStartupMessages(library(mirt))
cat("READY\n")
flush(stdout())

read_i32 <- function(con, n = 1L) {
  as.integer(readBin(con, what = "integer", n = n, size = 4L, endian = "little"))
}
read_str <- function(con) {
  n <- read_i32(con)
  if (is.na(n) || n <= 0L) return("")
  rawToChar(readBin(con, what = "raw", n = n))
}
write_i32 <- function(con, x) {
  writeBin(as.integer(x), con, size = 4L, endian = "little")
}
write_f64 <- function(con, x) {
  writeBin(as.double(x), con, size = 8L, endian = "little")
}
write_str <- function(con, s) {
  r <- charToRaw(enc2utf8(as.character(s)))
  write_i32(con, length(r))
  if (length(r) > 0L) writeBin(r, con)
}

fit_mat <- function(itemtype, X) {
  keep <- vapply(seq_len(ncol(X)), function(j) length(unique(X[, j])) > 1L, logical(1))
  if (!all(keep)) X <- X[, keep, drop = FALSE]
  if (ncol(X) < 1L) stop("No usable items")
  t0 <- proc.time()[["elapsed"]]
  df <- as.data.frame(X)
  for (j in seq_along(df)) df[[j]] <- as.integer(df[[j]])
  names(df) <- paste0("I", seq_len(ncol(df)))
  mod <- mirt(
    data = df,
    model = 1,
    itemtype = itemtype,
    SE = FALSE,
    verbose = FALSE,
    quadpts = 61L,
    technical = list(NCYCLES = 2000)
  )
  elapsed <- proc.time()[["elapsed"]] - t0
  fs <- fscores(mod, method = "EAP", full.scores = TRUE, full.scores.SE = FALSE)
  item_coef <- as.matrix(coef(mod, simplify = TRUE)$items)
  nest <- tryCatch(as.integer(extract.mirt(mod, "nest")), error = function(e) NA_integer_)
  list(
    ok = TRUE,
    error = "",
    runtime_sec = elapsed,
    LogLik = as.numeric(extract.mirt(mod, "logLik")),
    AIC = as.numeric(extract.mirt(mod, "AIC")),
    BIC = as.numeric(extract.mirt(mod, "BIC")),
    param_count = nest,
    converged = isTRUE(extract.mirt(mod, "converged")),
    eap = as.numeric(fs[, 1]),
    item_coef_nrow = nrow(item_coef),
    item_coef_ncol = ncol(item_coef),
    item_coef = as.numeric(item_coef)
  )
}

handle_fitbin <- function(in_path, out_path) {
  con <- file(in_path, open = "rb")
  n_models <- read_i32(con)
  tasks <- vector("list", n_models)
  for (i in seq_len(n_models)) {
    name <- read_str(con)
    itemtype <- read_str(con)
    hw <- read_i32(con, 2L)
    P <- hw[[1]]
    N <- hw[[2]]
    x <- read_i32(con, P * N)
    X <- matrix(x, nrow = P, ncol = N, byrow = TRUE)
    storage.mode(X) <- "integer"
    tasks[[i]] <- list(name = name, itemtype = itemtype, X = X)
  }
  close(con)

  recs <- vector("list", n_models)
  for (i in seq_len(n_models)) {
    recs[[i]] <- tryCatch(
      fit_mat(tasks[[i]]$itemtype, tasks[[i]]$X),
      error = function(e) list(
        ok = FALSE, error = conditionMessage(e), runtime_sec = NA_real_,
        LogLik = NA_real_, AIC = NA_real_, BIC = NA_real_,
        param_count = NA_integer_, converged = FALSE, eap = numeric(0),
        item_coef_nrow = 0L, item_coef_ncol = 0L, item_coef = numeric(0)
      )
    )
    recs[[i]]$name <- tasks[[i]]$name
  }

  oc <- file(out_path, open = "wb")
  write_i32(oc, n_models)
  for (i in seq_len(n_models)) {
    rec <- recs[[i]]
    write_str(oc, rec$name)
    write_i32(oc, if (isTRUE(rec$ok)) 1L else 0L)
    write_str(oc, rec$error)
    nums <- c(rec$runtime_sec, rec$LogLik, rec$AIC, rec$BIC)
    nums[!is.finite(nums)] <- NaN
    write_f64(oc, nums)
    write_i32(oc, if (is.na(rec$param_count)) -1L else as.integer(rec$param_count))
    write_i32(oc, if (isTRUE(rec$converged)) 1L else 0L)
    write_i32(oc, length(rec$eap))
    if (length(rec$eap) > 0L) write_f64(oc, rec$eap)
    write_i32(oc, rec$item_coef_nrow)
    write_i32(oc, rec$item_coef_ncol)
    if (length(rec$item_coef) > 0L) write_f64(oc, rec$item_coef)
  }
  close(oc)
}

con <- file("stdin", open = "r", blocking = TRUE)
repeat {
  line <- readLines(con, n = 1L, warn = FALSE)
  if (length(line) == 0L) break
  cmd <- trimws(line)
  if (!nzchar(cmd)) next
  if (identical(cmd, "QUIT")) {
    cat("BYE\n")
    flush(stdout())
    break
  }
  if (!identical(cmd, "FITBIN")) {
    cat("ERR bad-command\n")
    flush(stdout())
    next
  }
  in_path <- readLines(con, n = 1L, warn = FALSE)
  out_path <- readLines(con, n = 1L, warn = FALSE)
  ok <- tryCatch(
    {
      handle_fitbin(in_path, out_path)
      TRUE
    },
    error = function(e) {
      message("FITBIN failed: ", conditionMessage(e))
      FALSE
    }
  )
  if (isTRUE(ok)) cat("DONE\n") else cat("ERR fitbin\n")
  flush(stdout())
}
