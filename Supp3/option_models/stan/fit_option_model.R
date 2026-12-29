#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(rstan)
  library(loo)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 10L) {
  stop("usage: fit_option_model.R MODEL DATA_JSON STAN_FILE OUT_DIR CHAINS ITER WARMUP SEED CORES MAX_TREEDEPTH")
}

model_name <- args[[1L]]
data_path <- args[[2L]]
stan_path <- args[[3L]]
out_dir <- args[[4L]]
chains <- as.integer(args[[5L]])
iter <- as.integer(args[[6L]])
warmup <- as.integer(args[[7L]])
seed <- as.integer(args[[8L]])
cores <- as.integer(args[[9L]])
max_treedepth <- as.integer(args[[10L]])

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
stan_data <- jsonlite::fromJSON(data_path, simplifyVector = TRUE)
stan_data$y <- matrix(as.integer(stan_data$y), nrow = stan_data$P, ncol = stan_data$J)
stan_data$Z <- matrix(as.numeric(stan_data$Z), nrow = stan_data$C, ncol = stan_data$O)
stan_data$W <- matrix(as.numeric(stan_data$W), nrow = stan_data$J, ncol = stan_data$O)
options(mc.cores = cores)
rstan_options(auto_write = TRUE)

theta_initial <- as.numeric(scale(rowSums(stan_data$dichotomous_score)))
theta_initial[!is.finite(theta_initial)] <- 0
init_fun <- function(chain_id = 1L) {
  list(theta = theta_initial)
}

used_data <- c("P", "J", "O", "C", "y", "Z")
if (model_name == "MRM-LD") used_data <- c(used_data, "W")
started <- proc.time()[[3L]]
fit <- stan(
  file = stan_path,
  data = stan_data[used_data],
  chains = chains,
  iter = iter,
  warmup = warmup,
  seed = seed,
  init = init_fun,
  control = list(adapt_delta = 0.95, max_treedepth = max_treedepth),
  refresh = max(1L, floor(iter / 20L))
)
runtime_sec <- proc.time()[[3L]] - started
saveRDS(fit, file.path(out_dir, "fit.rds"), compress = "xz")

diagnostic_pars <- c("theta", "a", "d")
if (model_name == "MRM-LD") diagnostic_pars <- c(diagnostic_pars, "gamma", "a_star")
diagnostics <- summary(fit, pars = diagnostic_pars)$summary
summary_df <- data.frame(parameter = rownames(diagnostics), diagnostics, row.names = NULL)
write.csv(summary_df, file.path(out_dir, "posterior_summary.csv"), row.names = FALSE)

extract_pars <- c("theta", "a", "d", "log_lik")
if (model_name == "MRM-LD") extract_pars <- c(extract_pars, "a_star")
draws <- rstan::extract(fit, pars = extract_pars, permuted = TRUE)
theta_summary <- data.frame(
  person = seq_len(stan_data$P),
  mean = colMeans(draws$theta),
  sd = apply(draws$theta, 2L, sd),
  q025 = apply(draws$theta, 2L, quantile, probs = 0.025),
  q50 = apply(draws$theta, 2L, median),
  q975 = apply(draws$theta, 2L, quantile, probs = 0.975)
)
write.csv(theta_summary, file.path(out_dir, "theta_posterior.csv"), row.names = FALSE)

if (model_name == "MRM-LD") {
  a_star_summary <- data.frame(
    item = seq_len(stan_data$J),
    mean = colMeans(draws$a_star),
    sd = apply(draws$a_star, 2L, sd),
    q025 = apply(draws$a_star, 2L, quantile, probs = 0.025),
    q50 = apply(draws$a_star, 2L, median),
    q975 = apply(draws$a_star, 2L, quantile, probs = 0.975)
  )
  write.csv(a_star_summary, file.path(out_dir, "a_star_posterior.csv"), row.names = FALSE)
}

log_lik <- draws$log_lik
loo_result <- loo(log_lik)
waic_result <- waic(log_lik)
saveRDS(log_lik, file.path(out_dir, "pointwise_log_likelihood.rds"), compress = "xz")
saveRDS(loo_result, file.path(out_dir, "loo.rds"))
saveRDS(waic_result, file.path(out_dir, "waic.rds"))

sampler <- get_sampler_params(fit, inc_warmup = FALSE)
divergences <- sum(vapply(sampler, function(x) sum(x[, "divergent__"]), numeric(1L)))
treedepth_hits <- sum(vapply(
  sampler, function(x) sum(x[, "treedepth__"] >= max_treedepth), numeric(1L)
))
metric <- function(object, row, column) unname(object$estimates[row, column])
result <- list(
  model = model_name,
  observation_space = "15 nonempty exact option combinations",
  chains = chains,
  iterations_per_chain = iter,
  warmup_per_chain = warmup,
  retained_draws = chains * (iter - warmup),
  seed = seed,
  runtime_sec = unname(runtime_sec),
  max_rhat = max(diagnostics[, "Rhat"], na.rm = TRUE),
  min_neff = min(diagnostics[, "n_eff"], na.rm = TRUE),
  rhat_below_1_1 = all(diagnostics[, "Rhat"] < 1.1, na.rm = TRUE),
  divergences = divergences,
  max_treedepth_hits = treedepth_hits,
  elpd_loo = metric(loo_result, "elpd_loo", "Estimate"),
  p_loo = metric(loo_result, "p_loo", "Estimate"),
  looic = metric(loo_result, "looic", "Estimate"),
  elpd_waic = metric(waic_result, "elpd_waic", "Estimate"),
  p_waic = metric(waic_result, "p_waic", "Estimate"),
  waic = metric(waic_result, "waic", "Estimate")
)
jsonlite::write_json(result, file.path(out_dir, "summary.json"), pretty = TRUE, auto_unbox = TRUE)
cat(model_name, "complete:", out_dir, "\n")
