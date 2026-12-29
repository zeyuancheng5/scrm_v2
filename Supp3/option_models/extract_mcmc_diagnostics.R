#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(loo)
  library(jsonlite)
})

root <- normalizePath(".")

rows <- list()
a_star_rows <- list()
for (unit in c("Unit1", "Unit2")) {
  for (folder in c("MRM", "MRM_LD")) {
    model_root <- file.path(root, "option_mcmc", unit, folder)
    summary <- fromJSON(file.path(model_root, "summary.json"))
    loo_result <- readRDS(file.path(model_root, "loo.rds"))
    pareto_k <- pareto_k_values(loo_result)
    rows[[length(rows) + 1L]] <- data.frame(
      unit = unit,
      model = summary$model,
      max_rhat = summary$max_rhat,
      min_neff = summary$min_neff,
      rhat_below_1_1 = summary$rhat_below_1_1,
      divergences = summary$divergences,
      max_treedepth_hits = summary$max_treedepth_hits,
      looic = summary$looic,
      p_loo = summary$p_loo,
      waic = summary$waic,
      p_waic = summary$p_waic,
      pareto_k_le_0_5 = sum(pareto_k <= 0.5),
      pareto_k_0_5_to_0_7 = sum(pareto_k > 0.5 & pareto_k <= 0.7),
      pareto_k_0_7_to_1 = sum(pareto_k > 0.7 & pareto_k <= 1),
      pareto_k_gt_1 = sum(pareto_k > 1),
      max_pareto_k = max(pareto_k),
      stringsAsFactors = FALSE
    )
    if (folder == "MRM_LD") {
      item <- read.csv(file.path(model_root, "a_star_posterior.csv"))
      item$unit <- unit
      a_star_rows[[length(a_star_rows) + 1L]] <- item[, c("unit", "item", "mean", "sd", "q025", "q50", "q975")]
    }
  }
}
write.csv(do.call(rbind, rows), file.path(root, "mcmc_diagnostics.csv"), row.names = FALSE)
write.csv(do.call(rbind, a_star_rows), file.path(root, "mrm_ld_a_star.csv"), row.names = FALSE)
