# SCRM · reproducibility materials

This release contains the final simulations, calibration coefficients, model-level diagnostics, aggregated results and analysis code. It excludes response matrices (including synthetic draws), question texts, keys, individual estimates, linked examinee data, posterior draws and server archives. Replication numbers in simulation tables identify simulated experiments. They do not identify people.

## Rebuild from summaries

Use Python 3.12 on a clean machine. From this directory run

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python replay.py

The analysis runs offline once packages are installed. It writes derived CSVs and PDF figures into rebuilt/. Each run replaces only generated outputs. No model is refitted. The entry point reads results/ in the section folders. The reference/ files are transcriptions of reported table rows for comparison. They retain LaTeX formatting, including merged cells. They are never used as inputs to replay.py.

For a single check run python Appendix_C/reliability.py. To verify the distribution on macOS run shasum -a 256 -c SHA256SUMS. Use sha256sum -c SHA256SUMS on Linux.

## Guide

| Folder | Scope | Main inputs |
|---|---|---|
| [Sim1](Sim1) | Recovery, convergence, slope endpoints and integration checks | position_bias, baseline_rmse_with_latent, EQ71 summaries |
| [Sim2](Sim2) | Dimensional separation | gen_index, sim2_all_fits for six models, final/ for the unrestricted 2D-NRM and combined plot |
| [Sim3](Sim3) | Selection under correct specification and omission | truth.json and 4400 fit summaries |
| [Empirical](Empirical) | Tables 7–9, response diagnostics, SCFs, information and subgroup sensitivity | calibration.json, channel covariance, associations, bootstrap and fit summaries |
| [Appendix_B](Appendix_B) | Integration sensitivity | 60 grid comparisons |
| [Appendix_C](Appendix_C) | Marginal reliability | eight pairs of variance estimates |
| [Supp1](Supp1) | Sparse states and absent levels | recovery by layer and 16 sensitivity fits |
| [Supp2](Supp2) | Latent correlation and boundary checks | simulation fits, nested tests, boundary counts |
| [Supp3](Supp3) | Alternative measurement structures | count and option models, MCMC diagnostics, partial associations |
| [Supp4](Supp4) | Zero increments and order relaxation | simulation metrics and relaxed calibrations |
| [Supp5](Supp5) | Channel variance by quintile | variance components |

The offline check does not certify full parameter reestimation. Do not add private material or generated working directories to this public repository.
