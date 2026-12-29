# SCRM · reproducibility materials

Final analysis for the 1219 revision of *A Response-Level Factor Model for Bivariate Combinatorial Responses in Multiple-Answer Multiple-Choice Items*.

## Read this first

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

## Scope and conventions

The portable analysis rebuilds key comparisons, including the Sim1 endpoint table, Sim2 rotations, Sim3 selection and absolute fit tables, empirical channel correlations, likelihood-ratio statistics, zero counts, SCFs, information slices, reliability and supplement diagnostics. It checks numeric agreement for selected results. Some additional estimates such as bootstrap limits, model correlations and sensitivity fits are supplied as summaries. The plotted panels reproduce the corresponding analyses with simplified styling. The density plot omits bins of fewer than five people and cannot reproduce individual points. Exact empirical refits, new bootstrap samples, response-record examples and individual scatterplots require authorized source records. Those records cannot be reconstructed from this archive.

The original estimation and figure scripts are provided to document the methods. Some of these lower-level scripts expect locally generated fit files, the former server layout or restricted inputs. Start with replay.py for the public workflow. The shared/ folder contains common Python estimators, generators, configuration, estimation protocols and R adapters. N and P in recovery code denote manuscript I (items) and J (examinees). A and R in slope output denote lambda and zeta. State pairs in the released parameter JSON are (s,h), so r = 2h - s. Parameter matrices have rows for intercept and the two slopes.

Full simulation regeneration is optional and computationally intensive. Use a separate checkout. The fresh-run entry points combine server batches and use the final iteration limits directly. Different optimizers, platforms and restarting versus continuing an EM trajectory can affect convergence near a stopping threshold. No historical result set is needed for the offline analysis. Install R with mirt for classical model fitting. Bayesian option models additionally require R, cmdstanr, CmdStan, posterior and loo. Original R and Stan analyses are not run by replay.py.

The offline check does not certify full parameter reestimation. Do not add private material or generated working directories to this public repository.
