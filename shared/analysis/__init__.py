"""SCRM analysis toolkit (parallel to ``estimators``).

``estimators`` — fitting & Fisher *math* (item_probs, test_fisher).
``analysis``   — post-fit tables, diagnostics, Fisher summaries, plots.

Subpackages
-----------
fisher       Fisher SE / κ_I / det summaries, backfill, cross-study aggregate
protocol     Unified IC / role / disentangle / info_se pipeline
diagnostics  SCF, Q3, multistart, empirical summaries
viz          Publication figures (Fisher dashboard, SE/det heatmaps)
"""

from analysis.protocol.pipeline import run_protocol

__all__ = ["run_protocol"]
