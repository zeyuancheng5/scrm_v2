"""Design-level r–s confounding: when item scoring entangles liberality (s) and correctness (r)."""
from __future__ import annotations

from typing import Dict, Sequence

import pandas as pd

from analysis.protocol.metrics import corr
from sim.score_trad import GPCM_METHODS, build_score_matrix, person_mean_s_r


def rs_confound_table(
    response_index,
    state_design: Sequence,
    *,
    m: int,
    n: int,
    tag: str = "",
) -> pd.DataFrame:
    """
    Quantify how strongly observed behavior mixes s̄ (liberality) and r̄ (correctness).

    High r(s̄, r̄) means the item design makes s and r hard to tell apart at the person level;
  one-dimensional scoring / IRT then collapses both into ϑ — SCRM-r's two-latent split is
  most meaningful under such designs.
    """
    sbar, rbar = person_mean_s_r(response_index, state_design)
    rows = [
        {
            "tag": tag,
            "source": "person",
            "method": "sbar_rbar",
            "r_sbar": corr(sbar, rbar),
            "r_rbar": 1.0,
        }
    ]
    for meth in GPCM_METHODS:
        xbar = build_score_matrix(response_index, state_design, meth, m, n).mean(axis=1)
        rows.append(
            {
                "tag": tag,
                "source": "score",
                "method": meth,
                "r_sbar": corr(xbar, sbar),
                "r_rbar": corr(xbar, rbar),
            }
        )
    return pd.DataFrame(rows)


def rs_confound_summary(df: pd.DataFrame) -> Dict[str, float]:
    """Scalar design-confound indices for one rep."""
    out: Dict[str, float] = {}
    person = df[df.source == "person"].iloc[0]
    out["r_sbar_rbar"] = float(person["r_sbar"])
    for _, r in df[df.source == "score"].iterrows():
        meth = str(r["method"])
        out[f"r_{meth}_xbar_sbar"] = float(r["r_sbar"])
        out[f"r_{meth}_xbar_rbar"] = float(r["r_rbar"])
    return out
