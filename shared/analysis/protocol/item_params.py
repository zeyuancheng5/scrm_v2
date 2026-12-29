"""Export per-item SCRM-r parameter estimates for empirical / protocol tables."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd


def scrm_r_item_params_table(
    fit: Dict,
    m_design: Sequence[int],
    n_design: Sequence[int],
    *,
    tag: str = "",
) -> pd.DataFrame:
    """One row per item: thresholds b, gap parameters a, rho, cumulative A/R."""
    specs = fit["specs"]
    params = fit["params"]
    rows: List[dict] = []
    for i, (sp, beta) in enumerate(zip(specs, params)):
        beta = np.asarray(beta, dtype=np.float64)
        cc = sp.channel_curves(beta)
        a_gaps = cc.get("a_gaps", np.zeros(0))
        rho_gaps = cc.get("rho_gaps", cc.get("c_gaps", np.zeros(0)))
        rows.append(
            {
                "tag": tag,
                "item": i + 1,
                "m": int(m_design[i]),
                "n": int(n_design[i]),
                "n_states": int(sp.S),
                "n_b": int(sp.n_b),
                "n_a": int(getattr(sp, "n_a", getattr(sp, "n_a", 0))),
                "n_rho": int(getattr(sp, "n_rho", getattr(sp, "n_r", 0))),
                "a_mean": float(np.mean(a_gaps)) if len(a_gaps) else 0.0,
                "rho_mean": float(np.mean(rho_gaps)) if len(rho_gaps) else 0.0,
                "b_mean": float(np.mean(beta[sp.b_slice])),
                "b_sd": float(np.std(beta[sp.b_slice])),
                "A_max": float(np.max(cc["A_s"])) if len(cc.get("A_s", [])) else np.nan,
                "R_max": float(np.max(cc.get("R_r", cc.get("C_h", [])))) if len(cc.get("R_r", cc.get("C_h", []))) else np.nan,
            }
        )
    return pd.DataFrame(rows)
