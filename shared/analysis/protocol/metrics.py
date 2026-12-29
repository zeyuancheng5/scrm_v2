"""Thin re-exports + helpers so protocol does not depend on sim_scrm_r path quirks."""
from __future__ import annotations

from typing import Dict

import numpy as np

from sim.metrics import corr, ic_from_ll, partial_corr  # noqa: F401


def ic_row(model: str, modelfit: dict, P: int, extra: dict | None = None) -> Dict:
    """Normalize IC fields from SCRM-r/SCRM-h/mirt dicts into one table row."""
    mf = dict(modelfit)
    if "LogLik" in mf:
        ll = float(mf["LogLik"])
    elif "-2LL" in mf:
        ll = -0.5 * float(mf["-2LL"])
    elif "neg2LL" in mf:
        ll = -0.5 * float(mf["neg2LL"])
    else:
        ll = float("nan")

    npar = mf.get("param_count", mf.get("npar", mf.get("#par", -1)))
    try:
        npar = int(npar)
    except (TypeError, ValueError):
        npar = -1

    if npar > 0 and np.isfinite(ll):
        ic = ic_from_ll(ll, npar, P)
    else:
        ic = {
            "LogLik": ll,
            "neg2LL": float(mf.get("-2LL", mf.get("neg2LL", np.nan))),
            "AIC": float(mf.get("AIC", np.nan)),
            "BIC": float(mf.get("BIC", np.nan)),
            "CAIC": float(mf.get("CAIC", np.nan)),
            "param_count": npar,
        }
        if not np.isfinite(ic["neg2LL"]) and np.isfinite(ll):
            ic["neg2LL"] = -2.0 * ll

    row = {"model": model, **ic}
    if extra:
        row.update(extra)
    return row
