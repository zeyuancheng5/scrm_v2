"""Information-criterion model selection helpers."""
from __future__ import annotations

from typing import Dict, Iterable, List

import pandas as pd

IC_CRITERIA: tuple[str, ...] = ("neg2LL", "AIC", "BIC", "CAIC")


def ic_winner(ic_rows: List[dict], criterion: str) -> str:
    """Lower is better for all criteria."""
    if criterion not in IC_CRITERIA:
        raise ValueError(f"Unknown criterion {criterion!r}")
    eligible = [r for r in ic_rows if int(r.get("fit_valid", 1))]
    if not eligible:
        raise ValueError(f"No eligible models for {criterion!r}")
    return min(eligible, key=lambda r: r[criterion])["model"]


def eligible_ic_rows(ic_rows: List[dict]) -> List[dict]:
    return [r for r in ic_rows if int(r.get("fit_valid", 1))]


def ic_winners(ic_rows: List[dict]) -> Dict[str, str]:
    return {c: ic_winner(ic_rows, c) for c in IC_CRITERIA}


def ic_winners_from_df(ic_df: pd.DataFrame) -> Dict[str, str]:
    rows = ic_df.to_dict("records")
    return ic_winners(rows)


def selection_summary(df: pd.DataFrame, truth_map: Dict[str, str]) -> pd.DataFrame:
    """Aggregate winner rates by (unit/design, truth) for each criterion."""
    rows = []
    group_cols = [c for c in ("unit", "design", "truth") if c in df.columns]
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        truth = base.get("truth", "")
        mapped = truth_map.get(truth, truth)
        for crit in IC_CRITERIA:
            wcol = f"winner_{crit}"
            if wcol not in g.columns:
                continue
            vc = g[wcol].value_counts(normalize=True)
            row = {**base, "criterion": crit, "n": len(g), "truth_model": mapped}
            for model, rate in vc.items():
                row[f"rate_{model}"] = float(rate)
            row["correct_rate"] = float((g[wcol] == mapped).mean()) if mapped else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)
