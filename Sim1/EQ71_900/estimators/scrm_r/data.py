"""Load empirical MAMC data and build SCRM-r state indices."""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

# estimators/scrm_r/ → project root (scrm_linked/)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EMP_DATA = ROOT.parent / "Empirical_Analysis" / "data"


def state_builder(m: int, n: int) -> List[Tuple[int, int]]:
    """All (s,h) states with s=total select, h=correct select; exclude (0,0)."""
    distractor = n - m
    states = []
    for c in range(m + 1):
        for d in range(distractor + 1):
            if c + d != 0:
                states.append((c + d, c))
    states.sort(key=lambda t: (t[0], t[1]))
    return states


def load_empirical(data_dir: Path | None = None):
    """
    Load full battery (both units concatenated).

    Returns
    -------
    P, N, m_design, n_design, state_design, response_index
    """
    data_dir = Path(data_dir) if data_dir is not None else DEFAULT_EMP_DATA
    if (data_dir / "Unit1" / "item_metadata.csv").is_file():
        unit_parts = []
        for unit in ("Unit1", "Unit2"):
            unit_dir = data_dir / unit
            metadata = pd.read_csv(unit_dir / "item_metadata.csv")
            response_index = pd.read_csv(
                unit_dir / "response_category_scrm_scrm-h_nrm.csv"
            ).to_numpy(dtype=np.int64)
            m_design = metadata["n_correct_options"].to_numpy(dtype=int)
            n_design = metadata["n_options"].to_numpy(dtype=int)
            answer_m = metadata["answer_key"].astype(str).str.len().to_numpy(dtype=int)
            if not np.array_equal(m_design, answer_m):
                raise ValueError(f"{unit}: m does not match corrected answer-key length")
            state_design = [
                state_builder(m=int(item_m), n=int(item_n))
                for item_m, item_n in zip(m_design, n_design)
            ]
            if response_index.shape != (917, len(metadata)):
                raise ValueError(
                    f"{unit}: unexpected response shape {response_index.shape}"
                )
            for item, states in enumerate(state_design):
                if response_index[:, item].min() < 0 or response_index[:, item].max() >= len(states):
                    raise ValueError(f"{unit} item {item + 1}: category index outside state map")
            unit_parts.append((m_design, n_design, state_design, response_index))

        m_design = np.concatenate([part[0] for part in unit_parts])
        n_design = np.concatenate([part[1] for part in unit_parts])
        state_design = [state for part in unit_parts for state in part[2]]
        response_index = np.concatenate([part[3] for part in unit_parts], axis=1)
        return (
            int(response_index.shape[0]),
            int(response_index.shape[1]),
            list(m_design),
            list(n_design),
            state_design,
            response_index,
        )

    m_design = pd.read_csv(data_dir / "item_m.csv").iloc[0, :].to_numpy()
    n_design = pd.read_csv(data_dir / "item_n.csv").iloc[0, :].to_numpy()
    c_choice = pd.read_csv(data_dir / "correct_choice.csv")
    t_choice = pd.read_csv(data_dir / "total_choice.csv")

    musk = m_design != n_design
    m_design = m_design[musk]
    n_design = n_design[musk]
    c_choice = c_choice.iloc[:, musk].to_numpy()
    t_choice = t_choice.iloc[:, musk].to_numpy()

    N = int(m_design.shape[0])
    P = int(c_choice.shape[0])
    state_design = [state_builder(m=int(m_design[i]), n=int(n_design[i])) for i in range(N)]
    response_index = np.zeros((P, N), dtype=np.int64)
    for i in range(N):
        for p in range(P):
            response_index[p, i] = state_design[i].index(
                (int(t_choice[p, i]), int(c_choice[p, i]))
            )
    return P, N, list(m_design), list(n_design), state_design, response_index


def slice_unit(
    P: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    unit: str,
):
    """
    unit: 'Unit1' / 'short_14' → items 0:14
          'Unit2' / 'short_10' → items 14:
    """
    key = unit.strip().lower().replace(" ", "")
    if key in ("unit1", "short_14", "u1"):
        sl = slice(0, 14)
    elif key in ("unit2", "short_10", "u2"):
        sl = slice(14, None)
    else:
        raise ValueError(f"Unknown unit={unit!r}; use Unit1/Unit2")
    return (
        P,
        len(m_design[sl]),
        list(m_design[sl]),
        list(n_design[sl]),
        list(state_design[sl]),
        np.asarray(response_index[:, sl], dtype=np.int64),
    )
