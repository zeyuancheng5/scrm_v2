from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from emp_config import DATA_ROOT, UNITS

OPTIONS = "ABCD"


def nonempty_patterns(n_options: int = 4) -> np.ndarray:
    return np.asarray(
        [
            [(mask >> option) & 1 for option in range(n_options)]
            for mask in range(1, 1 << n_options)
        ],
        dtype=np.int64,
    )


def state_builder(m: int, n: int) -> list[tuple[int, int]]:
    states = [
        (correct + distractor, correct)
        for correct in range(m + 1)
        for distractor in range(n - m + 1)
        if correct + distractor > 0
    ]
    return sorted(states, key=lambda state: (state[0], state[1]))


def combination_to_mask(value: object, n_options: int = 4) -> int:
    text = str(value).strip().upper()
    if not text or text == "NAN":
        raise ValueError("empty response combinations are not permitted for CMS items")
    invalid = sorted(set(text) - set(OPTIONS[:n_options]))
    if invalid or len(set(text)) != len(text):
        raise ValueError(f"invalid option combination {value!r}")
    return sum(1 << OPTIONS.index(option) for option in text)


@dataclass(frozen=True)
class UnitData:
    unit: str
    metadata: pd.DataFrame
    response_index: np.ndarray
    option_combinations: pd.DataFrame
    option_binary: np.ndarray
    m_design: list[int]
    n_design: list[int]
    state_design: list[list[tuple[int, int]]]

    @property
    def P(self) -> int:
        return int(self.response_index.shape[0])

    @property
    def N(self) -> int:
        return int(self.response_index.shape[1])


def load_unit(unit: str, data_root: Path = DATA_ROOT) -> UnitData:
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {UNITS}, got {unit!r}")
    unit_root = Path(data_root) / unit
    metadata = pd.read_csv(unit_root / "item_metadata.csv")
    category = pd.read_csv(unit_root / "response_category_scrm_scrm-h_nrm.csv")
    combinations = pd.read_csv(unit_root / "response_option_combination.csv", dtype=str)

    expected_columns = metadata["item"].astype(str).tolist()
    if category.columns.tolist() != expected_columns:
        raise ValueError(f"{unit}: category columns do not match item metadata")
    if combinations.columns.tolist() != expected_columns:
        raise ValueError(f"{unit}: option-combination columns do not match item metadata")
    if len(category) != len(combinations):
        raise ValueError(f"{unit}: response files have different person counts")

    m_design = metadata["n_correct_options"].astype(int).tolist()
    n_design = metadata["n_options"].astype(int).tolist()
    key_lengths = metadata["answer_key"].astype(str).str.len().astype(int).tolist()
    if m_design != key_lengths:
        raise ValueError(f"{unit}: m does not equal corrected answer-key length")
    if any(n != 4 for n in n_design):
        raise ValueError(f"{unit}: the current MRM implementation requires four options")

    state_design = [state_builder(m, n) for m, n in zip(m_design, n_design)]
    response_index = category.to_numpy(dtype=np.int64)
    option_binary = np.zeros((len(combinations), len(metadata), 4), dtype=np.int64)
    reconstructed_index = np.zeros_like(response_index)
    keys = metadata["answer_key"].astype(str).tolist()

    for item in range(len(metadata)):
        key = set(keys[item])
        for person, value in enumerate(combinations.iloc[:, item]):
            mask = combination_to_mask(value)
            for option in range(4):
                option_binary[person, item, option] = (mask >> option) & 1
            selected = set(str(value).strip().upper())
            state = (len(selected), len(selected & key))
            reconstructed_index[person, item] = state_design[item].index(state)

    if not np.array_equal(response_index, reconstructed_index):
        mismatch = int(np.sum(response_index != reconstructed_index))
        raise ValueError(f"{unit}: {mismatch} category responses disagree with option combinations")

    return UnitData(
        unit=unit,
        metadata=metadata,
        response_index=response_index,
        option_combinations=combinations,
        option_binary=option_binary,
        m_design=m_design,
        n_design=n_design,
        state_design=state_design,
    )


def validation_rows(data_root: Path = DATA_ROOT) -> list[dict]:
    rows = []
    for unit in UNITS:
        data = load_unit(unit, data_root)
        rows.append(
            {
                "unit": unit,
                "persons": data.P,
                "items": data.N,
                "minimum_m": min(data.m_design),
                "maximum_m": max(data.m_design),
                "nonempty_patterns_observed": int(
                    len(
                        {
                            tuple(pattern)
                            for pattern in data.option_binary.reshape(-1, 4).tolist()
                        }
                    )
                ),
            }
        )
    return rows
