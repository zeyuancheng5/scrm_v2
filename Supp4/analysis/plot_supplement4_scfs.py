from __future__ import annotations

import pickle
import shutil
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SOURCE = next(parent for parent in Path(__file__).resolve().parents if (parent / "fitting_package").is_dir()) / "fitting_package"
RAW = ROOT / "results" / "raw" / "E"
MATERIALS = ROOT / "manuscript" / "materials"
PREVIEWS = Path(__file__).resolve().parent / "previews"

sys.path.insert(0, str(SOURCE))

from analysis.diagnostics.scf import (  # noqa: E402
    plot_scf_sr_comparison,
    scf_sr_scrm_r,
)


def load_fit(path: Path) -> dict:
    with path.open("rb") as stream:
        return pickle.load(stream)


def negative_items(unit: str, channel: str) -> list[int]:
    path = (
        RAW
        / "monotonicity_sensitivity"
        / unit
        / "SCRM_flagged_items_free"
        / "channel_increments.csv"
    )
    increments = pd.read_csv(path)
    selected = increments[
        increments["channel"].eq(channel) & increments["increment"].lt(-1e-6)
    ]
    return sorted(selected["item"].astype(int).unique().tolist())


def main() -> None:
    MATERIALS.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    for unit in ("Unit1", "Unit2"):
        monotonic_fit = load_fit(RAW / "model_fit_compare" / unit / "SCRM_free" / "fit.pkl")
        relaxed_fit = load_fit(
            RAW
            / "monotonicity_sensitivity"
            / unit
            / "SCRM_flagged_items_free"
            / "fit.pkl"
        )
        if len(monotonic_fit["specs"]) != len(relaxed_fit["specs"]):
            raise ValueError(f"{unit}: monotonic and relaxed fits have different item counts")

        monotonic_ss, monotonic_sr, _ = scf_sr_scrm_r(
            monotonic_fit["specs"],
            monotonic_fit["params"],
            rho=float(monotonic_fit["cov_est"]),
            K=401,
            border=(-4.0, 4.0),
            integration_nodes=601,
        )
        relaxed_ss, relaxed_sr, _ = scf_sr_scrm_r(
            relaxed_fit["specs"],
            relaxed_fit["params"],
            rho=float(relaxed_fit["cov_est"]),
            K=401,
            border=(-4.0, 4.0),
            integration_nodes=601,
        )
        preview = PREVIEWS / f"supp4_selective_scf_{unit.lower()}.png"
        plot_scf_sr_comparison(
            monotonic_ss,
            monotonic_sr,
            relaxed_ss,
            relaxed_sr,
            relaxed_fit["specs"],
            preview,
            negative_s_items=negative_items(unit, "s"),
            negative_r_items=negative_items(unit, "r"),
            ncols=5,
        )
        shutil.copy2(preview.with_suffix(".pdf"), MATERIALS / preview.with_suffix(".pdf").name)

    print("Wrote Supplement 4 SCF comparison figures.")


if __name__ == "__main__":
    main()
