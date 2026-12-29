from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STAN = HERE / "stan"
sys.path.insert(0, str(HERE.parents[1] / "Empirical" / "support"))

from data_loader import load_unit, nonempty_patterns  # noqa: E402


def run(unit: str, model: str, smoke: bool) -> None:
    data = load_unit(unit)
    option_binary = data.option_binary
    metadata = data.metadata
    if smoke:
        option_binary = option_binary[:30, :2, :]
        metadata = metadata.iloc[:2].copy()
    powers = 1 << np.arange(4, dtype=np.int64)
    masks = np.sum(option_binary * powers[None, None, :], axis=2).astype(int)
    keys = metadata["answer_key"].astype(str).tolist()
    key_sign = np.asarray(
        [[1 if option in key else -1 for option in "ABCD"] for key in keys],
        dtype=int,
    )
    key_binary = (key_sign == 1).astype(int)
    dichotomous_score = np.all(
        option_binary == key_binary[None, :, :], axis=2
    ).astype(int)
    payload = {
        "P": int(option_binary.shape[0]),
        "J": int(option_binary.shape[1]),
        "O": 4,
        "C": 15,
        "y": masks.tolist(),
        "Z": nonempty_patterns(4).tolist(),
        "W": key_sign.tolist(),
        "dichotomous_score": dichotomous_score.tolist(),
    }
    label = f"{model.replace('-', '_')}{'_smoke' if smoke else ''}"
    output = HERE / "option_mcmc" / unit / label
    output.mkdir(parents=True, exist_ok=True)
    data_path = output / "stan_data.json"
    data_path.write_text(json.dumps(payload), encoding="utf-8")
    stan_file = STAN / ("mrm_ld_nonempty.stan" if model == "MRM-LD" else "mrm_nonempty.stan")
    iterations = 40 if smoke else 1000
    warmup = 20 if smoke else 500
    command = [
        "Rscript",
        str(STAN / "fit_option_model.R"),
        model,
        str(data_path),
        str(stan_file),
        str(output),
        "2",
        str(iterations),
        str(warmup),
        "20260827",
        str(min(2, os.cpu_count() or 1)),
        "12",
    ]
    subprocess.run(command, check=True)
    if smoke:
        summary_path = output / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["smoke_only"] = True
        summary["usable_for_inference"] = False
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit", choices=("Unit1", "Unit2"), required=True)
    parser.add_argument("--model", choices=("MRM", "MRM-LD"), required=True)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    run(arguments.unit, arguments.model, arguments.smoke)
