from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "package"
WORKSPACE_ROOT = PACKAGE_ROOT.parents[1]
OUTPUT_STEM = Path(__file__).with_name("scf_parameter_demonstration")


def load_scf_function():
    sys.path.insert(0, str(PACKAGE_ROOT))
    paths_stub = types.ModuleType("paths")
    paths_stub.OUT_EMP = WORKSPACE_ROOT / "results" / "emp"
    paths_stub.ensure_out_dirs = lambda: None
    sys.modules["paths"] = paths_stub
    sys.modules.setdefault("blas_guard", types.ModuleType("blas_guard"))
    module_path = PACKAGE_ROOT / "analysis" / "diagnostics" / "scf.py"
    spec = importlib.util.spec_from_file_location("scrm_scf", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.scf_sr_scrm_r


def centered(values):
    values = np.asarray(values, dtype=float)
    return values - values.mean()


def main() -> None:
    scf_sr_scrm_r = load_scf_function()
    from estimators.scrm_r.models_ar import make_scrm_r_specs
    states = [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 1), (3, 2), (4, 2)]
    specs = make_scrm_r_specs([2] * 5, [4] * 5, [states] * 5)

    lambda_reference = np.array([-0.75, -0.25, 0.25, 0.75])
    lambda_strong = 3.0 * lambda_reference
    zeta_reference = np.array([-1.00, -0.50, 0.00, 0.50, 1.00])
    zeta_strong = 3.0 * zeta_reference
    tau_reference = np.zeros(len(states))
    centered_s = centered([state[0] for state in states])
    tau_fewer = -centered_s
    tau_more = centered_s

    params = [
        np.concatenate([tau_reference, lambda_reference, zeta_reference]),
        np.concatenate([tau_reference, lambda_strong, zeta_reference]),
        np.concatenate([tau_reference, lambda_reference, zeta_strong]),
        np.concatenate([tau_fewer, lambda_reference, zeta_reference]),
        np.concatenate([tau_more, lambda_reference, zeta_reference]),
    ]
    df_ss, df_sr, grid = scf_sr_scrm_r(specs, params, rho=0.0, K=401, border=(-4.0, 4.0))

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), constrained_layout=True)
    reference_style = {"color": "0.45", "linestyle": "--", "linewidth": 1.5}
    modified_style = {"color": "black", "linestyle": "-", "linewidth": 1.7}
    neutral_style = {"color": "0.70", "linestyle": ":", "linewidth": 1.5}

    axes[0, 0].plot(grid, df_ss[1], label=r"Reference $\lambda$", **reference_style)
    axes[0, 0].plot(grid, df_ss[2], label=r"Larger $\lambda$ span", **modified_style)
    axes[0, 0].set_title(r"(a) Total-selection slopes $\lambda_s$")
    axes[0, 0].set_ylabel(r"$S_s(\phi)$")

    axes[0, 1].plot(grid, df_sr[1], label=r"Reference $\zeta$", **reference_style)
    axes[0, 1].plot(grid, df_sr[3], label=r"Larger $\zeta$ span", **modified_style)
    axes[0, 1].set_title(r"(b) Relative-correctness slopes $\zeta_r$")
    axes[0, 1].set_ylabel(r"$S_r(\theta)$")

    axes[1, 0].plot(grid, df_ss[1], label=r"Reference: $\tau_u=0$", **neutral_style)
    axes[1, 0].plot(grid, df_ss[4], label="Favor fewer selections", **reference_style)
    axes[1, 0].plot(grid, df_ss[5], label="Favor more selections", **modified_style)
    axes[1, 0].set_title(r"(c) Effects of $\tau_u$ on $S_s(\phi)$")
    axes[1, 0].set_ylabel(r"$S_s(\phi)$")

    axes[1, 1].plot(grid, df_sr[1], label=r"Reference: $\tau_u=0$", **neutral_style)
    axes[1, 1].plot(grid, df_sr[4], label="Favor fewer selections", **reference_style)
    axes[1, 1].plot(grid, df_sr[5], label="Favor more selections", **modified_style)
    axes[1, 1].set_title(r"(d) Effects of $\tau_u$ on $S_r(\theta)$")
    axes[1, 1].set_ylabel(r"$S_r(\theta)$")

    for axis in axes.flat:
        axis.axhline(2, color="0.80", linewidth=0.8, zorder=0)
        axis.set_xlim(-3, 3)
        axis.set_xlabel("Latent-variable level")
        axis.grid(False)
        axis.legend(fontsize=8, loc="best")
        axis.tick_params(direction="out", length=3, width=0.7)
    axes[0, 0].set_ylim(0.9, 4.05)
    axes[1, 0].set_ylim(0.9, 4.05)
    axes[0, 1].set_ylim(-2.05, 2.05)
    axes[1, 1].set_ylim(-2.05, 2.05)

    OUTPUT_STEM.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_STEM.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
