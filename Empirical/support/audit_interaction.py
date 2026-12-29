from __future__ import annotations

import sys

import numpy as np

from emp_config import SOURCE_PROJECT

sys.path.insert(0, str(SOURCE_PROJECT))

from estimators.scrm_r.models_ar import SCRM_rSpec  # noqa: E402
from estimators.scrm_r.models_ar_int import SCRM_rIntSpec, init_int_from_scrm_r  # noqa: E402


def audit() -> None:
    rng = np.random.default_rng(20260825)
    states = [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 1), (3, 2), (4, 2)]
    base = SCRM_rSpec(2, 4, states)
    interaction = SCRM_rIntSpec(2, 4, states)
    response = rng.integers(0, len(states), size=200)
    base_beta = base.init_param(response)
    base_beta[base.b_slice] += rng.normal(0, 0.05, size=base.n_b)
    base_beta[base.b_slice] -= base_beta[base.b_slice].mean()
    int_beta = init_int_from_scrm_r(interaction, base, base_beta)

    theta_s = rng.normal(size=17)
    theta_r = rng.normal(size=17)
    base_bundle = base.build_design(theta_s, theta_r)
    base_eta = base_bundle.offset + base_bundle.X @ base_beta
    int_eta, int_jac = interaction.eta_and_jac(theta_s, theta_r, int_beta)
    if not np.allclose(base_eta, int_eta, atol=1e-12, rtol=1e-12):
        raise AssertionError("W=0 interaction predictor is not exactly nested in SCRM")

    test_beta = int_beta.copy()
    test_beta[interaction.W_slice.start] = 0.37
    _, analytic = interaction.eta_and_jac(theta_s, theta_r, test_beta)
    epsilon = 1e-6
    for index in range(test_beta.size):
        plus = test_beta.copy()
        minus = test_beta.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        eta_plus, _ = interaction.eta_and_jac(theta_s, theta_r, plus)
        eta_minus, _ = interaction.eta_and_jac(theta_s, theta_r, minus)
        numeric = (eta_plus - eta_minus) / (2 * epsilon)
        if not np.allclose(numeric, analytic[:, :, index], atol=2e-7, rtol=2e-6):
            error = float(np.max(np.abs(numeric - analytic[:, :, index])))
            raise AssertionError(f"interaction Jacobian mismatch at parameter {index}: {error}")

    fmap = interaction.build_freemap()
    free = fmap.extract(test_beta)
    roundtrip = fmap.embed(free)
    if not np.allclose(roundtrip, test_beta, atol=1e-12, rtol=1e-12):
        raise AssertionError("interaction constrained/free parameter map does not round-trip")
    if interaction.n_free() != base.n_free() + 1:
        raise AssertionError("interaction parameter count is not SCRM plus one W per item")
    print("interaction audit passed: exact W=0 SCRM nesting, Jacobian, map, and parameter count")


if __name__ == "__main__":
    audit()
