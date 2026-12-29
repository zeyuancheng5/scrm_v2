from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from exact_option_mml import (  # noqa: E402
    item_log_probabilities,
    item_objective,
    nonempty_patterns,
)


def check_gradient(model: str) -> None:
    rng = np.random.default_rng(42)
    patterns = nonempty_patterns(4)
    nodes = np.asarray([-1.0, 0.2, 1.3])
    posterior = rng.uniform(size=(7, 3))
    posterior /= posterior.sum(axis=1, keepdims=True)
    response = rng.integers(0, 15, size=7)
    parameter = rng.normal(size=8)
    if model == "Bo":
        parameter[:4] = np.abs(parameter[:4]) + 0.2
    _, analytic = item_objective(parameter, posterior, response, nodes, patterns, model)
    numerical = np.zeros_like(parameter)
    epsilon = 1e-6
    for index in range(parameter.size):
        plus = parameter.copy()
        minus = parameter.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        numerical[index] = (
            item_objective(plus, posterior, response, nodes, patterns, model)[0]
            - item_objective(minus, posterior, response, nodes, patterns, model)[0]
        ) / (2.0 * epsilon)
    assert np.allclose(analytic, numerical, atol=2e-6, rtol=2e-6)


def test_gradient() -> None:
    check_gradient("Bo")
    check_gradient("MRM")


def test_bo_reparameterization() -> None:
    patterns = nonempty_patterns(4)
    nodes = np.asarray([-1.2, 0.0, 1.4])
    slopes = np.asarray([0.8, -0.6, 1.1, -0.4])
    difficulties = np.asarray([-0.5, 0.7, 1.2, -1.0])
    parameter = np.r_[slopes, -slopes * difficulties]
    actual = item_log_probabilities(parameter, nodes, patterns, "Bo")
    eta = np.asarray(
        [patterns @ (slopes * (node - difficulties)) for node in nodes]
    )
    expected = eta - np.log(np.exp(eta).sum(axis=1, keepdims=True))
    assert np.allclose(actual, expected)


if __name__ == "__main__":
    test_gradient()
    test_bo_reparameterization()
    print("exact-option MML gradient check passed")
