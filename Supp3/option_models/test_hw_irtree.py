from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1] / "shared"))
sys.path.insert(0, str(HERE))

from hw_irtree import HWIRTreeSpec  # noqa: E402


def states(m: int, n: int) -> list[tuple[int, int]]:
    output = []
    for h_count in range(m + 1):
        for w_count in range(n - m + 1):
            if h_count + w_count > 0:
                output.append((h_count + w_count, h_count))
    return sorted(output)


def test_probabilities_and_gradient() -> None:
    spec = HWIRTreeSpec(2, 4, states(2, 4))
    th0 = np.asarray([-1.2, 0.0, 1.1])
    th1 = np.asarray([0.8, -0.3, 1.4])
    beta = np.asarray([-0.4, 0.2, 0.8, 1.1, -0.7, 0.4, 0.6, 0.9])
    eta, jac = spec.eta_and_jac(th0, th1, beta)
    probabilities = softmax(eta, axis=1)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.all(probabilities > 0.0)

    epsilon = 1e-6
    for parameter in range(beta.size):
        plus = beta.copy()
        minus = beta.copy()
        plus[parameter] += epsilon
        minus[parameter] -= epsilon
        eta_plus, _ = spec.eta_and_jac(th0, th1, plus)
        eta_minus, _ = spec.eta_and_jac(th0, th1, minus)
        numerical = (eta_plus - eta_minus) / (2.0 * epsilon)
        assert np.allclose(numerical, jac[:, :, parameter], atol=2e-6, rtol=2e-6)


if __name__ == "__main__":
    test_probabilities_and_gradient()
    print("h-w IRTree probability and gradient checks passed")
