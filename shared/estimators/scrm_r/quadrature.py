"""2D/3D Gauss–Hermite nodes (same convention as scrm.ghnodes_2d)."""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.special import roots_hermitenorm


def ghnodes_2d(cov: float = 0.0, K: int = 21) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray]:
    """
    Probabilists' GH for (Z1,Z2)~N(0,I), then Jackel (2005) map to
    Corr=cov bivariate normal with unit variances. Weights already integrate
    the N(0,1) density (sum ≈ 1 in 1D / 2D).
    """
    theta, weight = roots_hermitenorm(K)
    weight = weight / np.sqrt(2 * np.pi)
    ra = (np.sqrt(1 + cov) + np.sqrt(1 - cov)) / 2
    rb = (np.sqrt(1 + cov) - np.sqrt(1 - cov)) / 2
    th0 = (ra * theta[:, None] + rb * theta).flatten()
    th1 = (rb * theta[:, None] + ra * theta).flatten()
    w = (weight[:, None] * weight).flatten()
    return (th0, th1), w


def ghnodes_3d(
    cov: float = 0.0, K: int = 11
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """
    3D GH for (γ, θ, ξ) with ξ ~ N(0,1) independent of (γ, θ).

    (γ, θ) use the same correlated 2D grid as ghnodes_2d; ξ is an independent
    1D Hermite factor. Total nodes = K^2 * K.
    """
    (th0, th1), w2 = ghnodes_2d(cov=cov, K=K)
    xi, wx = roots_hermitenorm(K)
    wx = wx / np.sqrt(2 * np.pi)
    n2 = th0.shape[0]
    th0_3 = np.repeat(th0, K)
    th1_3 = np.repeat(th1, K)
    th2_3 = np.tile(xi, n2)
    w3 = (w2[:, None] * wx[None, :]).reshape(-1)
    return (th0_3, th1_3, th2_3), w3
