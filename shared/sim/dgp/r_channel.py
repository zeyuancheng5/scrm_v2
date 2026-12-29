"""Backward-compatible aliases for r-only channel helpers."""
from __future__ import annotations

from sim.dgp.channel_attenuation import (
    attenuate_channels,
    simulate_scrm_r_channels,
)


def attenuate_r_channel(params, specs, kappa_r: float):
    return attenuate_channels(params, specs, kappa_s=1.0, kappa_r=kappa_r)


def simulate_scrm_r_kappa(P, m_design, n_design, state_design, seed, *, kappa_r: float = 1.0):
    return simulate_scrm_r_channels(
        P, m_design, n_design, state_design, seed, kappa_s=1.0, kappa_r=kappa_r
    )
