"""Item designs for complex simulation conditions (ρ≡0)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from estimators.scrm_r.data import load_empirical, slice_unit, state_builder


@dataclass(frozen=True)
class Design:
    name: str
    m_design: Tuple[int, ...]
    n_design: Tuple[int, ...]
    note: str = ""

    @property
    def N(self) -> int:
        return len(self.m_design)

    def state_design(self):
        return [state_builder(int(m), int(n)) for m, n in zip(self.m_design, self.n_design)]


def homo(N: int, m: int, n: int, name: Optional[str] = None) -> Design:
    return Design(
        name=name or f"homo_N{N}_m{m}n{n}",
        m_design=tuple([m] * N),
        n_design=tuple([n] * N),
        note=f"homogeneous m={m}, n={n}",
    )


def empirical_unit(unit: str) -> Design:
    P0, _, m, n, sd, ri = load_empirical()
    _, N, m, n, _, _ = slice_unit(P0, m, n, sd, ri, unit)
    return Design(
        name=f"emp_{unit}",
        m_design=tuple(int(x) for x in m),
        n_design=tuple(int(x) for x in n),
        note=f"empirical {unit} (m,n) pattern",
    )


def mixed_mamc(N: int = 16) -> Design:
    """Alternating (2,4)/(3,5)/(2,5)/(3,4) — heterogeneous MAMC."""
    patterns = [(2, 4), (3, 5), (2, 5), (3, 4)]
    m_list, n_list = [], []
    for i in range(N):
        m, n = patterns[i % len(patterns)]
        m_list.append(m)
        n_list.append(n)
    return Design(
        name=f"mixed_N{N}",
        m_design=tuple(m_list),
        n_design=tuple(n_list),
        note="cycling (2,4)/(3,5)/(2,5)/(3,4)",
    )


def all_complex_designs() -> List[Design]:
    return [
        homo(12, 2, 4),
        homo(12, 3, 5),
        homo(20, 2, 4, name="homo_N20_m2n4"),
        mixed_mamc(16),
        empirical_unit("Unit1"),
        empirical_unit("Unit2"),
    ]
