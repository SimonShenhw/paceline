"""Drafting drag factors for cycling pelotons.

Reference: Blocken, B. et al. (2013) "Aerodynamic drag in cycling pelotons:
New insights by CFD simulation and wind tunnel testing." J. Wind Eng.
Ind. Aerodyn. The 2-rider tandem result is the cleanest signal — drag on
the trailing rider drops to roughly 0.65× of the lead. Larger pelotons
exhibit roughly monotonic decrease; the table below is a convenient
shorthand and not a fitted curve.
"""

from __future__ import annotations

LEADER_FACTOR: float = 1.0
DEFAULT_FOLLOWER_FACTOR: float = 0.65

DRAFT_FACTOR_BY_POSITION: dict[int, float] = {
    1: 1.00,
    2: 0.65,
    3: 0.55,
    4: 0.50,
}


def draft_factor_for_position(position: int) -> float:
    """Effective CdA multiplier for a rider at ``position`` (1 = leader)."""
    if position < 1:
        raise ValueError("position is 1-indexed (1 = leader)")
    return DRAFT_FACTOR_BY_POSITION.get(position, 0.50)
