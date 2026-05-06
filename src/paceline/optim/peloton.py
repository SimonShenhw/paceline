"""N-rider paceline rotation as a linear program.

Decision variable: ``position_shares[i, s, p]`` — the fraction of segment
``s`` during which rider ``i`` is at paceline position ``p`` (1 = leader,
2 = drafting at 0.65× CdA, 3 = 0.55×, 4+ = 0.50×; Blocken 2013).

Constraints make the per-segment ``position_shares`` slice doubly
stochastic over (rider, position):

* Each rider is somewhere:    ``Σ_p pos[i, s, p] = 1``  for every (i, s)
* Each position is filled:    ``Σ_i pos[i, s, p] = 1``  for every (s, p)

By Birkhoff–von Neumann any doubly stochastic matrix is a convex
combination of permutation matrices, so the continuous LP solution is
always realizable as a time-share over physical rotation patterns.

Per-rider per-segment power is the position-weighted physics:

    P[i, s] = Σ_p pos[i, s, p] · power_required(v[s], slope[s], wind[s],
                                                 m[i], Crr[i], CdA[i] · f_p)

Affine in ``pos``. Total energy is affine; min-max (energy / CP_i) is
LP via epigraph form. Group speed ``v[s]`` is fixed input — peloton
coherence treated as a hard constraint, so v stays out of the
optimization.

For N=2 with the default factors ``{1: 1.0, 2: 0.65}`` the LP collapses
to the previous "pull fraction" formulation; existing callers keep
working.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cvxpy as cp
import numpy as np

from paceline.core.physics import power_required
from paceline.optim.drafting import DRAFT_FACTOR_BY_POSITION, draft_factor_for_position

ObjectiveName = Literal["min_max_cp_margin", "min_max_energy", "min_total_energy"]


@dataclass(frozen=True)
class Rider:
    name: str
    mass: float          # kg
    cda: float           # m^2
    crr: float           # rolling resistance coefficient
    cp: float = 250.0    # critical power, W


@dataclass(frozen=True)
class PelotonPlan:
    riders: list[Rider]
    position_shares: np.ndarray  # (n_riders, n_segments, n_positions)
    pull_fractions: np.ndarray   # (n_riders, n_segments) = position_shares[:, :, 0]
    avg_powers_w: np.ndarray     # (n_riders, n_segments)
    segment_times_s: np.ndarray  # (n_segments,)
    energies_kj: np.ndarray      # (n_riders,)
    cp_margins: np.ndarray       # (n_riders,) avg-power / CP across whole ride
    total_time_s: float
    objective: ObjectiveName
    draft_factors: list[float]   # length n_positions, position 1 → factors[0]


def _resolve_draft_factors(
    n_positions: int,
    follower_factor: float | None,
    draft_factors: dict[int, float] | None,
) -> list[float]:
    overrides: dict[int, float] = {}
    if draft_factors is not None:
        overrides.update(draft_factors)
    if follower_factor is not None:
        if 2 in overrides and overrides[2] != follower_factor:
            raise ValueError("follower_factor conflicts with draft_factors[2]")
        overrides[2] = follower_factor
    return [
        overrides.get(p, draft_factor_for_position(p))
        for p in range(1, n_positions + 1)
    ]


def _power_table(
    riders: list[Rider],
    speeds: np.ndarray,
    slopes: np.ndarray,
    winds: np.ndarray,
    factors: list[float],
) -> np.ndarray:
    """Pre-compute ``P[i, s, p]`` for each (rider, segment, position)."""
    n_r, n_s, n_p = len(riders), int(speeds.shape[0]), len(factors)
    out = np.zeros((n_r, n_s, n_p))
    for i, r in enumerate(riders):
        for p_idx, f in enumerate(factors):
            for s in range(n_s):
                out[i, s, p_idx] = float(
                    power_required(
                        speeds[s], slopes[s], winds[s], r.mass, r.crr, r.cda * f
                    )
                )
    return out


def optimize_pulls(
    riders: list[Rider],
    lengths: np.ndarray,
    slopes: np.ndarray,
    winds: np.ndarray,
    group_speed: np.ndarray,
    *,
    follower_factor: float | None = None,
    draft_factors: dict[int, float] | None = None,
    objective: ObjectiveName = "min_max_cp_margin",
    solver: str | None = None,
) -> PelotonPlan:
    """LP for paceline-position assignment in an N-rider rotation.

    All segment-axis arrays must share length ``n_segments``.
    ``group_speed`` is in m/s. ``follower_factor`` is a backward-compat
    alias that overrides position 2's drag factor (default 0.65 from
    Blocken 2013); ``draft_factors`` is a more general override mapping
    1-indexed position → factor.
    """
    if len(riders) < 2:
        raise ValueError("optimize_pulls needs at least 2 riders")

    n_r = len(riders)
    n_s = int(lengths.shape[0])
    n_p = n_r

    lengths = np.asarray(lengths, dtype=float)
    slopes = np.asarray(slopes, dtype=float)
    winds = np.asarray(winds, dtype=float)
    speeds = np.asarray(group_speed, dtype=float)
    for arr, name in [(slopes, "slopes"), (winds, "winds"), (speeds, "group_speed")]:
        if arr.shape != (n_s,):
            raise ValueError(f"{name} shape {arr.shape} != ({n_s},)")
    if (speeds <= 0).any():
        raise ValueError("group_speed must be strictly positive")

    factors = _resolve_draft_factors(n_p, follower_factor, draft_factors)
    p_table = _power_table(riders, speeds, slopes, winds, factors)
    t_seg = lengths / speeds
    total_time = float(np.sum(t_seg))

    # One CVX matrix per position keeps the formulation 2-D for solver
    # internals while expressing the same 3-D model.
    pos_vars = [cp.Variable((n_r, n_s), nonneg=True) for _ in range(n_p)]

    constraints: list[cp.Constraint] = []
    for v in pos_vars:
        constraints.append(v <= 1.0)
    # Each rider is somewhere per segment
    rider_total = pos_vars[0]
    for v in pos_vars[1:]:
        rider_total = rider_total + v
    constraints.append(rider_total == 1.0)
    # Each position is filled by one rider per segment
    for p_idx, v in enumerate(pos_vars):
        constraints.append(cp.sum(v, axis=0) == 1.0)

    avg_p_expr = sum(
        cp.multiply(pos_vars[p_idx], p_table[:, :, p_idx])
        for p_idx in range(n_p)
    )
    energies_expr = avg_p_expr @ t_seg

    cps = np.array([r.cp for r in riders], dtype=float)
    if objective == "min_max_cp_margin":
        ratios = energies_expr / (cps * total_time)
        prob = cp.Problem(cp.Minimize(cp.max(ratios)), constraints)
    elif objective == "min_max_energy":
        prob = cp.Problem(cp.Minimize(cp.max(energies_expr)), constraints)
    elif objective == "min_total_energy":
        prob = cp.Problem(cp.Minimize(cp.sum(energies_expr)), constraints)
    else:
        raise ValueError(f"unknown objective {objective!r}")

    prob.solve(solver=solver)
    if prob.status not in {"optimal", "optimal_inaccurate"}:
        raise RuntimeError(f"CVXPY status {prob.status}")

    pos_vals = np.stack(
        [np.asarray(v.value, dtype=float) for v in pos_vars], axis=2
    )  # (n_r, n_s, n_p)
    avg_p_vals = np.sum(pos_vals * p_table, axis=2)
    energies_vals = avg_p_vals @ t_seg
    margins = energies_vals / (cps * total_time)

    return PelotonPlan(
        riders=list(riders),
        position_shares=pos_vals,
        pull_fractions=pos_vals[:, :, 0],
        avg_powers_w=avg_p_vals,
        segment_times_s=t_seg,
        energies_kj=energies_vals / 1000.0,
        cp_margins=margins,
        total_time_s=total_time,
        objective=objective,
        draft_factors=factors,
    )
