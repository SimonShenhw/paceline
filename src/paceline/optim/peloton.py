"""Two-rider paceline rotation as a linear program.

Decision variable: ``pull_fractions[i, s]`` — share of segment ``s``
during which rider ``i`` is leading at full drag. The complement is
spent at ``follower_factor × CdA`` (drafting). Constraints: pulls sum
to one per segment, both endpoints in ``[0, 1]``. Objective: minimize
the worst rider's average-power-to-CP ratio (epigraph form, LP).

Group speed is taken as given per segment — peloton coherence is a
hard constraint, so v[s] is shared across riders. Phase 5 can promote
``v[s]`` to a decision (becomes non-convex; SCS or piecewise-linear
relaxation territory).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cvxpy as cp
import numpy as np

from paceline.core.physics import power_required
from paceline.optim.drafting import DEFAULT_FOLLOWER_FACTOR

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
    pull_fractions: np.ndarray   # (n_riders, n_segments)
    avg_powers_w: np.ndarray     # (n_riders, n_segments) average power per segment
    segment_times_s: np.ndarray  # (n_segments,)
    energies_kj: np.ndarray      # (n_riders,) total mechanical energy
    cp_margins: np.ndarray       # (n_riders,) avg-power / CP across the whole ride
    total_time_s: float
    objective: ObjectiveName


def _power_table(
    riders: list[Rider],
    speeds: np.ndarray,
    slopes: np.ndarray,
    winds: np.ndarray,
    cda_factor: float,
) -> np.ndarray:
    """Per-rider, per-segment power at a given CdA multiplier."""
    n_r, n_s = len(riders), speeds.shape[0]
    out = np.zeros((n_r, n_s))
    for i, r in enumerate(riders):
        for s in range(n_s):
            out[i, s] = float(
                power_required(
                    speeds[s], slopes[s], winds[s], r.mass, r.crr, r.cda * cda_factor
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
    follower_factor: float = DEFAULT_FOLLOWER_FACTOR,
    objective: ObjectiveName = "min_max_cp_margin",
    solver: str | None = None,
) -> PelotonPlan:
    """LP for pull allocation in a 2-rider paceline.

    All segment-axis arrays must share length ``n_segments``. ``group_speed``
    is in m/s. ``follower_factor`` is the fraction of the leader's aero
    drag that the trailing rider experiences (Blocken 2013 default 0.65).
    """
    if len(riders) < 2:
        raise ValueError("optimize_pulls needs at least 2 riders")

    n_r = len(riders)
    n_s = int(lengths.shape[0])
    lengths = np.asarray(lengths, dtype=float)
    slopes = np.asarray(slopes, dtype=float)
    winds = np.asarray(winds, dtype=float)
    speeds = np.asarray(group_speed, dtype=float)
    for arr, name in [(slopes, "slopes"), (winds, "winds"), (speeds, "group_speed")]:
        if arr.shape != (n_s,):
            raise ValueError(f"{name} shape {arr.shape} != ({n_s},)")
    if (speeds <= 0).any():
        raise ValueError("group_speed must be strictly positive")

    t_seg = lengths / speeds
    total_time = float(np.sum(t_seg))

    p_lead = _power_table(riders, speeds, slopes, winds, cda_factor=1.0)
    p_draft = _power_table(riders, speeds, slopes, winds, cda_factor=follower_factor)
    p_diff = p_lead - p_draft  # drag-clearing cost of being at the front

    pull = cp.Variable((n_r, n_s), nonneg=True)
    avg_p = cp.multiply(pull, p_diff) + p_draft       # (n_r, n_s)
    energies = avg_p @ t_seg                            # (n_r,)

    constraints: list[cp.Constraint] = [
        pull <= 1.0,
        cp.sum(pull, axis=0) == 1.0,
    ]

    cps = np.array([r.cp for r in riders], dtype=float)
    if objective == "min_max_cp_margin":
        ratios = energies / (cps * total_time)
        prob = cp.Problem(cp.Minimize(cp.max(ratios)), constraints)
    elif objective == "min_max_energy":
        prob = cp.Problem(cp.Minimize(cp.max(energies)), constraints)
    elif objective == "min_total_energy":
        prob = cp.Problem(cp.Minimize(cp.sum(energies)), constraints)
    else:
        raise ValueError(f"unknown objective {objective!r}")

    prob.solve(solver=solver)
    if prob.status not in {"optimal", "optimal_inaccurate"}:
        raise RuntimeError(f"CVXPY status {prob.status}")

    pull_val = np.asarray(pull.value, dtype=float)
    avg_p_val = pull_val * p_diff + p_draft
    energies_val = avg_p_val @ t_seg
    margins = energies_val / (cps * total_time)

    return PelotonPlan(
        riders=list(riders),
        pull_fractions=pull_val,
        avg_powers_w=avg_p_val,
        segment_times_s=t_seg,
        energies_kj=energies_val / 1000.0,
        cp_margins=margins,
        total_time_s=total_time,
        objective=objective,
    )
