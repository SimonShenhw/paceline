"""Steady-state cycling power model (Martin et al., 1998).

NumPy implementation for Phase 0 / 1. Migrate to JAX in Phase 2 once
``numpyro`` calibration needs autodiff through the forward solve.

Reference: Martin, J.C. et al. (1998) "Validation of a Mathematical Model
for Road Cycling Power." J. Appl. Biomech. 14(3):276-291.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from paceline.core.constants import (
    AIR_DENSITY_SEA_LEVEL,
    DRIVETRAIN_EFFICIENCY,
    GRAVITY,
)


def power_required(
    v: ArrayLike,
    slope: ArrayLike,
    wind_along: ArrayLike = 0.0,
    mass: float = 75.0,
    crr: ArrayLike = 0.005,
    cda: ArrayLike = 0.32,
    rho: float = AIR_DENSITY_SEA_LEVEL,
    drivetrain_eff: float = DRIVETRAIN_EFFICIENCY,
) -> NDArray[np.float64]:
    """Power at the pedals to hold ground speed ``v`` (m/s).

    ``slope`` is the road grade as a fraction (rise/run); small-angle
    approximation is **not** used.

    ``wind_along`` is wind component along the direction of travel: positive
    = headwind, negative = tailwind, m/s.
    """
    v = np.asarray(v, dtype=np.float64)
    slope = np.asarray(slope, dtype=np.float64)
    wind_along = np.asarray(wind_along, dtype=np.float64)

    theta = np.arctan(slope)
    v_air = v + wind_along

    f_roll = np.asarray(crr) * mass * GRAVITY * np.cos(theta)
    f_aero = 0.5 * rho * np.asarray(cda) * v_air * np.abs(v_air)
    f_grav = mass * GRAVITY * np.sin(theta)

    p_wheel = (f_roll + f_aero + f_grav) * v
    return np.asarray(p_wheel / drivetrain_eff, dtype=np.float64)


def speed_from_power(
    power: float,
    slope: float,
    wind_along: float = 0.0,
    mass: float = 75.0,
    crr: float = 0.005,
    cda: float = 0.32,
    rho: float = AIR_DENSITY_SEA_LEVEL,
    drivetrain_eff: float = DRIVETRAIN_EFFICIENCY,
    *,
    v_lo: float = 0.1,
    v_hi: float = 30.0,
    tol: float = 1e-4,
    max_iter: int = 100,
) -> float:
    """Invert the power model: ground speed (m/s) for a given pedal power.

    Bracketed bisection. Power is monotonic in ``v`` for forward motion, so
    a single root exists in ``[v_lo, v_hi]`` whenever the rider can sustain
    the gradient at all (otherwise raises).
    """
    def residual(v: float) -> float:
        return float(power_required(v, slope, wind_along, mass, crr, cda, rho, drivetrain_eff)) - power

    f_lo = residual(v_lo)
    f_hi = residual(v_hi)
    if f_lo * f_hi > 0:
        raise ValueError(
            f"power={power} W not bracketed in v=[{v_lo},{v_hi}] m/s on slope={slope}"
        )

    lo, hi = v_lo, v_hi
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = residual(mid)
        if abs(f_mid) < tol or (hi - lo) < tol:
            return mid
        if f_lo * f_mid < 0:
            hi = mid
        else:
            lo = mid
            f_lo = f_mid
    return 0.5 * (lo + hi)
