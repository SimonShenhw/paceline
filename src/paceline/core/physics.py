"""Steady-state cycling power model (Martin et al., 1998), JAX-backed.

The forward map ``power_required(v, ...)`` is closed-form. The inverse
``speed_from_power(P, ...)`` is solved by a fixed-iteration Newton step so
the whole pipeline is autodiff-friendly — gradients w.r.t. ``mass``, ``crr``,
``cda``, ``slope``, and ``wind_along`` all flow through.

Reference: Martin, J.C. et al. (1998) "Validation of a Mathematical Model
for Road Cycling Power." J. Appl. Biomech. 14(3):276-291.
"""

from __future__ import annotations

from typing import cast

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from paceline.core.constants import (
    AIR_DENSITY_SEA_LEVEL,
    DRIVETRAIN_EFFICIENCY,
    GRAVITY,
)


@jax.jit
def power_required(
    v: ArrayLike,
    slope: ArrayLike,
    wind_along: ArrayLike = 0.0,
    mass: ArrayLike = 75.0,
    crr: ArrayLike = 0.005,
    cda: ArrayLike = 0.32,
    rho: ArrayLike = AIR_DENSITY_SEA_LEVEL,
    drivetrain_eff: ArrayLike = DRIVETRAIN_EFFICIENCY,
) -> Array:
    """Power at the pedals (W) to hold ground speed ``v`` (m/s).

    ``slope`` is the road grade as a fraction (rise/run). ``wind_along`` is
    the wind component along the direction of travel: positive = headwind,
    negative = tailwind, m/s. ``v_air * |v_air|`` keeps the aero term signed,
    so a strong tailwind correctly reduces (or reverses) the drag term.
    """
    v = jnp.asarray(v)
    slope = jnp.asarray(slope)
    wind_along = jnp.asarray(wind_along)

    theta = jnp.arctan(slope)
    v_air = v + wind_along

    f_roll = crr * mass * GRAVITY * jnp.cos(theta)
    f_aero = 0.5 * rho * cda * v_air * jnp.abs(v_air)
    f_grav = mass * GRAVITY * jnp.sin(theta)

    p_wheel = (f_roll + f_aero + f_grav) * v
    return cast(Array, p_wheel / drivetrain_eff)


@jax.jit
def speed_from_power(
    power: ArrayLike,
    slope: ArrayLike,
    wind_along: ArrayLike = 0.0,
    mass: ArrayLike = 75.0,
    crr: ArrayLike = 0.005,
    cda: ArrayLike = 0.32,
    rho: ArrayLike = AIR_DENSITY_SEA_LEVEL,
    drivetrain_eff: ArrayLike = DRIVETRAIN_EFFICIENCY,
) -> Array:
    """Invert the power model: ground speed (m/s) for a given pedal power.

    Fixed-count Newton iteration. ``power_required(v)`` is non-monotonic
    on steep downhills — it has a minimum at ``v = sqrt(-(F_roll+F_grav) /
    (3 * 0.5 * rho * CdA))`` past which it increases again. The initial
    guess ``v0 = 25 m/s`` puts us safely to the right of the minimum for
    any physically meaningful slope (max around 12 m/s at -10%), so
    Newton always descends into the right basin. Gradients flow through
    the unrolled iteration.
    """
    power = jnp.asarray(power)

    def residual(v: Array) -> Array:
        modeled: Array = power_required(v, slope, wind_along, mass, crr, cda, rho, drivetrain_eff)
        return modeled - power

    d_residual = jax.grad(residual)

    def step(v: Array, _: None) -> tuple[Array, None]:
        v_next = v - residual(v) / d_residual(v)
        v_next = jnp.maximum(v_next, 1e-3)  # keep solver in the physical branch
        return v_next, None

    v0 = jnp.asarray(25.0)
    v_final, _ = jax.lax.scan(step, v0, None, length=25)
    return v_final


@jax.jit
def normalized_power(power_series_1hz: ArrayLike) -> Array:
    """Coggan's Normalized Power on 1 Hz pedal-power samples.

    4th-root of the mean of the 4th-power of a 30-second rolling mean —
    the standard severity proxy used in cycling. Assumes 1 Hz sampling
    (Garmin / Wahoo / Strava default); resample first if your source is
    at another rate.
    """
    p = jnp.asarray(power_series_1hz)
    kernel = jnp.full((30,), 1.0 / 30.0)
    rolled = jnp.convolve(p, kernel, mode="valid")
    return jnp.power(jnp.mean(jnp.power(rolled, 4)), 0.25)
