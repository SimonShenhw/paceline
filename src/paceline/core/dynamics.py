"""Segment-wise steady-state trajectory simulator.

Given a route as a sequence of segments (length, slope, headwind) and a
power profile (one constant power per segment), compute the resulting
times and ground speeds. End-to-end JAX, so gradients of total time
w.r.t. ``crr``, ``cda``, ``mass`` flow back — that's the likelihood
backbone used by the Phase-2 NumPyro calibration.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from paceline.core.constants import AIR_DENSITY_SEA_LEVEL, DRIVETRAIN_EFFICIENCY
from paceline.core.physics import speed_from_power


class Trajectory(NamedTuple):
    speeds: Array  # (n,) m/s, one per segment
    times: Array  # (n,) seconds spent in each segment
    total_time: Array  # scalar, sum of segment times


@jax.jit
def simulate_steady_state(
    lengths: ArrayLike,
    slopes: ArrayLike,
    wind_along: ArrayLike,
    powers: ArrayLike,
    mass: ArrayLike = 75.0,
    crr: ArrayLike = 0.005,
    cda: ArrayLike = 0.32,
    rho: ArrayLike = AIR_DENSITY_SEA_LEVEL,
    drivetrain_eff: ArrayLike = DRIVETRAIN_EFFICIENCY,
) -> Trajectory:
    """Solve each segment independently for its equilibrium speed.

    All segment-axis arrays must share the same length ``n``. Rider
    parameters are scalars (or scalar-broadcastable arrays) shared across
    segments — surface-stratified ``crr`` is supported by passing a
    per-segment vector.
    """
    lengths = jnp.asarray(lengths)
    slopes = jnp.asarray(slopes)
    wind_along = jnp.asarray(wind_along)
    powers = jnp.asarray(powers)
    crr = jnp.broadcast_to(jnp.asarray(crr), lengths.shape)
    cda = jnp.broadcast_to(jnp.asarray(cda), lengths.shape)

    def per_segment(p: Array, s: Array, w: Array, c_rr: Array, c_da: Array) -> Array:
        speed: Array = speed_from_power(p, s, w, mass, c_rr, c_da, rho, drivetrain_eff)
        return speed

    speeds = jax.vmap(per_segment)(powers, slopes, wind_along, crr, cda)
    times = lengths / speeds
    return Trajectory(speeds=speeds, times=times, total_time=jnp.sum(times))


@jax.jit
def total_time(
    lengths: ArrayLike,
    slopes: ArrayLike,
    wind_along: ArrayLike,
    powers: ArrayLike,
    mass: ArrayLike = 75.0,
    crr: ArrayLike = 0.005,
    cda: ArrayLike = 0.32,
) -> Array:
    """Scalar wrapper: total ride time only. Cheap when you just need a
    differentiable objective.
    """
    trajectory: Trajectory = simulate_steady_state(
        lengths, slopes, wind_along, powers, mass, crr, cda
    )
    return trajectory.total_time
