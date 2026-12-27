from __future__ import annotations

import jax
import jax.numpy as jnp

from paceline.core import simulate_steady_state, speed_from_power, total_time


def _flat_route(
    n: int = 10, length_m: float = 200.0
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    lengths = jnp.full((n,), length_m)
    slopes = jnp.zeros((n,))
    winds = jnp.zeros((n,))
    return lengths, slopes, winds


def test_total_time_equals_sum_of_segment_times() -> None:
    lengths, slopes, winds = _flat_route()
    powers = jnp.full((10,), 250.0)
    traj = simulate_steady_state(lengths, slopes, winds, powers)
    assert abs(float(traj.total_time) - float(jnp.sum(traj.times))) < 1e-6


def test_uniform_flat_constant_power_uniform_speed() -> None:
    lengths, slopes, winds = _flat_route()
    powers = jnp.full((10,), 250.0)
    traj = simulate_steady_state(lengths, slopes, winds, powers)
    assert float(jnp.std(traj.speeds)) < 1e-3
    expected_v = float(speed_from_power(250.0, 0.0))
    assert abs(float(traj.speeds[0]) - expected_v) < 1e-3


def test_uphill_segments_take_longer_than_flat() -> None:
    n = 10
    lengths = jnp.full((n,), 200.0)
    powers = jnp.full((n,), 250.0)
    flat_time = float(total_time(lengths, jnp.zeros((n,)), jnp.zeros((n,)), powers))
    climb_time = float(total_time(lengths, jnp.full((n,), 0.04), jnp.zeros((n,)), powers))
    assert climb_time > flat_time


def test_grad_total_time_wrt_mass_positive_on_climb() -> None:
    """A heavier rider takes longer on an uphill at fixed power."""
    n = 8
    lengths = jnp.full((n,), 200.0)
    slopes = jnp.full((n,), 0.05)
    winds = jnp.zeros((n,))
    powers = jnp.full((n,), 200.0)

    def loss(mass: float) -> jnp.ndarray:
        seconds: jnp.ndarray = total_time(lengths, slopes, winds, powers, mass=mass)
        return seconds

    g = float(jax.grad(loss)(75.0))
    assert g > 0


def test_grad_total_time_wrt_cda_positive_on_flat() -> None:
    """Higher CdA makes a flat ride slower (longer)."""
    n = 8
    lengths = jnp.full((n,), 200.0)
    slopes = jnp.zeros((n,))
    winds = jnp.zeros((n,))
    powers = jnp.full((n,), 250.0)

    def loss(cda: float) -> jnp.ndarray:
        seconds: jnp.ndarray = total_time(lengths, slopes, winds, powers, cda=cda)
        return seconds

    g = float(jax.grad(loss)(0.32))
    assert g > 0


def test_per_segment_crr_supported() -> None:
    """Vector ``crr`` (one per segment) drives surface-stratified speeds."""
    lengths, slopes, winds = _flat_route(n=4)
    powers = jnp.full((4,), 250.0)
    crr = jnp.array([0.004, 0.005, 0.012, 0.025])  # smooth → cobble
    traj = simulate_steady_state(lengths, slopes, winds, powers, crr=crr)
    speeds = traj.speeds
    assert float(speeds[0]) > float(speeds[1]) > float(speeds[2]) > float(speeds[3])
