from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from paceline.core import normalized_power, power_required, speed_from_power


def test_flat_no_wind_250w_is_around_37kmh() -> None:
    """Sanity bench: trained amateur on a flat road, 250 W pedal, ≈ 37 km/h."""
    v = float(speed_from_power(power=250.0, slope=0.0))
    kmh = v * 3.6
    assert 35.0 < kmh < 40.0, f"got {kmh:.2f} km/h"


def test_speed_to_power_roundtrip() -> None:
    for power in [100.0, 200.0, 300.0, 400.0]:
        v = float(speed_from_power(power=power, slope=0.0))
        p_back = float(power_required(v, slope=0.0))
        assert abs(p_back - power) < 1.0


def test_uphill_costs_more_than_flat() -> None:
    p_flat = float(power_required(8.0, slope=0.0))
    p_climb = float(power_required(8.0, slope=0.05))
    assert p_climb > p_flat + 100  # 5% adds m*g*sin*v ≈ 290 W


def test_headwind_costs_more_than_still_air() -> None:
    p_still = float(power_required(10.0, slope=0.0, wind_along=0.0))
    p_headwind = float(power_required(10.0, slope=0.0, wind_along=5.0))
    assert p_headwind > p_still


def test_tailwind_costs_less() -> None:
    p_still = float(power_required(10.0, slope=0.0, wind_along=0.0))
    p_tail = float(power_required(10.0, slope=0.0, wind_along=-3.0))
    assert p_tail < p_still


def test_power_monotonic_in_speed() -> None:
    speeds = jnp.linspace(2.0, 20.0, 50)
    powers = power_required(speeds, slope=0.0)
    assert bool(jnp.all(jnp.diff(powers) > 0))


def test_vectorized_input() -> None:
    speeds = jnp.array([5.0, 10.0, 15.0])
    slopes = jnp.array([0.0, 0.02, -0.02])
    out = power_required(speeds, slopes)
    assert out.shape == speeds.shape
    assert bool(jnp.all(jnp.isfinite(out)))


def test_aero_drag_uses_signed_air_speed() -> None:
    p = float(power_required(5.0, slope=0.0, wind_along=-15.0))
    assert p < float(power_required(5.0, slope=0.0, wind_along=0.0))


def test_grad_power_wrt_mass_uphill_positive() -> None:
    """Heavier rider needs more power on a climb (∂P/∂m > 0)."""
    g = float(jax.grad(power_required, argnums=3)(8.0, 0.05, 0.0, 75.0))
    assert g > 0


def test_grad_power_wrt_cda_positive() -> None:
    """Higher aero drag area → more power at speed (∂P/∂CdA > 0)."""
    g = float(jax.grad(power_required, argnums=5)(10.0, 0.0, 0.0, 75.0, 0.005, 0.32))
    assert g > 0


def test_grad_speed_wrt_power_positive() -> None:
    """More power → faster on flat (∂v/∂P > 0)."""
    g = float(jax.grad(speed_from_power, argnums=0)(250.0, 0.0))
    assert g > 0


def test_grad_speed_wrt_cda_negative_on_flat() -> None:
    """Higher CdA → slower at fixed power on flat (∂v/∂CdA < 0)."""
    g = float(jax.grad(speed_from_power, argnums=5)(250.0, 0.0, 0.0, 75.0, 0.005, 0.32))
    assert g < 0


def test_normalized_power_constant_series_equals_mean() -> None:
    p = jnp.full((600,), 200.0)
    np_value = float(normalized_power(p))
    assert abs(np_value - 200.0) < 1e-3


def test_normalized_power_punishes_variability() -> None:
    """For equal mean, a spiky series has higher NP than a steady one."""
    steady = jnp.full((600,), 200.0)
    spiky = jnp.where(jnp.arange(600) % 60 < 30, 100.0, 300.0)
    assert float(normalized_power(spiky)) > float(normalized_power(steady))


def test_jit_caches_across_calls() -> None:
    """Second call shouldn't re-trace — value identical, runs cleanly."""
    a = float(power_required(10.0, 0.02))
    b = float(power_required(10.0, 0.02))
    assert a == b
    assert np.isfinite(a)
