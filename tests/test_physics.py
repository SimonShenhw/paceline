from __future__ import annotations

import numpy as np
import pytest

from paceline.core import power_required, speed_from_power


def test_flat_no_wind_250w_is_around_37kmh() -> None:
    """Sanity bench: trained amateur on a flat road, 250 W pedal, ≈ 37 km/h."""
    v = speed_from_power(power=250.0, slope=0.0)
    kmh = v * 3.6
    assert 35.0 < kmh < 40.0, f"got {kmh:.2f} km/h"


def test_speed_to_power_roundtrip() -> None:
    for power in [100.0, 200.0, 300.0, 400.0]:
        v = speed_from_power(power=power, slope=0.0)
        p_back = float(power_required(v, slope=0.0))
        assert abs(p_back - power) < 0.5


def test_uphill_costs_more_than_flat() -> None:
    p_flat = float(power_required(8.0, slope=0.0))
    p_climb = float(power_required(8.0, slope=0.05))
    assert p_climb > p_flat + 100  # climbing 5% adds ~ m*g*sin*v ≈ 290 W


def test_headwind_costs_more_than_still_air() -> None:
    p_still = float(power_required(10.0, slope=0.0, wind_along=0.0))
    p_headwind = float(power_required(10.0, slope=0.0, wind_along=5.0))
    assert p_headwind > p_still


def test_tailwind_costs_less() -> None:
    p_still = float(power_required(10.0, slope=0.0, wind_along=0.0))
    p_tail = float(power_required(10.0, slope=0.0, wind_along=-3.0))
    assert p_tail < p_still


def test_power_monotonic_in_speed() -> None:
    speeds = np.linspace(2.0, 20.0, 50)
    powers = power_required(speeds, slope=0.0)
    assert np.all(np.diff(powers) > 0)


def test_vectorized_input() -> None:
    speeds = np.array([5.0, 10.0, 15.0])
    slopes = np.array([0.0, 0.02, -0.02])
    out = power_required(speeds, slopes)
    assert out.shape == speeds.shape
    assert np.all(np.isfinite(out))


def test_unbracketable_power_raises() -> None:
    with pytest.raises(ValueError):
        speed_from_power(power=10.0, slope=0.20)  # 10W can't climb 20%


def test_aero_drag_uses_signed_air_speed() -> None:
    """Strong tailwind faster than rider should *push* (negative aero drag)."""
    p = float(power_required(5.0, slope=0.0, wind_along=-15.0))
    assert p < float(power_required(5.0, slope=0.0, wind_along=0.0))
