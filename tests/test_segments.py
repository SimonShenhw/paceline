from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from paceline.data import derive_segments, haversine_m, initial_bearing_deg


def _synthetic_ride(
    n: int = 200,
    *,
    step_m: float = 10.0,
    grade: float = 0.0,
    start_lat: float = 40.0,
    start_lon: float = -105.0,
) -> pd.DataFrame:
    """Generate a synthetic eastward ride at ``step_m`` per second."""
    deg_per_m_lon = 1.0 / (111_320.0 * np.cos(np.radians(start_lat)))
    lons = start_lon + step_m * deg_per_m_lon * np.arange(n)
    lats = np.full(n, start_lat)
    alt = grade * step_m * np.arange(n)
    t0 = datetime(2025, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    ts = [t0 + timedelta(seconds=i) for i in range(n)]
    return pd.DataFrame(
        {
            "position_lat": lats,
            "position_lon": lons,
            "altitude": alt,
            "speed": np.full(n, step_m),
            "power": np.full(n, 200.0),
        },
        index=pd.DatetimeIndex(ts, name="timestamp"),
    )


def test_haversine_known_distance() -> None:
    """Boulder, CO → Denver, CO is ~38 km."""
    d = float(haversine_m(40.0150, -105.2705, 39.7392, -104.9903))
    assert 35_000 < d < 42_000


def test_haversine_zero_distance() -> None:
    d = float(haversine_m(40.0, -105.0, 40.0, -105.0))
    assert d < 1e-6


def test_haversine_vectorized() -> None:
    """Same haversine call works on vector inputs and returns an ndarray."""
    lat1 = np.array([40.0, 40.0])
    lon1 = np.array([-105.0, -105.0])
    lat2 = np.array([41.0, 40.0])
    lon2 = np.array([-105.0, -105.0])
    d = haversine_m(lat1, lon1, lat2, lon2)
    assert d.shape == (2,)
    assert d[0] > 100_000  # 1 deg lat ≈ 111 km
    assert d[1] < 1e-6


@pytest.mark.parametrize(
    "lat2, lon2, expected",
    [
        (41.0, -105.0, 0.0),    # due north
        (40.0, -104.0, 90.0),   # due east
        (39.0, -105.0, 180.0),  # due south
        (40.0, -106.0, 270.0),  # due west
    ],
)
def test_initial_bearing_cardinal_directions(
    lat2: float, lon2: float, expected: float
) -> None:
    b = initial_bearing_deg(40.0, -105.0, lat2, lon2)
    assert abs((b - expected + 540) % 360 - 180) < 0.5


def test_derive_segments_length_close_to_target() -> None:
    ride = _synthetic_ride(n=200, step_m=10.0)  # ~2 km total
    seg = derive_segments(ride, target_length_m=200.0)
    assert len(seg) == 10
    lengths = seg["length_m"].to_numpy()
    assert np.all(np.abs(lengths - 200.0) < 30.0)


def test_derive_segments_total_length_preserved() -> None:
    ride = _synthetic_ride(n=200, step_m=10.0)
    seg = derive_segments(ride, target_length_m=200.0)
    expected_total = 199 * 10.0  # n-1 inter-point gaps
    assert abs(float(seg["length_m"].sum()) - expected_total) < expected_total * 0.01


def test_derive_segments_recovers_grade_on_climb() -> None:
    ride = _synthetic_ride(n=200, step_m=10.0, grade=0.05)
    seg = derive_segments(ride, target_length_m=200.0)
    assert abs(float(seg["slope"].mean()) - 0.05) < 0.005


def test_derive_segments_eastward_bearing_is_90() -> None:
    ride = _synthetic_ride(n=200, step_m=10.0)
    seg = derive_segments(ride, target_length_m=200.0)
    assert abs(float(seg["bearing_deg"].mean()) - 90.0) < 1.0


def test_derive_segments_default_surface() -> None:
    ride = _synthetic_ride(n=50, step_m=10.0)
    seg = derive_segments(ride, target_length_m=200.0)
    assert (seg["surface"] == "asphalt_smooth").all()


def test_derive_segments_aggregates_sensors() -> None:
    ride = _synthetic_ride(n=200, step_m=10.0)
    seg = derive_segments(ride, target_length_m=200.0)
    assert "mean_power" in seg.columns
    assert "mean_speed" in seg.columns
    assert (seg["mean_power"] - 200.0).abs().max() < 1e-9


def test_derive_segments_short_ride_returns_one_row() -> None:
    ride = _synthetic_ride(n=10, step_m=10.0)  # 90 m total
    seg = derive_segments(ride, target_length_m=200.0)
    assert len(seg) == 1


def test_derive_segments_empty_or_missing_columns() -> None:
    assert derive_segments(pd.DataFrame()).empty
    assert derive_segments(pd.DataFrame({"foo": [1, 2, 3]})).empty
