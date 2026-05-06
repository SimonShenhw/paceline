from __future__ import annotations

import json
from datetime import datetime, timezone

import httpx
import numpy as np
import pandas as pd
import pytest

from paceline.weather import (
    fetch_hourly_wind,
    interpolate_to_timestamps,
    project_wind_along_bearing,
    winds_along_for_segments,
)


# ---- projection -------------------------------------------------------


def test_north_wind_traveling_north_is_headwind() -> None:
    assert float(project_wind_along_bearing(5.0, 0.0, 0.0)) == pytest.approx(5.0)


def test_south_wind_traveling_north_is_tailwind() -> None:
    assert float(project_wind_along_bearing(5.0, 180.0, 0.0)) == pytest.approx(-5.0)


@pytest.mark.parametrize("wind_dir, bearing", [(90, 0), (270, 0), (0, 90), (0, 270)])
def test_perpendicular_wind_zero_along_component(wind_dir: float, bearing: float) -> None:
    assert float(project_wind_along_bearing(7.0, wind_dir, bearing)) == pytest.approx(0.0, abs=1e-9)


def test_45_degree_wind_splits_evenly() -> None:
    assert float(project_wind_along_bearing(10.0, 45.0, 0.0)) == pytest.approx(10.0 / np.sqrt(2))


def test_projection_vectorized() -> None:
    speeds = np.array([3.0, 4.0, 5.0])
    dirs = np.array([0.0, 90.0, 180.0])
    bearings = np.zeros(3)
    out = project_wind_along_bearing(speeds, dirs, bearings)
    np.testing.assert_allclose(out, [3.0, 0.0, -5.0], atol=1e-9)


def test_reversing_bearing_flips_sign() -> None:
    a = float(project_wind_along_bearing(5.0, 30.0, 60.0))
    b = float(project_wind_along_bearing(5.0, 30.0, 240.0))
    assert a == pytest.approx(-b)


# ---- open-meteo client (mocked) -------------------------------------


def _mock_payload(times: list[str], speeds: list[float], dirs: list[float]) -> dict:
    return {
        "latitude": 40.0,
        "longitude": -105.0,
        "hourly": {
            "time": times,
            "wind_speed_10m": speeds,
            "wind_direction_10m": dirs,
        },
    }


def test_fetch_hourly_wind_parses_payload() -> None:
    payload = _mock_payload(
        ["2025-06-01T00:00", "2025-06-01T01:00", "2025-06-01T02:00"],
        [3.5, 4.2, 4.8],
        [180.0, 200.0, 215.0],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert "archive-api.open-meteo.com" in str(request.url)
        assert "wind_speed_unit=ms" in str(request.url)
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    df = fetch_hourly_wind(40.0, -105.0, "2025-06-01", "2025-06-01", transport=transport)

    assert df.shape == (3, 2)
    assert list(df.columns) == ["wind_speed_ms", "wind_dir_from_deg"]
    assert df["wind_speed_ms"].iloc[0] == 3.5
    assert df["wind_dir_from_deg"].iloc[2] == 215.0
    assert df.index.tz is not None


def test_fetch_hourly_wind_propagates_http_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable")

    transport = httpx.MockTransport(handler)
    with pytest.raises(httpx.HTTPStatusError):
        fetch_hourly_wind(40.0, -105.0, "2025-06-01", "2025-06-01", transport=transport)


# ---- interpolation ----------------------------------------------------


def test_interpolate_handles_circular_direction() -> None:
    """Wraparound 350° → 10° should interpolate through 0° rather than 180°."""
    times = pd.DatetimeIndex(
        ["2025-06-01T00:00:00", "2025-06-01T01:00:00"], tz="UTC", name="timestamp"
    )
    wind_df = pd.DataFrame(
        {"wind_speed_ms": [5.0, 5.0], "wind_dir_from_deg": [350.0, 10.0]},
        index=times,
    )
    target = pd.DatetimeIndex(["2025-06-01T00:30:00"], tz="UTC")
    out = interpolate_to_timestamps(wind_df, target)
    angle = float(out["wind_dir_from_deg"].iloc[0])
    assert min(angle, 360.0 - angle) < 5.0


def test_interpolate_preserves_speed() -> None:
    times = pd.DatetimeIndex(
        ["2025-06-01T00:00:00", "2025-06-01T02:00:00"], tz="UTC", name="timestamp"
    )
    wind_df = pd.DataFrame(
        {"wind_speed_ms": [4.0, 8.0], "wind_dir_from_deg": [180.0, 180.0]},
        index=times,
    )
    target = pd.DatetimeIndex(["2025-06-01T01:00:00"], tz="UTC")
    out = interpolate_to_timestamps(wind_df, target)
    assert float(out["wind_speed_ms"].iloc[0]) == pytest.approx(6.0, abs=0.01)
    assert float(out["wind_dir_from_deg"].iloc[0]) == pytest.approx(180.0, abs=0.5)


# ---- end-to-end: winds_along_for_segments (mocked) ------------------


def test_winds_along_for_segments_mocked() -> None:
    segments = pd.DataFrame(
        {
            "length_m": [200.0, 200.0, 200.0],
            "bearing_deg": [0.0, 0.0, 180.0],
            "start_lat": [40.0, 40.0018, 40.0036],
            "start_lon": [-105.0, -105.0, -105.0],
        }
    )

    payload = _mock_payload(
        [f"2025-06-01T0{h}:00" for h in range(6)],
        [4.0] * 6,
        [0.0] * 6,    # wind from due north
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    winds = winds_along_for_segments(
        segments,
        ride_start_time=pd.Timestamp("2025-06-01T00:00:00", tz="UTC"),
        nominal_speed_ms=8.0,
        transport=transport,
    )

    assert winds.shape == (3,)
    assert winds[0] == pytest.approx(4.0, abs=1e-6)
    assert winds[1] == pytest.approx(4.0, abs=1e-6)
    assert winds[2] == pytest.approx(-4.0, abs=1e-6)


# ---- real network probe (skipped by default) ------------------------


@pytest.mark.network
def test_fetch_hourly_wind_real_archive() -> None:
    df = fetch_hourly_wind(40.015, -105.27, "2025-06-01", "2025-06-02")
    assert len(df) >= 24
    assert df["wind_speed_ms"].between(0, 60).all()
    assert df["wind_dir_from_deg"].between(0, 360).all()
