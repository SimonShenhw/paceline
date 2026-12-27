"""Open-Meteo HTTP client for hourly 10 m wind.

Free archive endpoint, no API key. ``timezone=UTC`` and
``wind_speed_unit=ms`` keep the returned series unambiguous. Pass an
``httpx.MockTransport`` to ``transport=`` for unit-testing without
hitting the wire.

Reference: https://open-meteo.com/en/docs/historical-weather-api
"""

from __future__ import annotations

from typing import Any

import httpx
import numpy as np
import pandas as pd

from paceline.weather.projection import project_wind_along_bearing

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def fetch_hourly_wind(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    *,
    timeout: float = 30.0,
    transport: httpx.BaseTransport | None = None,
    forecast: bool = False,
) -> pd.DataFrame:
    """Hourly 10 m wind across [start_date, end_date] inclusive (UTC days).

    Returns a DataFrame indexed by UTC timestamp with columns
    ``wind_speed_ms`` and ``wind_dir_from_deg``. ``start_date`` and
    ``end_date`` are ISO date strings (``YYYY-MM-DD``).
    """
    url = FORECAST_URL if forecast else ARCHIVE_URL
    params: dict[str, str | float] = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "wind_speed_10m,wind_direction_10m",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    with httpx.Client(timeout=timeout, transport=transport) as client:
        r = client.get(url, params=params)
        r.raise_for_status()
        return _parse_wind_response(r.json())


def _parse_wind_response(payload: dict[str, Any]) -> pd.DataFrame:
    h = payload.get("hourly", {})
    times = pd.to_datetime(h.get("time", []), utc=True)
    df = pd.DataFrame(
        {
            "wind_speed_ms": h.get("wind_speed_10m", []),
            "wind_dir_from_deg": h.get("wind_direction_10m", []),
        },
        index=pd.DatetimeIndex(times, name="timestamp"),
    )
    return df


def interpolate_to_timestamps(
    wind_df: pd.DataFrame,
    target_times: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Resample hourly wind to arbitrary timestamps.

    Speed and direction are interpolated as ``(u, v)`` components on the
    compass plane, so a wrap from 350° → 10° interpolates through 0°
    rather than through 180°.
    """
    if target_times.tz is None:
        target_times = target_times.tz_localize("UTC")
    else:
        target_times = target_times.tz_convert("UTC")

    angle_rad = np.deg2rad(wind_df["wind_dir_from_deg"].to_numpy())
    u = wind_df["wind_speed_ms"].to_numpy() * np.cos(angle_rad)
    v = wind_df["wind_speed_ms"].to_numpy() * np.sin(angle_rad)
    components = pd.DataFrame({"u": u, "v": v}, index=wind_df.index)

    combined_idx = wind_df.index.union(target_times).sort_values()
    interp = components.reindex(combined_idx).interpolate(method="time").loc[target_times]

    speed = np.sqrt(interp["u"].to_numpy() ** 2 + interp["v"].to_numpy() ** 2)
    direction = (
        np.rad2deg(np.arctan2(interp["v"].to_numpy(), interp["u"].to_numpy())) + 360.0
    ) % 360.0
    return pd.DataFrame(
        {"wind_speed_ms": speed, "wind_dir_from_deg": direction},
        index=target_times,
    )


def winds_along_for_segments(
    segments: pd.DataFrame,
    ride_start_time: pd.Timestamp,
    *,
    nominal_speed_ms: float = 8.0,
    transport: httpx.BaseTransport | None = None,
) -> np.ndarray:
    """Per-segment headwind component (m/s) by hitting Open-Meteo archive.

    Uses the ride's starting lat/lon as the single fetch location (fine
    for rides under ~50 km — wind fields are smooth at that scale).
    Segment timestamps are estimated from ``length_m`` cumulative sum
    divided by ``nominal_speed_ms``; replace with the real per-segment
    times if you have them.
    """
    if segments.empty:
        return np.array([])

    lat = float(segments["start_lat"].iloc[0])
    lon = float(segments["start_lon"].iloc[0])
    ride_start = pd.Timestamp(ride_start_time)
    if ride_start.tzinfo is None:
        ride_start = ride_start.tz_localize("UTC")

    cumulative_m = segments["length_m"].cumsum().to_numpy()
    midpoints_m = cumulative_m - segments["length_m"].to_numpy() / 2.0
    offsets_s = midpoints_m / nominal_speed_ms
    midpoint_times = pd.DatetimeIndex(
        [ride_start + pd.Timedelta(seconds=float(t)) for t in offsets_s], tz="UTC"
    )

    span_hours = max(
        int(np.ceil(midpoint_times[-1].timestamp() / 3600 - ride_start.timestamp() / 3600)), 1
    )
    end_time = ride_start + pd.Timedelta(hours=span_hours + 1)
    start_date = ride_start.strftime("%Y-%m-%d")
    end_date = end_time.strftime("%Y-%m-%d")

    wind_df = fetch_hourly_wind(lat, lon, start_date, end_date, transport=transport)
    interp = interpolate_to_timestamps(wind_df, midpoint_times)
    return project_wind_along_bearing(
        interp["wind_speed_ms"].to_numpy(),
        interp["wind_dir_from_deg"].to_numpy(),
        segments["bearing_deg"].to_numpy(),
    )
