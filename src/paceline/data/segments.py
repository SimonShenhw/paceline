"""Chunk a ride DataFrame into fixed-length segments.

Segments are the unit at which Phase-2 calibration estimates ``crr`` and
``cda`` — short enough that slope and wind are roughly constant within
one, long enough that GPS noise on length and elevation averages out.
~200 m is the default; the GoldenCheetah corpus and Strava-segment-style
analyses both work well at that scale.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

EARTH_RADIUS_M: float = 6_371_000.0


def haversine_m(
    lat1: npt.ArrayLike,
    lon1: npt.ArrayLike,
    lat2: npt.ArrayLike,
    lon2: npt.ArrayLike,
) -> np.ndarray:
    phi1 = np.radians(np.asarray(lat1, dtype=float))
    phi2 = np.radians(np.asarray(lat2, dtype=float))
    dphi = phi2 - phi1
    dlam = np.radians(np.asarray(lon2, dtype=float) - np.asarray(lon1, dtype=float))
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return np.asarray(2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def initial_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dlam = np.radians(lon2 - lon1)
    y = np.sin(dlam) * np.cos(phi2)
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlam)
    return float((np.degrees(np.arctan2(y, x)) + 360.0) % 360.0)


def derive_segments(
    ride: pd.DataFrame,
    target_length_m: float = 200.0,
    *,
    default_surface: str = "asphalt_smooth",
) -> pd.DataFrame:
    """Cut the ride into roughly-equal-length segments.

    Returns one row per segment with ``length_m``, ``slope`` (rise / run,
    signed), ``bearing_deg`` (compass, 0 = north), ``start/end_lat/lon``,
    and ``mean_*`` aggregates of any sensor columns present (speed, power,
    heart_rate, cadence). A ``surface`` column is filled with
    ``default_surface`` for Phase-2 partial pooling — overwrite via OSM
    join in Phase 3.
    """
    required = {"position_lat", "position_lon"}
    if ride.empty or not required.issubset(ride.columns):
        return pd.DataFrame()

    lat = ride["position_lat"].to_numpy(dtype=float, na_value=np.nan)
    lon = ride["position_lon"].to_numpy(dtype=float, na_value=np.nan)
    positions = np.flatnonzero(np.isfinite(lat) & np.isfinite(lon))
    n = len(positions)
    if n < 2:
        return pd.DataFrame()
    lat, lon = lat[positions], lon[positions]
    alt = (
        ride["altitude"].to_numpy(dtype=float)[positions]
        if "altitude" in ride.columns
        else np.zeros_like(lat)
    )

    step_m = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    cum_m = np.concatenate([[0.0], np.cumsum(step_m)])
    total_m = float(cum_m[-1])
    n_seg = 1 if total_m < target_length_m else max(1, round(total_m / target_length_m))
    boundaries = np.linspace(0.0, total_m, n_seg + 1)

    boundary_idx = np.searchsorted(cum_m, boundaries, side="left").astype(int)
    boundary_idx = np.clip(boundary_idx, 0, n - 1)
    boundary_idx[0] = 0
    boundary_idx[-1] = n - 1

    sensor_cols = [
        c for c in ("speed", "power", "heart_rate", "cadence", "wind_along") if c in ride.columns
    ]
    has_surface_col = "surface" in ride.columns
    rows: list[dict[str, object]] = []
    for k in range(n_seg):
        i_lo = int(boundary_idx[k])
        i_hi = int(boundary_idx[k + 1])

        length = float(cum_m[i_hi] - cum_m[i_lo])
        if length <= 0:  # a long GPS gap can put two boundaries on the same point
            continue
        rise = float(alt[i_hi] - alt[i_lo])
        start, end = int(positions[i_lo]), int(positions[i_hi])
        chunk = ride.iloc[start : end + 1]  # the sensors keep recording without GPS

        if has_surface_col:
            mode = chunk["surface"].mode()
            seg_surface = str(mode.iloc[0]) if not mode.empty else default_surface
        else:
            seg_surface = default_surface

        row: dict[str, object] = {
            "segment_id": k,
            "start_idx": start,
            "end_idx": end,
            "length_m": length,
            "slope": rise / length,
            "bearing_deg": initial_bearing_deg(lat[i_lo], lon[i_lo], lat[i_hi], lon[i_hi]),
            "start_lat": float(lat[i_lo]),
            "start_lon": float(lon[i_lo]),
            "end_lat": float(lat[i_hi]),
            "end_lon": float(lon[i_hi]),
            "surface": seg_surface,
        }
        for col in sensor_cols:
            row[f"mean_{col}"] = float(chunk[col].mean())
        rows.append(row)

    return pd.DataFrame(rows)
