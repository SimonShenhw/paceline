"""Synthetic ride generator for calibration testing.

Forward sim through the same physics the model is trying to invert, with
known ground-truth (CdA, Crr-by-surface). Useful for two things:

1. Recovery tests — fit the model, check the posterior covers truth.
2. Power-analysis — how many segments / what slope variance is needed
   for the posterior to actually concentrate?

Generation mirrors how rides actually go: the rider holds an intended
speed (varies segment to segment with terrain feel), the power meter
reports what's required to hold that speed plus measurement noise.
Observed speed is taken as the true intent — GPS-noise modeling is
deferred to phase 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from paceline.core.physics import power_required, speed_from_power


@dataclass(frozen=True)
class SyntheticRide:
    speeds: np.ndarray  # (n,) m/s, observed mean speed per segment
    slopes: np.ndarray  # (n,) rise/run
    winds: np.ndarray  # (n,) m/s, headwind component
    surface_idx: np.ndarray  # (n,) int
    surfaces: list[str]  # length n_surfaces
    powers: np.ndarray  # (n,) W, noisy observed pedal power
    true_cda: float
    true_crr: np.ndarray  # (n_surfaces,)
    mass: float


def synthesize_ride(
    n_segments: int = 120,
    *,
    cda_true: float = 0.30,
    crr_true_by_surface: dict[str, float] | None = None,
    mass: float = 75.0,
    target_speed_ms: float = 8.0,
    target_speed_jitter_ms: float = 2.0,
    speed_floor_ms: float = 2.0,
    slope_std: float = 0.025,
    wind_std: float = 2.0,
    power_noise_w: float = 12.0,
    seed: int = 0,
) -> SyntheticRide:
    """Build a synthetic ride with ground-truth parameters.

    For each segment: draw an intended speed, slope, wind, and surface;
    compute the clean steady-state power at the true ``(CdA, Crr)``;
    add Gaussian observation noise to get the "measured" pedal power.
    Observation noise is the only stochastic element the model sees.
    """
    rng = np.random.default_rng(seed)
    if crr_true_by_surface is None:
        crr_true_by_surface = {"asphalt_smooth": 0.004, "gravel": 0.012}
    surfaces = list(crr_true_by_surface.keys())
    surface_to_idx = {s: i for i, s in enumerate(surfaces)}
    crr_array = np.array([crr_true_by_surface[s] for s in surfaces], dtype=float)

    seg_surface = rng.choice(surfaces, size=n_segments)
    surface_idx = np.array([surface_to_idx[s] for s in seg_surface], dtype=np.int32)
    crr_per_seg = crr_array[surface_idx]

    slopes = rng.normal(0.0, slope_std, size=n_segments)
    winds = rng.normal(0.0, wind_std, size=n_segments)
    speeds = np.maximum(
        rng.normal(target_speed_ms, target_speed_jitter_ms, size=n_segments),
        speed_floor_ms,
    )

    powers_clean = np.array(
        [
            float(power_required(v, s, w, mass, c, cda_true))
            for v, s, w, c in zip(speeds, slopes, winds, crr_per_seg, strict=True)
        ]
    )
    powers_obs = powers_clean + rng.normal(0.0, power_noise_w, size=n_segments)

    return SyntheticRide(
        speeds=speeds,
        slopes=slopes,
        winds=winds,
        surface_idx=surface_idx,
        surfaces=surfaces,
        powers=powers_obs,
        true_cda=cda_true,
        true_crr=crr_array,
        mass=mass,
    )


@dataclass(frozen=True)
class SyntheticTrack:
    ride: pd.DataFrame  # per-second records (load_gpx-shaped)
    true_cda: float
    true_crr_by_surface: dict[str, float]
    surface_zones: list[tuple[float, float, str]] = field(default_factory=list)
    mass: float = 75.0


def _elevation(
    d: np.ndarray | float, *, hill_amplitude_m: float = 35.0, hill_wavelength_m: float = 4000.0
) -> np.ndarray | float:
    elevation: np.ndarray | float = hill_amplitude_m * np.sin(
        2 * np.pi * np.asarray(d) / hill_wavelength_m
    )
    return elevation


def _slope(
    d: np.ndarray | float, *, hill_amplitude_m: float = 35.0, hill_wavelength_m: float = 4000.0
) -> np.ndarray | float:
    """Analytic dE/dd of the elevation function above (capped for safety)."""
    g = (
        hill_amplitude_m
        * (2 * np.pi / hill_wavelength_m)
        * np.cos(2 * np.pi * np.asarray(d) / hill_wavelength_m)
    )
    slope: np.ndarray | float = np.clip(g, -0.10, 0.10)
    return slope


def synthesize_track(
    n_seconds: int = 3600,
    *,
    start_lat: float = 40.0,
    start_lon: float = -105.0,
    one_way_m: float = 12_000.0,
    cda_true: float = 0.30,
    crr_true_by_surface: dict[str, float] | None = None,
    surface_zones: list[tuple[float, float, str]] | None = None,
    mass: float = 75.0,
    target_power_w: float = 200.0,
    power_jitter_w: float = 25.0,
    wind_speed_ms: float = 0.0,
    wind_dir_from_deg: float = 0.0,
    seed: int = 0,
) -> SyntheticTrack:
    """Generate per-second GPS-shaped records for an out-and-back ride.

    The route runs ``one_way_m`` along a meridian, peaks at the far end,
    then returns. Elevation is sinusoidal so the same physical km has the
    same altitude on the way out and back (slope flips sign on the
    return leg). Speeds are derived by ``speed_from_power`` at the
    sampled power and the surface-dependent ``Crr`` along the route.
    """
    rng = np.random.default_rng(seed)
    if crr_true_by_surface is None:
        crr_true_by_surface = {"asphalt_smooth": 0.0040, "gravel": 0.0120}
    if surface_zones is None:
        surface_zones = [
            (0.0, 0.6 * one_way_m, "asphalt_smooth"),
            (0.6 * one_way_m, 0.85 * one_way_m, "gravel"),
            (0.85 * one_way_m, one_way_m, "asphalt_smooth"),
        ]

    def surface_at(d: float) -> str:
        for d_lo, d_hi, label in surface_zones:
            if d_lo <= d < d_hi:
                return label
        return surface_zones[-1][2]

    powers_w = np.clip(
        rng.normal(target_power_w, power_jitter_w, size=n_seconds),
        50.0,
        600.0,
    )

    # Headwind component along travel direction. The route runs due north
    # (bearing 0° outbound, 180° return); compass-projected wind flips
    # sign on the way back automatically.
    angle_rad = np.deg2rad(wind_dir_from_deg)
    wind_along_outbound = float(wind_speed_ms * np.cos(angle_rad))
    wind_along_inbound = -wind_along_outbound

    deg_per_m_lat = 1.0 / 111_320.0
    t0 = datetime(2025, 6, 1, 8, 0, 0, tzinfo=UTC)
    timestamps = [t0 + timedelta(seconds=int(i)) for i in range(n_seconds)]
    lat = np.zeros(n_seconds)
    lon = np.full(n_seconds, start_lon)
    altitude = np.zeros(n_seconds)
    speeds = np.zeros(n_seconds)
    wind_along = np.zeros(n_seconds)
    surfaces_per_sec: list[str] = ["asphalt_smooth"] * n_seconds

    d_route = 0.0  # 0..one_way_m, distance from start along the road
    direction = 1  # +1 outbound, -1 returning
    finished_at = n_seconds

    for i in range(n_seconds):
        slope_local = direction * float(_slope(d_route))
        surf = surface_at(d_route)
        crr = crr_true_by_surface[surf]
        wind_local = wind_along_outbound if direction == 1 else wind_along_inbound
        v = float(speed_from_power(powers_w[i], slope_local, wind_local, mass, crr, cda_true))

        speeds[i] = v
        altitude[i] = float(_elevation(d_route))
        lat[i] = start_lat + d_route * deg_per_m_lat
        wind_along[i] = wind_local
        surfaces_per_sec[i] = surf

        d_next = d_route + direction * v
        if direction == 1 and d_next >= one_way_m:
            direction = -1
            d_route = one_way_m - (d_next - one_way_m)
        elif direction == -1 and d_next <= 0.0:
            finished_at = i + 1
            break
        else:
            d_route = d_next

    df = pd.DataFrame(
        {
            "position_lat": lat[:finished_at],
            "position_lon": lon[:finished_at],
            "altitude": altitude[:finished_at],
            "speed": speeds[:finished_at],
            "power": powers_w[:finished_at],
            "wind_along": wind_along[:finished_at],
            "surface": surfaces_per_sec[:finished_at],
        },
        index=pd.DatetimeIndex(timestamps[:finished_at], name="timestamp"),
    )

    return SyntheticTrack(
        ride=df,
        true_cda=cda_true,
        true_crr_by_surface=dict(crr_true_by_surface),
        surface_zones=list(surface_zones),
        mass=mass,
    )
