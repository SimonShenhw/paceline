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

from dataclasses import dataclass

import numpy as np

from paceline.core.physics import power_required


@dataclass(frozen=True)
class SyntheticRide:
    speeds: np.ndarray         # (n,) m/s, observed mean speed per segment
    slopes: np.ndarray         # (n,) rise/run
    winds: np.ndarray          # (n,) m/s, headwind component
    surface_idx: np.ndarray    # (n,) int
    surfaces: list[str]        # length n_surfaces
    powers: np.ndarray         # (n,) W, noisy observed pedal power
    true_cda: float
    true_crr: np.ndarray       # (n_surfaces,)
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
