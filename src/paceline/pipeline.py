"""End-to-end calibration pipeline: ride DataFrame → segments → posterior.

Glue between the loaders (FIT/GPX/synth), the segment derivation, and the
NumPyro NUTS fit. Surface labelling is left as a hook because real rides
need OSM joins (Phase 3) while synthetic rides know their truth labels.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import arviz as az
import numpy as np
import pandas as pd
from numpyro.infer import MCMC

from paceline.calibration.fit import fit_power_likelihood, to_arviz
from paceline.data.segments import derive_segments


@dataclass
class CalibrationResult:
    segments: pd.DataFrame
    surfaces: list[str]
    mcmc: MCMC
    idata: az.InferenceData


def calibrate_ride(
    ride: pd.DataFrame,
    mass: float,
    *,
    target_segment_length_m: float = 200.0,
    surface_assigner: Callable[[pd.Series], str] | None = None,
    winds_along: np.ndarray | None = None,
    rho: float = 1.225,
    sigma_scale: float = 20.0,
    segment_filter: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    num_warmup: int = 800,
    num_samples: int = 800,
    num_chains: int = 2,
    seed: int = 0,
    progress_bar: bool = False,
) -> CalibrationResult:
    """Cut a ride into segments, then fit the hierarchical Bayes power model.

    ``ride`` must already include ``mean_speed`` and ``mean_power`` once
    aggregated by ``derive_segments`` — i.e. the source DataFrame has
    ``speed`` and ``power`` columns at the per-second resolution.
    ``surface_assigner`` is called with each segment row and returns its
    surface label, overwriting the default ``asphalt_smooth``. Pass
    ``winds_along`` (per segment, m/s) to plug in real weather; defaults
    to zeros until Phase-3 wires Open-Meteo in.
    """
    segs = derive_segments(ride, target_length_m=target_segment_length_m)
    if segs.empty:
        raise ValueError("derive_segments returned no rows — bad input?")
    if "mean_speed" not in segs.columns or "mean_power" not in segs.columns:
        raise ValueError(
            "ride is missing 'speed' / 'power' columns; segment aggregation "
            "needs both for calibration."
        )

    if surface_assigner is not None:
        segs = segs.copy()
        segs["surface"] = segs.apply(surface_assigner, axis=1)

    if segment_filter is not None:
        segs = segment_filter(segs)
        if segs.empty:
            raise ValueError("segment_filter removed every segment")
        segs = segs.reset_index(drop=True)

    surfaces = sorted(segs["surface"].unique())
    surface_to_idx = {s: i for i, s in enumerate(surfaces)}
    surface_idx = segs["surface"].map(surface_to_idx).to_numpy(dtype=np.int32)

    n = len(segs)
    if winds_along is None:
        if "mean_wind_along" in segs.columns:
            winds_along = segs["mean_wind_along"].to_numpy(dtype=float)
        else:
            winds_along = np.zeros(n, dtype=float)
    elif winds_along.shape != (n,):
        raise ValueError(f"winds_along shape {winds_along.shape} != ({n},)")

    mcmc = fit_power_likelihood(
        speeds=segs["mean_speed"].to_numpy(dtype=float),
        slopes=segs["slope"].to_numpy(dtype=float),
        winds=winds_along,
        surface_idx=surface_idx,
        n_surfaces=len(surfaces),
        mass=mass,
        obs_power=segs["mean_power"].to_numpy(dtype=float),
        rho=rho,
        sigma_scale=sigma_scale,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        seed=seed,
        progress_bar=progress_bar,
    )
    idata = to_arviz(
        mcmc,
        coords={"surface": surfaces},
        dims={"crr_surface": ["surface"]},
    )
    return CalibrationResult(segments=segs, surfaces=surfaces, mcmc=mcmc, idata=idata)
