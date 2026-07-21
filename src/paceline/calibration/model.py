"""Hierarchical Bayesian model for cycling power calibration.

Per-rider, per-ride: estimate CdA (global aero) and Crr (rolling resistance,
partially pooled across road-surface classes) from segment-level kinematics
and observed pedal power.

Model::

    CdA            ~ LogNormal(log 0.32, 0.15)            # rider in hoods
    Crr_surface_k  ~ LogNormal(log 0.005, 0.4)            # one per surface
    crr_eps_i      ~ Normal(0, 0.05)                       # segment offset
    Crr_segment_i = Crr_surface[surface_idx[i]] * exp(crr_eps_i)
    sigma_P        ~ HalfNormal(20.0)                      # power obs noise
    P_pred_i       = power_required(v_i, slope_i, wind_i, mass, Crr_seg_i, CdA)
    P_obs_i        ~ Normal(P_pred_i, sigma_P)

Identifiability: CdA dominates the high-speed quadratic-aero term; Crr
dominates low-speed steady-state. As long as the input segments span a
mix of speeds and gradients, the posterior is well-determined.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from jax import Array
from jax.typing import ArrayLike

from paceline.core.physics import power_required


def power_likelihood_model(
    speeds: ArrayLike,
    slopes: ArrayLike,
    winds: ArrayLike,
    surface_idx: ArrayLike,
    n_surfaces: int,
    mass: float,
    *,
    rho: float = 1.225,
    sigma_scale: float = 20.0,
    obs_power: ArrayLike | None = None,
) -> None:
    """NumPyro model for the segment-level power likelihood.

    All segment arrays must have the same length. ``surface_idx`` indexes
    into the per-surface ``Crr`` vector. Pass ``obs_power=None`` for prior
    predictive sampling. ``rho`` is air density (kg/m^3) — compute it from
    ambient temperature/pressure for real rides, the 1.225 default is the
    15 °C sea-level standard. ``sigma_scale`` is the HalfNormal prior scale
    on observation noise; raise it (≈50 W) for real rides where barometric
    slope error dominates.
    """
    speeds = jnp.asarray(speeds)
    slopes = jnp.asarray(slopes)
    winds = jnp.asarray(winds)
    surface_idx = jnp.asarray(surface_idx, dtype=jnp.int32)
    n_seg = speeds.shape[0]

    cda = numpyro.sample("cda", dist.LogNormal(jnp.log(0.32), 0.15))

    with numpyro.plate("surfaces", n_surfaces):
        crr_surface = numpyro.sample(
            "crr_surface", dist.LogNormal(jnp.log(0.005), 0.4)
        )

    with numpyro.plate("segments", n_seg):
        crr_eps = numpyro.sample("crr_eps", dist.Normal(0.0, 0.05))

    crr_seg = crr_surface[surface_idx] * jnp.exp(crr_eps)
    numpyro.deterministic("crr_segment", crr_seg)

    sigma = numpyro.sample("sigma", dist.HalfNormal(sigma_scale))

    p_pred: Array = power_required(speeds, slopes, winds, mass, crr_seg, cda, rho)
    numpyro.deterministic("p_pred", p_pred)

    with numpyro.plate("obs_segments", n_seg):
        numpyro.sample("obs_power", dist.Normal(p_pred, sigma), obs=obs_power)
