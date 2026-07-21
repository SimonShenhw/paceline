"""NUTS runner for the hierarchical power-likelihood model."""

from __future__ import annotations

import arviz as az
import jax
import numpy as np
from jax.typing import ArrayLike
from numpyro.infer import MCMC, NUTS

from paceline.calibration.model import power_likelihood_model


def fit_power_likelihood(
    speeds: ArrayLike,
    slopes: ArrayLike,
    winds: ArrayLike,
    surface_idx: ArrayLike,
    n_surfaces: int,
    mass: float,
    obs_power: ArrayLike,
    *,
    rho: float = 1.225,
    sigma_scale: float = 20.0,
    num_warmup: int = 1000,
    num_samples: int = 1000,
    num_chains: int = 2,
    seed: int = 0,
    progress_bar: bool = False,
    target_accept_prob: float = 0.9,
) -> MCMC:
    """Run NUTS and return the raw NumPyro ``MCMC`` object.

    Defaults are conservative — 1k warmup × 1k samples × 2 sequential
    chains gets reliable diagnostics on small (≤500-segment) inputs in
    a few seconds on CPU. Bump warmup if R-hat misbehaves on harder data.
    """
    kernel = NUTS(power_likelihood_model, target_accept_prob=target_accept_prob)
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        progress_bar=progress_bar,
        chain_method="sequential",
    )
    mcmc.run(
        jax.random.PRNGKey(seed),
        speeds=speeds,
        slopes=slopes,
        winds=winds,
        surface_idx=surface_idx,
        n_surfaces=n_surfaces,
        mass=mass,
        rho=rho,
        sigma_scale=sigma_scale,
        obs_power=obs_power,
    )
    return mcmc


def to_arviz(
    mcmc: MCMC,
    *,
    coords: dict[str, list[str]] | None = None,
    dims: dict[str, list[str]] | None = None,
) -> az.InferenceData:
    """Wrap an ``MCMC`` object as an ``arviz.InferenceData`` for diagnostics
    and posterior plots.

    Builds the InferenceData manually via ``from_dict`` rather than
    ``arviz.from_numpyro`` — the latter relies on attribute access into
    ``numpyro.infer.initialization`` that's flaky under arviz_base 1.1 +
    numpyro 0.21. Pass ``coords`` / ``dims`` to label hierarchy axes,
    e.g. ``dims={"crr_surface": ["surface"]}``.
    """
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    return az.from_dict({"posterior": samples}, coords=coords, dims=dims)
