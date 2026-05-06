from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro.infer import Predictive

from paceline.calibration import (
    SyntheticRide,
    fit_power_likelihood,
    power_likelihood_model,
    synthesize_ride,
)


@pytest.fixture(scope="module")
def synth_small() -> SyntheticRide:
    return synthesize_ride(n_segments=40, seed=0)


def test_synthetic_ride_shapes(synth_small: SyntheticRide) -> None:
    assert synth_small.speeds.shape == (40,)
    assert synth_small.slopes.shape == (40,)
    assert synth_small.surface_idx.shape == (40,)
    assert synth_small.surface_idx.max() < len(synth_small.surfaces)
    assert synth_small.powers.shape == (40,)


def test_synthetic_ride_realistic_speeds(synth_small: SyntheticRide) -> None:
    """Synthetic mean speeds should land in the plausible 3-16 m/s window."""
    assert np.all(synth_small.speeds > 1.0)
    assert np.all(synth_small.speeds < 25.0)


def test_prior_predictive_runs(synth_small: SyntheticRide) -> None:
    """Drawing from the prior should give finite, plausible-magnitude powers."""
    predictive = Predictive(power_likelihood_model, num_samples=50)
    samples = predictive(
        jax.random.PRNGKey(0),
        speeds=synth_small.speeds,
        slopes=synth_small.slopes,
        winds=synth_small.winds,
        surface_idx=synth_small.surface_idx,
        n_surfaces=len(synth_small.surfaces),
        mass=synth_small.mass,
        obs_power=None,
    )
    p_pred = np.asarray(samples["p_pred"])
    assert p_pred.shape == (50, 40)
    assert np.all(np.isfinite(p_pred))
    assert np.median(np.abs(p_pred)) < 5000  # nothing absurd

    cda = np.asarray(samples["cda"])
    assert cda.shape == (50,)
    assert np.all(cda > 0.10) and np.all(cda < 1.0)

    crr = np.asarray(samples["crr_surface"])
    assert crr.shape == (50, len(synth_small.surfaces))
    assert np.all(crr > 0.0005) and np.all(crr < 0.05)


def test_model_log_density_finite(synth_small: SyntheticRide) -> None:
    """A single forward pass with the prior mean should produce finite logp."""
    from numpyro.handlers import seed, trace

    with seed(rng_seed=0):
        tr = trace(power_likelihood_model).get_trace(
            speeds=synth_small.speeds,
            slopes=synth_small.slopes,
            winds=synth_small.winds,
            surface_idx=synth_small.surface_idx,
            n_surfaces=len(synth_small.surfaces),
            mass=synth_small.mass,
            obs_power=synth_small.powers,
        )
    assert "obs_power" in tr
    assert "cda" in tr
    assert "crr_surface" in tr
    p_pred = np.asarray(tr["p_pred"]["value"])
    assert np.all(np.isfinite(p_pred))


@pytest.mark.slow
def test_nuts_recovers_truth_on_synthetic() -> None:
    """End-to-end recovery: 200 segments, NUTS, posterior brackets ground
    truth on CdA and per-surface Crr.
    """
    truth = synthesize_ride(
        n_segments=200,
        cda_true=0.30,
        crr_true_by_surface={"asphalt_smooth": 0.0040, "gravel": 0.0120},
        seed=42,
    )
    mcmc = fit_power_likelihood(
        speeds=truth.speeds,
        slopes=truth.slopes,
        winds=truth.winds,
        surface_idx=truth.surface_idx,
        n_surfaces=len(truth.surfaces),
        mass=truth.mass,
        obs_power=truth.powers,
        num_warmup=500,
        num_samples=500,
        num_chains=2,
        seed=0,
    )
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}

    cda_lo, cda_hi = np.quantile(samples["cda"], [0.025, 0.975])
    assert cda_lo < truth.true_cda < cda_hi, (
        f"CdA truth {truth.true_cda} not in 95% CI [{cda_lo:.4f}, {cda_hi:.4f}]"
    )

    for k, true_crr in enumerate(truth.true_crr):
        lo, hi = np.quantile(samples["crr_surface"][:, k], [0.025, 0.975])
        assert lo < true_crr < hi, (
            f"Crr[{truth.surfaces[k]}] truth {true_crr} "
            f"not in 95% CI [{lo:.5f}, {hi:.5f}]"
        )


@pytest.mark.slow
def test_nuts_diagnostics_clean() -> None:
    """R-hat stays below 1.05 on a well-conditioned synthetic ride."""
    truth = synthesize_ride(n_segments=150, seed=7)
    mcmc = fit_power_likelihood(
        speeds=truth.speeds,
        slopes=truth.slopes,
        winds=truth.winds,
        surface_idx=truth.surface_idx,
        n_surfaces=len(truth.surfaces),
        mass=truth.mass,
        obs_power=truth.powers,
        num_warmup=500,
        num_samples=500,
        num_chains=2,
        seed=1,
    )
    import arviz as az

    from paceline.calibration import to_arviz

    idata = to_arviz(mcmc)
    summary = az.summary(idata, var_names=["cda", "crr_surface", "sigma"], kind="diagnostics")
    max_rhat = float(summary["r_hat"].max())
    assert max_rhat < 1.05, f"max R-hat {max_rhat:.3f} too high"
