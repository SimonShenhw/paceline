from __future__ import annotations

from pathlib import Path

import pytest

from paceline.calibration import (
    fit_power_likelihood,
    plot_cda_crr_corner,
    plot_posterior,
    plot_trace,
    synthesize_ride,
    to_arviz,
)


@pytest.fixture(scope="module")
def small_idata() -> object:
    truth = synthesize_ride(n_segments=80, seed=11)
    mcmc = fit_power_likelihood(
        speeds=truth.speeds,
        slopes=truth.slopes,
        winds=truth.winds,
        surface_idx=truth.surface_idx,
        n_surfaces=len(truth.surfaces),
        mass=truth.mass,
        obs_power=truth.powers,
        num_warmup=200,
        num_samples=200,
        num_chains=2,
        seed=0,
    )
    return to_arviz(mcmc, coords={"surface": truth.surfaces}, dims={"crr_surface": ["surface"]})


@pytest.mark.slow
def test_plot_trace_renders_and_saves(tmp_path: Path, small_idata) -> None:  # noqa: ANN001
    out = tmp_path / "trace.png"
    fig = plot_trace(small_idata, save_path=out)
    assert out.exists() and out.stat().st_size > 1000

    import matplotlib.pyplot as plt

    plt.close(fig)


@pytest.mark.slow
def test_plot_posterior_with_truth_markers(tmp_path: Path, small_idata) -> None:  # noqa: ANN001
    out = tmp_path / "posterior.png"
    fig = plot_posterior(
        small_idata,
        truth_cda=0.30,
        truth_crr_by_surface={"asphalt_smooth": 0.0040, "gravel": 0.0120},
        save_path=out,
    )
    assert out.exists() and out.stat().st_size > 1000

    import matplotlib.pyplot as plt

    plt.close(fig)


@pytest.mark.slow
def test_plot_cda_crr_corner(tmp_path: Path, small_idata) -> None:  # noqa: ANN001
    out = tmp_path / "corner.png"
    fig = plot_cda_crr_corner(small_idata, save_path=out)
    assert out.exists() and out.stat().st_size > 1000

    import matplotlib.pyplot as plt

    plt.close(fig)
