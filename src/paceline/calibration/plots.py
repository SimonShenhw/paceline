"""Posterior plots for the calibration model.

Hand-rolled matplotlib (no ArviZ plotting dependency) — keeps the figures
small and predictable, and dodges arviz_plots 1.x backend drift. Three
canned figures: trace, marginal posterior, and CdA × Crr correlation.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import arviz as az
import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _stack_chain_draw(da: Any) -> np.ndarray:
    return np.asarray(da.stack(s=("chain", "draw")).transpose("s", ...).values)


def plot_trace(
    idata: az.InferenceData,
    *,
    var_names: list[str] | None = None,
    save_path: Path | str | None = None,
) -> Figure:
    """Per-chain trace plot (left col) + marginal density (right col).

    Useful first eyeball: chains overlapping = converged; clean caterpillar
    of trace = good mixing.
    """
    import matplotlib.pyplot as plt

    posterior = idata.posterior
    if var_names is None:
        var_names = ["cda", "crr_surface", "sigma"]
    available = [v for v in var_names if v in posterior.data_vars]

    rows = sum(int(posterior[v].sizes.get("surface", 1)) for v in available)
    fig, axes = plt.subplots(rows, 2, figsize=(11, 1.7 * rows + 0.5), sharex=False)
    if rows == 1:
        axes = axes[None, :]

    n_chains = posterior.sizes["chain"]
    row = 0
    for v in available:
        if "surface" in posterior[v].dims:
            for k, surf in enumerate(posterior.coords["surface"].values):
                _trace_row(axes[row], posterior[v].isel(surface=k), n_chains, f"{v}[{surf}]")
                row += 1
        else:
            _trace_row(axes[row], posterior[v], n_chains, v)
            row += 1

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def _trace_row(axes_pair: Any, da: Any, n_chains: int, label: str) -> None:
    ax_trace, ax_dens = axes_pair
    for c in range(n_chains):
        chain = np.asarray(da.isel(chain=c).values)
        ax_trace.plot(chain, alpha=0.65, linewidth=0.8, label=f"chain {c}")
    ax_trace.set_ylabel(label)
    ax_trace.set_xlabel("draw")
    ax_trace.legend(loc="upper right", fontsize=7, frameon=False)

    flat = _stack_chain_draw(da)
    ax_dens.hist(flat, bins=40, density=True, color="steelblue", alpha=0.7)
    ax_dens.set_xlabel(label)
    ax_dens.set_ylabel("density")


def plot_posterior(
    idata: az.InferenceData,
    *,
    truth_cda: float | None = None,
    truth_crr_by_surface: dict[str, float] | None = None,
    save_path: Path | str | None = None,
) -> Figure:
    """Marginal posterior histograms for CdA, per-surface Crr, and σ_P.

    Vertical dashed lines mark ground truth when supplied.
    """
    import matplotlib.pyplot as plt

    posterior = idata.posterior
    cda = _stack_chain_draw(posterior["cda"])
    sigma = _stack_chain_draw(posterior["sigma"])
    crr = _stack_chain_draw(posterior["crr_surface"])  # shape (n_draws, n_surfaces)
    surfaces = list(posterior.coords["surface"].values) if "surface" in posterior.coords else None

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))

    axes[0].hist(cda, bins=40, color="steelblue", alpha=0.75)
    if truth_cda is not None:
        axes[0].axvline(
            truth_cda,
            color="crimson",
            linestyle="--",
            linewidth=2,
            label=f"truth = {truth_cda:.3f}",
        )
        axes[0].legend()
    axes[0].set_xlabel("CdA")
    axes[0].set_ylabel("count")
    axes[0].set_title("Aero drag area")

    palette = ["steelblue", "darkorange", "seagreen", "purple", "saddlebrown"]
    n_surf = crr.shape[1]
    for k in range(n_surf):
        label = surfaces[k] if surfaces else f"surface {k}"
        axes[1].hist(
            crr[:, k], bins=40, alpha=0.55, color=palette[k % len(palette)], label=str(label)
        )
        if truth_crr_by_surface and surfaces and surfaces[k] in truth_crr_by_surface:
            axes[1].axvline(
                truth_crr_by_surface[surfaces[k]],
                color=palette[k % len(palette)],
                linestyle="--",
                linewidth=1.6,
            )
    axes[1].set_xlabel("Crr")
    axes[1].set_title("Rolling resistance per surface")
    axes[1].legend()

    axes[2].hist(sigma, bins=40, color="darkorange", alpha=0.75)
    axes[2].set_xlabel("σ_P (W)")
    axes[2].set_title("Power obs noise")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_cda_crr_corner(
    idata: az.InferenceData,
    *,
    save_path: Path | str | None = None,
) -> Figure:
    """CdA × Crr_surface[0] joint scatter — shows their identifiability
    correlation. If the cloud tilts diagonally, you have a near-affine
    relationship the data couldn't fully break.
    """
    import matplotlib.pyplot as plt

    posterior = idata.posterior
    cda = _stack_chain_draw(posterior["cda"])
    crr = _stack_chain_draw(posterior["crr_surface"])
    surfaces = list(posterior.coords["surface"].values) if "surface" in posterior.coords else None

    n_surf = crr.shape[1]
    fig, axes = plt.subplots(1, n_surf, figsize=(4.2 * n_surf, 4), sharey=False)
    if n_surf == 1:
        axes = [axes]

    for k, ax in enumerate(axes):
        ax.scatter(cda[::4], crr[::4, k], s=2.5, alpha=0.35, color="steelblue")
        ax.set_xlabel("CdA")
        label = surfaces[k] if surfaces else f"surface {k}"
        ax.set_ylabel(f"Crr[{label}]")
        ax.set_title(f"CdA × Crr[{label}]")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig
