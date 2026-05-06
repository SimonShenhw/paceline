"""Pull-schedule visualization for paceline plans."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from paceline.optim.peloton import PelotonPlan

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def plot_paceline_schedule(
    plan: PelotonPlan,
    *,
    save_path: Path | str | None = None,
) -> Figure:
    """Stacked bar of pull-fractions per segment, plus per-rider CP margins.

    Top panel reads "who's at the front" segment by segment; bottom panel
    confirms whether the optimizer balanced the workload (bars at similar
    heights = riders are equally taxed relative to their CP).
    """
    import matplotlib.pyplot as plt

    n_r, n_s = plan.pull_fractions.shape
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), height_ratios=[2.2, 1])
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in range(n_r)]

    ax0 = axes[0]
    bottom = np.zeros(n_s)
    for i, r in enumerate(plan.riders):
        ax0.bar(
            np.arange(n_s),
            plan.pull_fractions[i],
            bottom=bottom,
            color=colors[i],
            edgecolor="white",
            linewidth=0.4,
            label=r.name,
        )
        bottom = bottom + plan.pull_fractions[i]
    ax0.set_xlabel("segment index")
    ax0.set_ylabel("pull fraction")
    ax0.set_ylim(0, 1)
    ax0.set_title(f"Optimized paceline rotation — total time {plan.total_time_s / 60:.1f} min")
    ax0.legend(loc="upper right", ncol=n_r, frameon=False)

    ax1 = axes[1]
    x = np.arange(n_r)
    bars = ax1.bar(x, plan.cp_margins, color=colors[:n_r], edgecolor="black", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r.name for r in plan.riders])
    ax1.set_ylabel("avg P / CP")
    ax1.set_title("CP margin per rider (lower = more rest; ≥1 = unsustainable)")
    ax1.axhline(1.0, color="crimson", linestyle="--", linewidth=1.2)
    for bar, m in zip(bars, plan.cp_margins, strict=True):
        ax1.annotate(
            f"{m:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, m),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_position_heatmap(
    plan: PelotonPlan,
    *,
    save_path: Path | str | None = None,
) -> Figure:
    """Heatmap of expected paceline position per (rider, segment).

    Cell value is ``Σ_p p · pos[i, s, p]`` — a fractional position from
    1 (always leading) to N (always at the back). Useful at N>2 where
    the lead-share bar plot collapses too much information.
    """
    import matplotlib.pyplot as plt

    n_r, n_s, n_p = plan.position_shares.shape
    pos_idx = np.arange(1, n_p + 1, dtype=float)
    expected_position = np.einsum("isp,p->is", plan.position_shares, pos_idx)

    fig, ax = plt.subplots(figsize=(12, 1.0 + 0.45 * n_r))
    im = ax.imshow(
        expected_position,
        aspect="auto",
        cmap="viridis_r",
        vmin=1.0,
        vmax=float(n_p),
        interpolation="nearest",
    )
    ax.set_yticks(range(n_r))
    ax.set_yticklabels([r.name for r in plan.riders])
    ax.set_xlabel("segment index")
    ax.set_title(f"Expected paceline position (1 = lead, {n_p} = back)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025)
    cbar.set_label("position")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig
