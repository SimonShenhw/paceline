"""Optimize an N-rider paceline rotation over a mixed-terrain course.

Riders with contrasting attributes share the workload across a 6-km
synthetic course (3 km flat → 2 km @ 4 % climb → 1 km false-flat). The
LP minimizes the worst rider's avg-power-to-CP ratio.

Run::

    python scripts/run_paceline_optim.py --n-riders 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from paceline.optim import (
    Rider,
    optimize_pulls,
    plot_paceline_schedule,
    plot_position_heatmap,
)


# Six pre-baked rider profiles spanning a coherent team of contrasting
# styles. ``--n-riders`` selects how many of these go on the road.
_TEAM_PROFILES: list[Rider] = [
    Rider("Climber",  mass=58.0, cda=0.36, crr=0.0040, cp=300.0),
    Rider("Rouleur",  mass=82.0, cda=0.27, crr=0.0050, cp=320.0),
    Rider("Sprinter", mass=78.0, cda=0.30, crr=0.0050, cp=270.0),
    Rider("Allround", mass=72.0, cda=0.30, crr=0.0045, cp=290.0),
    Rider("Domestique", mass=70.0, cda=0.31, crr=0.0048, cp=260.0),
    Rider("TT",       mass=75.0, cda=0.24, crr=0.0045, cp=310.0),
]


def _build_course() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """3 km flat → 2 km @ 4% climb → 1 km false-flat 1%."""
    flat = (np.full(15, 200.0), np.zeros(15), np.zeros(15), np.full(15, 9.0))
    climb = (np.full(10, 200.0), np.full(10, 0.04), np.zeros(10), np.full(10, 5.5))
    false_flat = (np.full(5, 200.0), np.full(5, 0.01), np.zeros(5), np.full(5, 8.0))
    return tuple(np.concatenate([flat[k], climb[k], false_flat[k]]) for k in range(4))  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-riders", type=int, default=4, choices=range(2, 7))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    riders = _TEAM_PROFILES[: args.n_riders]
    lengths, slopes, winds, speeds = _build_course()

    plan = optimize_pulls(
        riders, lengths, slopes, winds, speeds,
        objective="min_max_cp_margin",
    )

    print(f"Course: {len(lengths)} segments, total {lengths.sum() / 1000:.1f} km")
    print(f"Riders: {[r.name for r in riders]}")
    print(f"Total time: {plan.total_time_s / 60:.2f} min")
    print(f"Draft factors by position: {plan.draft_factors}")
    print()

    print(
        f"{'Rider':<12} {'lead share':>11} {'energy (kJ)':>13} "
        f"{'avg W':>8} {'CP margin':>11}"
    )
    for i, r in enumerate(plan.riders):
        share = float(plan.pull_fractions[i].mean())
        avg_w = float(plan.energies_kj[i] * 1000.0 / plan.total_time_s)
        print(
            f"{r.name:<12} {share:>10.3f}  {plan.energies_kj[i]:>12.2f}  "
            f"{avg_w:>7.1f}  {plan.cp_margins[i]:>11.3f}"
        )
    print()

    print("Per-zone lead share:")
    print("  " + " ".join(f"{r.name:<10}" for r in plan.riders))
    zones = [(0, 15, "flat        "), (15, 25, "4% climb    "), (25, 30, "1% false-fl ")]
    for lo, hi, label in zones:
        shares = [plan.pull_fractions[i, lo:hi].mean() for i in range(args.n_riders)]
        print(f"  {label}  " + "  ".join(f"{s:>8.2f}" for s in shares))
    print()

    if args.n_riders > 2:
        n_p = plan.position_shares.shape[2]
        pos_idx = np.arange(1, n_p + 1, dtype=float)
        avg_pos = np.einsum("isp,p->is", plan.position_shares, pos_idx)
        print("Average paceline position (1 = lead, N = back) per zone:")
        print("  " + " ".join(f"{r.name:<10}" for r in plan.riders))
        for lo, hi, label in zones:
            avgs = [avg_pos[i, lo:hi].mean() for i in range(args.n_riders)]
            print(f"  {label}  " + "  ".join(f"{v:>8.2f}" for v in avgs))
        print()

    schedule_png = fig_dir / "paceline_schedule.png"
    heatmap_png = fig_dir / "paceline_position_heatmap.png"
    plot_paceline_schedule(plan, save_path=schedule_png)
    plot_position_heatmap(plan, save_path=heatmap_png)
    print(f"Saved schedule plot to {schedule_png}")
    print(f"Saved position heatmap to {heatmap_png}")

    np.savez_compressed(
        args.out_dir / "paceline_plan.npz",
        position_shares=plan.position_shares,
        pull_fractions=plan.pull_fractions,
        avg_powers_w=plan.avg_powers_w,
        energies_kj=plan.energies_kj,
        cp_margins=plan.cp_margins,
        draft_factors=np.array(plan.draft_factors),
        names=np.array([r.name for r in plan.riders]),
    )


if __name__ == "__main__":
    main()
