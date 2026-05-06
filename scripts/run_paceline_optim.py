"""Optimize a 2-rider paceline rotation over a mixed-terrain course.

Two riders with contrasting attributes share the workload across a
synthetic 6-km course (flat → gentle climb → false-flat). The LP
minimizes the worst rider's average-power-to-CP ratio.

Run::

    python scripts/run_paceline_optim.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from paceline.optim import Rider, optimize_pulls, plot_paceline_schedule


def _build_course() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Three-zone course: 3 km flat, 2 km @ 4% climb, 1 km false-flat 1%.
    Group speeds chosen to be sustainable for both riders at moderate effort.
    """
    flat = (np.full(15, 200.0), np.zeros(15), np.zeros(15), np.full(15, 9.0))
    climb = (np.full(10, 200.0), np.full(10, 0.04), np.zeros(10), np.full(10, 5.5))
    false_flat = (np.full(5, 200.0), np.full(5, 0.01), np.zeros(5), np.full(5, 8.0))
    return tuple(np.concatenate([flat[k], climb[k], false_flat[k]]) for k in range(4))  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--follower-factor", type=float, default=0.65)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    riders = [
        Rider("Climber",  mass=58.0, cda=0.38, crr=0.0040, cp=280.0),
        Rider("Rouleur",  mass=82.0, cda=0.26, crr=0.0050, cp=320.0),
    ]
    lengths, slopes, winds, speeds = _build_course()

    plan = optimize_pulls(
        riders, lengths, slopes, winds, speeds,
        follower_factor=args.follower_factor,
        objective="min_max_cp_margin",
    )

    print(f"Course: {len(lengths)} segments, total {lengths.sum() / 1000:.1f} km")
    print(f"Total time: {plan.total_time_s / 60:.2f} min")
    print()

    print(f"{'Rider':<10} {'pull share':>12} {'energy (kJ)':>13} {'avg W':>8} {'CP margin':>11}")
    for i, r in enumerate(plan.riders):
        share = float(plan.pull_fractions[i].mean())
        avg_w = float(plan.energies_kj[i] * 1000.0 / plan.total_time_s)
        print(
            f"{r.name:<10} {share:>11.3f}  {plan.energies_kj[i]:>12.2f}  "
            f"{avg_w:>7.1f}  {plan.cp_margins[i]:>11.3f}"
        )
    print()

    print("Per-zone pull share (Climber / Rouleur):")
    zones = [(0, 15, "flat"), (15, 25, "4% climb"), (25, 30, "1% false-flat")]
    for lo, hi, label in zones:
        s_climber = plan.pull_fractions[0, lo:hi].mean()
        s_rouleur = plan.pull_fractions[1, lo:hi].mean()
        print(f"  {label:<14} {s_climber:.2f} / {s_rouleur:.2f}")

    out_png = fig_dir / "paceline_schedule.png"
    plot_paceline_schedule(plan, save_path=out_png)
    print(f"\nSaved schedule plot to {out_png}")

    np.savez_compressed(
        args.out_dir / "paceline_plan.npz",
        pull_fractions=plan.pull_fractions,
        avg_powers_w=plan.avg_powers_w,
        energies_kj=plan.energies_kj,
        cp_margins=plan.cp_margins,
        names=np.array([r.name for r in plan.riders]),
    )


if __name__ == "__main__":
    main()
