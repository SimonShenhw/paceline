"""Demonstrate why ignoring wind biases CdA / Crr posteriors.

Synthesize an out-and-back ride with a known steady crosswind component,
then calibrate it twice:
  (A) wind-aware: the per-segment ``mean_wind_along`` derived from the
      simulator is fed straight into the model.
  (B) wind-ignored: same data, but ``winds_along`` is forced to zero.

The bias direction is interpretable: a tailwind on the way out (positive
``wind_along`` going outbound, negative on return) cancels in the mean,
but the leg-asymmetry shows up in segment power. Force-zero wind
attributes those residuals to ``CdA`` instead, biasing it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from paceline import calibrate_ride
from paceline.calibration import synthesize_track


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=4500)
    parser.add_argument("--num-warmup", type=int, default=600)
    parser.add_argument("--num-samples", type=int, default=600)
    parser.add_argument("--num-chains", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wind-speed-ms", type=float, default=5.0)
    parser.add_argument("--wind-dir-from-deg", type=float, default=0.0)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    track = synthesize_track(
        n_seconds=args.seconds,
        one_way_m=4000.0,
        wind_speed_ms=args.wind_speed_ms,
        wind_dir_from_deg=args.wind_dir_from_deg,
        seed=args.seed,
    )
    print(
        f"Synthesized {len(track.ride)} per-second records — "
        f"wind {args.wind_speed_ms:.1f} m/s from {args.wind_dir_from_deg:.0f}°"
    )
    print(f"  truth CdA = {track.true_cda:.4f}")
    for surf, val in track.true_crr_by_surface.items():
        print(f"  truth Crr[{surf}] = {val:.5f}")

    print("\n[A] Wind-aware calibration (uses simulator's per-segment wind_along)")
    res_aware = calibrate_ride(
        track.ride,
        mass=track.mass,
        target_segment_length_m=200.0,
        num_warmup=args.num_warmup,
        num_samples=args.num_samples,
        num_chains=args.num_chains,
        seed=args.seed,
    )
    samples_aware = {k: np.asarray(v) for k, v in res_aware.mcmc.get_samples().items()}

    print("\n[B] Wind-ignored calibration (winds_along forced to zero)")
    n_seg = len(res_aware.segments)
    res_ignored = calibrate_ride(
        track.ride,
        mass=track.mass,
        target_segment_length_m=200.0,
        winds_along=np.zeros(n_seg, dtype=float),
        num_warmup=args.num_warmup,
        num_samples=args.num_samples,
        num_chains=args.num_chains,
        seed=args.seed,
    )
    samples_ignored = {k: np.asarray(v) for k, v in res_ignored.mcmc.get_samples().items()}

    def _summary(samples: dict, label: str, surfaces: list[str]) -> None:
        cda_med, cda_lo, cda_hi = np.quantile(samples["cda"], [0.5, 0.025, 0.975])
        cda_err = (cda_med - track.true_cda) / track.true_cda * 100
        print(f"\n  {label}:")
        print(
            f"    CdA  median {cda_med:.4f}  95% CI [{cda_lo:.4f}, {cda_hi:.4f}]"
            f"  truth {track.true_cda:.4f}  ({cda_err:+.1f}% bias)"
        )
        for k, surf in enumerate(surfaces):
            med, lo, hi = np.quantile(samples["crr_surface"][:, k], [0.5, 0.025, 0.975])
            true_val = track.true_crr_by_surface.get(surf, float("nan"))
            err = (med - true_val) / true_val * 100 if true_val == true_val else float("nan")
            print(
                f"    Crr[{surf:<14}] median {med:.5f}  95% CI [{lo:.5f}, {hi:.5f}]"
                f"  truth {true_val:.5f}  ({err:+.1f}% bias)"
            )

    print("\nResults:")
    _summary(samples_aware, "[A] wind-aware ", res_aware.surfaces)
    _summary(samples_ignored, "[B] wind-ignored", res_ignored.surfaces)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dir / "wind_bias_demo.npz",
        cda_aware=samples_aware["cda"],
        cda_ignored=samples_ignored["cda"],
        crr_aware=samples_aware["crr_surface"],
        crr_ignored=samples_ignored["crr_surface"],
        true_cda=track.true_cda,
        true_crr=np.array([track.true_crr_by_surface.get(s, np.nan) for s in res_aware.surfaces]),
        surfaces=np.array(res_aware.surfaces),
        wind_speed_ms=args.wind_speed_ms,
        wind_dir_from_deg=args.wind_dir_from_deg,
    )
    print(f"\nSaved samples to {args.out_dir / 'wind_bias_demo.npz'}")


if __name__ == "__main__":
    main()
