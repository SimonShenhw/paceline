"""End-to-end demo: synthesize a 1-hour out-and-back ride, run the
full calibration pipeline, save posterior plots.

Run::

    python scripts/run_full_pipeline.py --seconds 3600 --seed 0

Outputs go to ``data/processed/``:

    figures/{trace,posterior,corner}.png    posterior diagnostics
    posterior/full_pipeline.npz             samples + truth
"""

from __future__ import annotations

import argparse
from pathlib import Path

import arviz as az
import numpy as np

from paceline import calibrate_ride
from paceline.calibration import (
    plot_cda_crr_corner,
    plot_posterior,
    plot_trace,
    synthesize_track,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--num-warmup", type=int, default=800)
    parser.add_argument("--num-samples", type=int, default=800)
    parser.add_argument("--num-chains", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-segment-length-m", type=float, default=200.0)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    figures_dir = args.out_dir / "figures"
    posterior_dir = args.out_dir / "posterior"
    figures_dir.mkdir(parents=True, exist_ok=True)
    posterior_dir.mkdir(parents=True, exist_ok=True)

    print(f"Synthesizing {args.seconds}-second ride (seed {args.seed})...")
    track = synthesize_track(n_seconds=args.seconds, one_way_m=4000.0, seed=args.seed)
    print(f"  collected {len(track.ride)} per-second records")
    print(f"  truth CdA = {track.true_cda:.4f}")
    for surf, val in track.true_crr_by_surface.items():
        print(f"  truth Crr[{surf}] = {val:.5f}")

    print("\nRunning NUTS...")
    res = calibrate_ride(
        track.ride,
        mass=track.mass,
        target_segment_length_m=args.target_segment_length_m,
        num_warmup=args.num_warmup,
        num_samples=args.num_samples,
        num_chains=args.num_chains,
        seed=args.seed,
        progress_bar=True,
    )

    samples = {k: np.asarray(v) for k, v in res.mcmc.get_samples().items()}
    print(f"\n  segments derived: {len(res.segments)}")
    print(f"  surfaces seen   : {res.surfaces}")
    print("\nPosterior summary:")
    cda_med, cda_lo, cda_hi = np.quantile(samples["cda"], [0.5, 0.025, 0.975])
    print(
        f"  CdA           median {cda_med:.4f}  95% CI [{cda_lo:.4f}, {cda_hi:.4f}]   truth {track.true_cda:.4f}"
    )
    for k, surf in enumerate(res.surfaces):
        med, lo, hi = np.quantile(samples["crr_surface"][:, k], [0.5, 0.025, 0.975])
        truth_str = (
            f"   truth {track.true_crr_by_surface.get(surf, float('nan')):.5f}"
            if surf in track.true_crr_by_surface
            else ""
        )
        print(f"  Crr[{surf:<16}] median {med:.5f}  95% CI [{lo:.5f}, {hi:.5f}]{truth_str}")

    summary = az.summary(res.idata, var_names=["cda", "crr_surface", "sigma"], kind="diagnostics")
    print(f"\n  max R-hat: {float(summary['r_hat'].max()):.3f}")
    print(f"  min ESS  : {float(summary['ess_bulk'].min()):.0f}")

    print("\nRendering plots...")
    plot_trace(res.idata, save_path=figures_dir / "trace.png")
    plot_posterior(
        res.idata,
        truth_cda=track.true_cda,
        truth_crr_by_surface=track.true_crr_by_surface,
        save_path=figures_dir / "posterior.png",
    )
    plot_cda_crr_corner(res.idata, save_path=figures_dir / "corner.png")
    for name in ("trace", "posterior", "corner"):
        size = (figures_dir / f"{name}.png").stat().st_size
        print(f"  {name}.png   ({size // 1024} KB)")

    np.savez_compressed(
        posterior_dir / "full_pipeline.npz",
        cda=samples["cda"],
        crr_surface=samples["crr_surface"],
        sigma=samples["sigma"],
        true_cda=track.true_cda,
        true_crr=np.array([track.true_crr_by_surface.get(s, np.nan) for s in res.surfaces]),
        surfaces=np.array(res.surfaces),
    )
    print(f"\nSaved samples to {posterior_dir / 'full_pipeline.npz'}")


if __name__ == "__main__":
    main()
