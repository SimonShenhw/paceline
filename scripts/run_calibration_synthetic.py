"""End-to-end calibration on synthetic data: sample a known (CdA, Crr),
fit the model, print posterior diagnostics, save samples to disk.

Run::

    python scripts/run_calibration_synthetic.py --n-segments 200 --seed 0

Drops grouped samples + ground truth at
``data/processed/posterior/synthetic.npz`` for downstream plotting
without re-sampling. (NetCDF would be nicer but needs the netCDF4 /
h5netcdf optional dep — npz is dependency-free.)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import arviz as az
import numpy as np

from paceline.calibration import (
    fit_power_likelihood,
    synthesize_ride,
    to_arviz,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-segments", type=int, default=200)
    parser.add_argument("--num-warmup", type=int, default=1000)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--num-chains", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/posterior/synthetic.npz"),
    )
    args = parser.parse_args()

    truth = synthesize_ride(n_segments=args.n_segments, seed=args.seed)
    print(f"Generated {args.n_segments}-segment synthetic ride")
    print(f"  truth CdA = {truth.true_cda:.4f}")
    for k, s in enumerate(truth.surfaces):
        print(f"  truth Crr[{s}] = {truth.true_crr[k]:.5f}")

    print("\nRunning NUTS...")
    mcmc = fit_power_likelihood(
        speeds=truth.speeds,
        slopes=truth.slopes,
        winds=truth.winds,
        surface_idx=truth.surface_idx,
        n_surfaces=len(truth.surfaces),
        mass=truth.mass,
        obs_power=truth.powers,
        num_warmup=args.num_warmup,
        num_samples=args.num_samples,
        num_chains=args.num_chains,
        seed=args.seed,
        progress_bar=True,
    )
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}

    print("\nPosterior summary:")
    cda_med, cda_lo, cda_hi = np.quantile(samples["cda"], [0.5, 0.025, 0.975])
    print(
        f"  CdA           median {cda_med:.4f}  95% CI [{cda_lo:.4f}, {cda_hi:.4f}]   truth {truth.true_cda:.4f}"
    )
    for k, s in enumerate(truth.surfaces):
        med, lo, hi = np.quantile(samples["crr_surface"][:, k], [0.5, 0.025, 0.975])
        print(
            f"  Crr[{s:<16}]"
            f" median {med:.5f}  95% CI [{lo:.5f}, {hi:.5f}]   truth {truth.true_crr[k]:.5f}"
        )

    idata = to_arviz(
        mcmc,
        coords={"surface": truth.surfaces},
        dims={"crr_surface": ["surface"]},
    )
    summary = az.summary(idata, var_names=["cda", "crr_surface", "sigma"], kind="diagnostics")
    print(f"\n  max R-hat: {float(summary['r_hat'].max()):.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        cda=samples["cda"],
        crr_surface=samples["crr_surface"],
        sigma=samples["sigma"],
        true_cda=truth.true_cda,
        true_crr=truth.true_crr,
        surfaces=np.array(truth.surfaces),
    )
    print(f"\nSaved posterior to {args.out}")


if __name__ == "__main__":
    main()
