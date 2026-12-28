"""Calibrate CdA / Crr from a real FIT ride.

Adds the reality layer the synthetic pipeline never needed:

* altitude smoothing (barometric noise → slope noise → watts)
* segment-level QC: drop coasting, stops, hard accel/decel segments
  where the steady-state assumption is nonsense
* Open-Meteo archive weather at the ride's actual time and place —
  hourly wind projected on each segment's bearing, plus air density
  from ambient temperature + surface pressure

Run::

    python scripts/calibrate_real_ride.py data/raw/morning_ride.fit --mass 96
"""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from paceline.calibration.fit import fit_power_likelihood, to_arviz
from paceline.calibration.plots import plot_posterior, plot_trace
from paceline.data import load_fit
from paceline.data.segments import derive_segments
from paceline.weather.open_meteo import ARCHIVE_URL, FORECAST_URL
from paceline.weather.projection import project_wind_along_bearing

R_SPECIFIC_DRY_AIR = 287.05  # J/(kg·K)


def fetch_weather(lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
    """Hourly wind + temperature + pressure; archive first, forecast fallback."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "wind_speed_10m,wind_direction_10m,temperature_2m,surface_pressure",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    for url in (ARCHIVE_URL, FORECAST_URL):
        try:
            with httpx.Client(timeout=30.0) as client:
                r = client.get(url, params=params)
            if r.status_code != 200:
                continue
            h = r.json()["hourly"]
            df = pd.DataFrame(
                {
                    "wind_speed_ms": h["wind_speed_10m"],
                    "wind_dir_from_deg": h["wind_direction_10m"],
                    "temperature_c": h["temperature_2m"],
                    "surface_pressure_hpa": h["surface_pressure"],
                },
                index=pd.DatetimeIndex(pd.to_datetime(h["time"], utc=True), name="timestamp"),
                dtype=float,
            )
        except (httpx.HTTPError, KeyError, TypeError, ValueError, OverflowError):
            continue
        if df.index.hasnans or not df.index.is_unique or not np.isfinite(df).all().all():
            continue
        if not df.empty:
            source = "archive" if url == ARCHIVE_URL else "forecast"
            print(f"  weather source: {source} ({len(df)} hourly records)")
            return df
    raise RuntimeError("no weather data from either endpoint")


def qc_segments(ride: pd.DataFrame, segs: pd.DataFrame, mass: float) -> pd.DataFrame:
    """Attach QC stats from the raw per-second slices and filter.

    Keeps segments where the steady-state assumption is defensible:
    pedaling throughout, no stops, kinetic-energy change small relative
    to work done.
    """
    stats = []
    for _, row in segs.iterrows():
        i_lo, i_hi = int(row["start_idx"]), int(row["end_idx"])
        chunk = ride.iloc[i_lo : i_hi + 1]
        v = chunk["speed"].astype(float)
        p = chunk["power"].astype(float)
        seg_time_s = (chunk.index[-1] - chunk.index[0]).total_seconds()

        v_start = float(v.iloc[:5].mean())
        v_end = float(v.iloc[-5:].mean())
        d_ke = 0.5 * mass * (v_end**2 - v_start**2)
        work = float(p.mean()) * max(seg_time_s, 1.0)

        stats.append(
            {
                "coast_frac": float(((v > 2.0) & (p < 20)).mean()),
                "min_speed": float(v.min()),
                "ke_ratio": abs(d_ke) / max(abs(work), 1.0),
                "n_records": len(chunk),
                "seg_time_s": seg_time_s,
                "mid_time": chunk.index[len(chunk) // 2],
            }
        )
    segs = segs.join(pd.DataFrame(stats, index=segs.index))

    keep = (
        (segs["coast_frac"] < 0.10)
        & (segs["min_speed"] > 1.5)
        & (segs["ke_ratio"] < 0.20)
        & (segs["mean_power"] > 60.0)
        & (segs["mean_speed"] > 3.5)
        & (segs["n_records"] >= 10)
        & (segs["slope"].abs() < 0.10)
    )
    dropped = {
        "coasting": int((~(segs["coast_frac"] < 0.10)).sum()),
        "stops": int((~(segs["min_speed"] > 1.5)).sum()),
        "accel(KE)": int((~(segs["ke_ratio"] < 0.20)).sum()),
        "soft-pedal": int((~(segs["mean_power"] > 60.0)).sum()),
        "slow": int((~(segs["mean_speed"] > 3.5)).sum()),
    }
    print(f"  QC: {len(segs)} segments → {int(keep.sum())} kept")
    print(f"      drop reasons (overlapping): {dropped}")
    return segs[keep].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument(
        "--mass",
        type=float,
        default=96.0,
        help="rider + bike + kit total kg (default 96 = 86 body + 10 bike/gear)",
    )
    parser.add_argument(
        "--masses",
        type=str,
        default=None,
        help="comma-separated per-file masses (kg), same order as paths; overrides --mass",
    )
    parser.add_argument("--segment-m", type=float, default=300.0)
    parser.add_argument("--sigma-scale", type=float, default=50.0)
    parser.add_argument("--num-warmup", type=int, default=800)
    parser.add_argument("--num-samples", type=int, default=800)
    parser.add_argument("--no-wind", action="store_true", help="skip weather fetch, assume calm")
    parser.add_argument(
        "--wind-scale",
        type=float,
        default=0.6,
        help="10 m wind → rider-height factor (log profile, suburban roughness ≈ 0.5-0.7)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    results = []

    if args.masses:
        masses = [float(x) for x in args.masses.split(",")]
        if len(masses) != len(args.paths):
            raise SystemExit(f"--masses has {len(masses)} values for {len(args.paths)} paths")
    else:
        masses = [args.mass] * len(args.paths)

    for path, mass in zip(args.paths, masses, strict=True):
        print("=" * 70)
        print(f"ride: {path.name}   (mass = {mass:.1f} kg)")
        try:
            ride = load_fit(path)
        except Exception as exc:
            print(f"  skipped: could not read FIT file ({exc})")
            continue

        required = ("power", "speed", "altitude", "position_lat", "position_lon")
        missing = [
            col
            for col in required
            if col not in ride or not np.isfinite(pd.to_numeric(ride[col], errors="coerce")).any()
        ]
        if missing:
            print(f"  skipped: missing data for {', '.join(missing)}")
            continue
        ride = ride[ride["power"].notna() & ride["speed"].notna()]

        # Barometric altitude → rolling median kills the 1-2 m jitter that
        # otherwise turns into ±50 W of slope noise at 300 m segments.
        ride = ride.copy()
        ride["altitude"] = ride["altitude"].rolling(15, center=True, min_periods=1).median()

        segs = derive_segments(ride, target_length_m=args.segment_m)
        if segs.empty:
            print("  skipped: too few usable GPS points to form a segment")
            continue
        segs = qc_segments(ride, segs, mass)
        if len(segs) < 20:
            print("  skipped: too few clean segments")
            continue

        # --- weather -----------------------------------------------------
        rho = 1.225
        winds = np.zeros(len(segs))
        if not args.no_wind:
            lat = float(segs["start_lat"].median())
            lon = float(segs["start_lon"].median())
            day0 = ride.index.min().strftime("%Y-%m-%d")
            day1 = ride.index.max().strftime("%Y-%m-%d")
            try:
                wx = fetch_weather(lat, lon, day0, day1)
            except RuntimeError:
                print("  skipped: weather unavailable. Use --no-wind to assume calm conditions.")
                continue

            mid_times = pd.DatetimeIndex(segs["mid_time"])
            angle = np.deg2rad(wx["wind_dir_from_deg"].to_numpy())
            comp = pd.DataFrame(
                {
                    "u": wx["wind_speed_ms"].to_numpy() * np.cos(angle),
                    "v": wx["wind_speed_ms"].to_numpy() * np.sin(angle),
                    "t": wx["temperature_c"].to_numpy(),
                    "p": wx["surface_pressure_hpa"].to_numpy(),
                },
                index=wx.index,
            )
            joint = (
                comp.reindex(comp.index.union(mid_times)).interpolate(method="time").loc[mid_times]
            )
            speed = np.hypot(joint["u"], joint["v"]).to_numpy() * args.wind_scale
            direction = (np.rad2deg(np.arctan2(joint["v"], joint["u"])) + 360.0) % 360.0
            winds = project_wind_along_bearing(speed, direction, segs["bearing_deg"].to_numpy())

            t_mean = float(joint["t"].mean())
            p_mean = float(joint["p"].mean())
            rho = p_mean * 100.0 / (R_SPECIFIC_DRY_AIR * (t_mean + 273.15))
            print(
                f"  ambient: {t_mean:.1f} °C, {p_mean:.0f} hPa → rho = {rho:.3f} kg/m³"
                f"   wind {speed.mean():.1f} m/s avg, along-segment [{winds.min():+.1f}, {winds.max():+.1f}]"
            )

        # --- fit ----------------------------------------------------------
        surface_idx = np.zeros(len(segs), dtype=np.int32)  # Boston: all asphalt
        mcmc = fit_power_likelihood(
            speeds=segs["mean_speed"].to_numpy(dtype=float),
            slopes=segs["slope"].to_numpy(dtype=float),
            winds=np.asarray(winds, dtype=float),
            surface_idx=surface_idx,
            n_surfaces=1,
            mass=mass,
            obs_power=segs["mean_power"].to_numpy(dtype=float),
            rho=rho,
            sigma_scale=args.sigma_scale,
            num_warmup=args.num_warmup,
            num_samples=args.num_samples,
            num_chains=2,
            seed=0,
        )
        samples = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}

        cda_med, cda_lo, cda_hi = np.quantile(samples["cda"], [0.5, 0.025, 0.975])
        crr_med, crr_lo, crr_hi = np.quantile(samples["crr_surface"][:, 0], [0.5, 0.025, 0.975])
        sig_med = float(np.quantile(samples["sigma"], 0.5))
        print(f"\n  posterior ({len(segs)} segments):")
        print(f"    CdA   median {cda_med:.3f}   95% CI [{cda_lo:.3f}, {cda_hi:.3f}]")
        print(f"    Crr   median {crr_med:.4f}  95% CI [{crr_lo:.4f}, {crr_hi:.4f}]")
        print(f"    sigma median {sig_med:.1f} W")

        import arviz as az

        idata = to_arviz(mcmc, coords={"surface": ["asphalt"]}, dims={"crr_surface": ["surface"]})
        summ = az.summary(idata, var_names=["cda", "crr_surface", "sigma"], kind="diagnostics")
        print(
            f"    max R-hat {float(summ['r_hat'].max()):.3f}   min ESS {float(summ['ess_bulk'].min()):.0f}"
        )

        stem = path.stem
        plot_posterior(idata, save_path=fig_dir / f"real_{stem}_posterior.png")
        plot_trace(idata, save_path=fig_dir / f"real_{stem}_trace.png")

        results.append(
            {
                "ride": stem,
                "n_seg": len(segs),
                "rho": rho,
                "cda": (cda_lo, cda_med, cda_hi),
                "crr": (crr_lo, crr_med, crr_hi),
                "sigma": sig_med,
                "arrays": (
                    segs["mean_speed"].to_numpy(dtype=float),
                    segs["slope"].to_numpy(dtype=float),
                    np.asarray(winds, dtype=float),
                    segs["mean_power"].to_numpy(dtype=float),
                    np.full(len(segs), mass, dtype=float),
                    np.full(len(segs), rho, dtype=float),
                ),
            }
        )

    if not results:
        raise SystemExit("No rides could be calibrated.")

    if len(results) > 1:
        print("=" * 70)
        print("cross-ride consistency:")
        for r in results:
            print(
                f"  {r['ride']:<22} n={r['n_seg']:>3}  rho={r['rho']:.3f}"
                f"  CdA {r['cda'][1]:.3f} [{r['cda'][0]:.3f},{r['cda'][2]:.3f}]"
                f"  Crr {r['crr'][1]:.4f} [{r['crr'][0]:.4f},{r['crr'][2]:.4f}]"
                f"  σ {r['sigma']:.0f} W"
            )

        # --- joint fit: shared CdA/Crr, pooled segments -------------------
        speeds = np.concatenate([r["arrays"][0] for r in results])
        slopes = np.concatenate([r["arrays"][1] for r in results])
        winds_all = np.concatenate([r["arrays"][2] for r in results])
        powers = np.concatenate([r["arrays"][3] for r in results])
        masses_all = np.concatenate([r["arrays"][4] for r in results])
        n_total = len(speeds)
        rho_joint = float(
            np.average([r["rho"] for r in results], weights=[r["n_seg"] for r in results])
        )

        mcmc_joint = fit_power_likelihood(
            speeds=speeds,
            slopes=slopes,
            winds=winds_all,
            surface_idx=np.zeros(n_total, dtype=np.int32),
            n_surfaces=1,
            mass=masses_all,  # per-segment: rider weight changed across the cut
            obs_power=powers,
            rho=rho_joint,
            sigma_scale=args.sigma_scale,
            num_warmup=args.num_warmup,
            num_samples=args.num_samples,
            num_chains=2,
            seed=0,
        )
        sj = {k: np.asarray(v) for k, v in mcmc_joint.get_samples().items()}
        cda_q = np.quantile(sj["cda"], [0.025, 0.5, 0.975])
        crr_q = np.quantile(sj["crr_surface"][:, 0], [0.025, 0.5, 0.975])
        sig_q = float(np.quantile(sj["sigma"], 0.5))
        print(f"\njoint fit ({n_total} segments, rho={rho_joint:.3f}):")
        print(f"  CdA   median {cda_q[1]:.3f}   95% CI [{cda_q[0]:.3f}, {cda_q[2]:.3f}]")
        print(f"  Crr   median {crr_q[1]:.4f}  95% CI [{crr_q[0]:.4f}, {crr_q[2]:.4f}]")
        print(f"  sigma median {sig_q:.1f} W")

        import arviz as az

        idata_j = to_arviz(
            mcmc_joint, coords={"surface": ["asphalt"]}, dims={"crr_surface": ["surface"]}
        )
        summ_j = az.summary(idata_j, var_names=["cda", "crr_surface", "sigma"], kind="diagnostics")
        print(
            f"  max R-hat {float(summ_j['r_hat'].max()):.3f}   min ESS {float(summ_j['ess_bulk'].min()):.0f}"
        )
        plot_posterior(idata_j, save_path=fig_dir / "real_joint_posterior.png")
        np.savez_compressed(
            args.out_dir / "real_calibration.npz",
            cda=sj["cda"],
            crr=sj["crr_surface"][:, 0],
            sigma=sj["sigma"],
            rho=rho_joint,
            mass=float(masses_all.mean()),
            n_segments=n_total,
        )
        print(f"  saved to {args.out_dir / 'real_calibration.npz'}")

        # --- hierarchical fit: per-ride CdA (drafting share varies by ride),
        #     shared Crr (same roads + tires), per-ride sigma ----------------
        import jax
        import jax.numpy as jnp
        import numpyro
        import numpyro.distributions as dist
        from numpyro.infer import MCMC, NUTS

        from paceline.core.physics import power_required as p_req

        rhos_all = np.concatenate([r["arrays"][5] for r in results])
        ride_idx = np.repeat(np.arange(len(results)), [r["n_seg"] for r in results])
        n_rides = len(results)

        def multiride_model(speeds, slopes, winds, masses_seg, rhos_seg, ride_ix, obs=None):
            cda_pop = numpyro.sample("cda_pop", dist.LogNormal(jnp.log(0.28), 0.3))
            tau = numpyro.sample("tau", dist.HalfNormal(0.3))
            with numpyro.plate("rides", n_rides):
                z = numpyro.sample("z_ride", dist.Normal(0.0, 1.0))
                sigma_ride = numpyro.sample("sigma_ride", dist.HalfNormal(args.sigma_scale))
            cda_ride = numpyro.deterministic("cda_ride", cda_pop * jnp.exp(z * tau))
            # Tire-informed prior: training-tire on rough urban asphalt sits
            # 0.0055-0.0090 (drum values +25-40 % road penalty). Without this
            # the flat-terrain narrow-speed data lets Crr wander the ridge.
            crr = numpyro.sample("crr", dist.LogNormal(jnp.log(0.007), 0.25))
            p_pred = p_req(speeds, slopes, winds, masses_seg, crr, cda_ride[ride_ix], rhos_seg)
            with numpyro.plate("segments", len(speeds)):
                numpyro.sample("obs", dist.Normal(p_pred, sigma_ride[ride_ix]), obs=obs)

        mcmc_h = MCMC(
            NUTS(multiride_model, target_accept_prob=0.9),
            num_warmup=args.num_warmup,
            num_samples=args.num_samples,
            num_chains=2,
            progress_bar=False,
            chain_method="sequential",
        )
        mcmc_h.run(
            jax.random.PRNGKey(0),
            speeds=jnp.asarray(speeds),
            slopes=jnp.asarray(slopes),
            winds=jnp.asarray(winds_all),
            masses_seg=jnp.asarray(masses_all),
            rhos_seg=jnp.asarray(rhos_all),
            ride_ix=jnp.asarray(ride_idx),
            obs=jnp.asarray(powers),
        )
        sh = {k: np.asarray(v) for k, v in mcmc_h.get_samples().items()}

        print(
            f"\nhierarchical fit (shared Crr, per-ride CdA; {n_total} segments, {n_rides} rides):"
        )
        crr_h = np.quantile(sh["crr"], [0.025, 0.5, 0.975])
        pop_h = np.quantile(sh["cda_pop"], [0.025, 0.5, 0.975])
        tau_h = float(np.quantile(sh["tau"], 0.5))
        print(f"  Crr (shared)  median {crr_h[1]:.4f}  95% CI [{crr_h[0]:.4f}, {crr_h[2]:.4f}]")
        print(f"  CdA_pop       median {pop_h[1]:.3f}   95% CI [{pop_h[0]:.3f}, {pop_h[2]:.3f}]")
        print(f"  tau (log-sd of ride CdA)  median {tau_h:.3f}")
        print(f"  corr(CdA_pop, Crr) = {np.corrcoef(sh['cda_pop'], sh['crr'])[0, 1]:+.3f}")
        print(f"\n  {'ride':<22} {'CdA_ride':>9}  95% CI            sigma_W")
        for j, r in enumerate(results):
            q = np.quantile(sh["cda_ride"][:, j], [0.025, 0.5, 0.975])
            sig_j = float(np.quantile(sh["sigma_ride"][:, j], 0.5))
            print(f"  {r['ride']:<22} {q[1]:>9.3f}  [{q[0]:.3f}, {q[2]:.3f}]   {sig_j:>5.0f}")

        import arviz as az

        samples_by_chain = {
            k: np.asarray(v) for k, v in mcmc_h.get_samples(group_by_chain=True).items()
        }
        idata_h = az.from_dict({"posterior": samples_by_chain})
        summ_h = az.summary(idata_h, var_names=["cda_pop", "crr", "tau"], kind="diagnostics")
        print(
            f"\n  max R-hat {float(summ_h['r_hat'].max()):.3f}   min ESS {float(summ_h['ess_bulk'].min()):.0f}"
        )

        np.savez_compressed(
            args.out_dir / "real_calibration_hier.npz",
            cda_pop=sh["cda_pop"],
            cda_ride=sh["cda_ride"],
            crr=sh["crr"],
            tau=sh["tau"],
            sigma_ride=sh["sigma_ride"],
            ride_names=np.array([r["ride"] for r in results]),
        )
        print(f"  saved to {args.out_dir / 'real_calibration_hier.npz'}")


if __name__ == "__main__":
    main()
