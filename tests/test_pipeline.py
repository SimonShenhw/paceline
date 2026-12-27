from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from paceline import calibrate_ride
from paceline.calibration import SyntheticTrack, synthesize_track


@pytest.fixture(scope="module")
def small_track() -> SyntheticTrack:
    return synthesize_track(n_seconds=900, seed=0)


def test_synthesize_track_returns_per_second_records(small_track: SyntheticTrack) -> None:
    df = small_track.ride
    assert isinstance(df, pd.DataFrame)
    assert df.index.name == "timestamp"
    assert {"position_lat", "position_lon", "altitude", "speed", "power"}.issubset(df.columns)
    assert len(df) > 100
    assert (df["speed"] > 0).all()


def test_synthesize_track_visits_outbound_and_returns() -> None:
    """A long-enough ride: rider hits the far end, turns around, comes home."""
    track = synthesize_track(n_seconds=4500, one_way_m=4000.0, seed=0)
    df = track.ride
    last_lat = float(df["position_lat"].iloc[-1])
    first_lat = float(df["position_lat"].iloc[0])
    max_lat = float(df["position_lat"].max())
    assert max_lat > first_lat + 1e-3, "rider never made forward progress"
    assert abs(last_lat - first_lat) < 1e-3, "rider didn't return to start"


def test_synthesize_track_visits_a_gravel_zone(small_track: SyntheticTrack) -> None:
    """Default surface zones include a gravel section ~60-85% of the way out."""
    surfaces_in_zones = {z[2] for z in small_track.surface_zones}
    assert "gravel" in surfaces_in_zones


@pytest.mark.slow
def test_calibrate_ride_recovers_track_truth() -> None:
    track = synthesize_track(n_seconds=4500, one_way_m=4000.0, seed=3)
    res = calibrate_ride(
        track.ride,
        mass=track.mass,
        target_segment_length_m=200.0,
        num_warmup=500,
        num_samples=500,
        num_chains=2,
        seed=0,
    )
    assert {"asphalt_smooth", "gravel"}.issubset(res.surfaces)

    samples = {k: np.asarray(v) for k, v in res.mcmc.get_samples().items()}
    cda_lo, cda_hi = np.quantile(samples["cda"], [0.025, 0.975])
    assert cda_lo < track.true_cda < cda_hi, (
        f"CdA truth {track.true_cda} not in 95% CI [{cda_lo:.4f}, {cda_hi:.4f}]"
    )

    for k, surf in enumerate(res.surfaces):
        if surf in track.true_crr_by_surface:
            lo, hi = np.quantile(samples["crr_surface"][:, k], [0.025, 0.975])
            assert lo < track.true_crr_by_surface[surf] < hi, (
                f"Crr[{surf}] truth {track.true_crr_by_surface[surf]} "
                f"not in 95% CI [{lo:.5f}, {hi:.5f}]"
            )


def test_calibrate_ride_rejects_missing_columns() -> None:
    bad = pd.DataFrame(
        {"position_lat": [40.0, 40.001], "position_lon": [-105.0, -105.0], "altitude": [0.0, 1.0]},
        index=pd.DatetimeIndex(pd.date_range("2025-06-01", periods=2, freq="1s"), name="timestamp"),
    )
    with pytest.raises(ValueError, match=r"speed.*power"):
        calibrate_ride(bad, mass=75.0)
