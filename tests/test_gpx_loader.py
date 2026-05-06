from __future__ import annotations

from pathlib import Path

import pandas as pd

from paceline.data import load_gpx


def test_load_gpx_smoke(sample_gpx: Path) -> None:
    df = load_gpx(sample_gpx)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert df.index.name == "timestamp"
    assert {"position_lat", "position_lon", "altitude"}.issubset(df.columns)


def test_load_gpx_index_is_utc(sample_gpx: Path) -> None:
    df = load_gpx(sample_gpx)
    assert df.index.tz is not None
    assert str(df.index.tz) == "UTC"


def test_load_gpx_preserves_coordinates(sample_gpx: Path) -> None:
    df = load_gpx(sample_gpx)
    assert df["position_lat"].iloc[0] == 40.0
    assert df["position_lon"].iloc[0] == -105.0
    assert df["altitude"].iloc[-1] == 1610.0
