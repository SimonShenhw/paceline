"""Load Garmin/Wahoo .fit ride files into a tidy DataFrame."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fitparse import FitFile

_RECORD_FIELDS = (
    "timestamp",
    "position_lat",
    "position_long",
    "altitude",
    "enhanced_altitude",
    "speed",
    "enhanced_speed",
    "power",
    "heart_rate",
    "cadence",
    "temperature",
    "distance",
    "grade",
)

_SEMI_TO_DEG = 180.0 / 2**31


def load_fit(path: str | Path) -> pd.DataFrame:
    """Parse a .fit file and return a per-second record DataFrame.

    Lat/lon are converted from semicircles to degrees. ``enhanced_*`` fields
    take precedence over their plain counterparts when both are present.
    """
    path = Path(path)
    fit = FitFile(str(path))
    rows: list[dict[str, Any]] = []
    for msg in fit.get_messages("record"):
        row: dict[str, Any] = {}
        for field in msg:
            if field.name in _RECORD_FIELDS:
                row[field.name] = field.value
        if row:
            rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    if "position_lat" in df.columns:
        df["position_lat"] = df["position_lat"].astype(float) * _SEMI_TO_DEG
    if "position_long" in df.columns:
        df["position_long"] = df["position_long"].astype(float) * _SEMI_TO_DEG
        df = df.rename(columns={"position_long": "position_lon"})

    if "enhanced_altitude" in df.columns:
        df["altitude"] = df["enhanced_altitude"].combine_first(df.get("altitude"))
        df = df.drop(columns=["enhanced_altitude"])
    if "enhanced_speed" in df.columns:
        df["speed"] = df["enhanced_speed"].combine_first(df.get("speed"))
        df = df.drop(columns=["enhanced_speed"])

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.set_index("timestamp").sort_index()

    return df
