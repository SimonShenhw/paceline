"""Load .gpx track files into a tidy DataFrame."""

from __future__ import annotations

from pathlib import Path

import gpxpy
import pandas as pd


def load_gpx(path: str | Path) -> pd.DataFrame:
    """Flatten all tracks/segments/points in a .gpx file to one DataFrame.

    Columns: timestamp (index, UTC), position_lat, position_lon, altitude,
    plus any ``power`` / ``heart_rate`` / ``cadence`` extensions found.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        gpx = gpxpy.parse(fh)

    rows = []
    for track in gpx.tracks:
        for segment in track.segments:
            for pt in segment.points:
                rows.append(
                    {
                        "timestamp": pt.time,
                        "position_lat": pt.latitude,
                        "position_lon": pt.longitude,
                        "altitude": pt.elevation,
                        **_pull_extensions(pt),
                    }
                )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    return df.set_index("timestamp").sort_index()


def _pull_extensions(point: gpxpy.gpx.GPXTrackPoint) -> dict[str, float | int]:
    """Pull common Garmin TrackPointExtension fields if present."""
    out: dict[str, float | int] = {}
    for ext in point.extensions or []:
        for child in ext:
            tag = child.tag.split("}")[-1].lower()
            if tag in {"power", "hr", "heart_rate", "cad", "cadence", "atemp"} and child.text:
                key = {"hr": "heart_rate", "cad": "cadence", "atemp": "temperature"}.get(tag, tag)
                try:
                    out[key] = float(child.text)
                except ValueError:
                    pass
    return out
