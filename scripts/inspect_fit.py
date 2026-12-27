"""Quick-look EDA for a raw FIT ride before calibration.

Run::

    python scripts/inspect_fit.py data/raw/morning_ride.fit
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from paceline.data import load_fit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()

    for path in args.paths:
        df = load_fit(path)
        print("=" * 70)
        print(f"file: {path.name}")
        print(f"records: {len(df)}")
        if df.empty:
            continue
        print(f"columns: {list(df.columns)}")
        print(f"time:  {df.index.min()}  →  {df.index.max()}")
        dur_s = (df.index.max() - df.index.min()).total_seconds()
        print(
            f"duration: {dur_s / 60:.1f} min   sampling gaps>2s: {(df.index.to_series().diff().dt.total_seconds() > 2).sum()}"
        )

        if "position_lat" in df.columns:
            ok = df["position_lat"].notna()
            print(
                f"GPS: {ok.sum()}/{len(df)} fixes, "
                f"lat [{df['position_lat'].min():.4f}, {df['position_lat'].max():.4f}], "
                f"lon [{df['position_lon'].min():.4f}, {df['position_lon'].max():.4f}]"
            )
        if "altitude" in df.columns:
            print(f"altitude: [{df['altitude'].min():.0f}, {df['altitude'].max():.0f}] m")

        for col in ("speed", "power", "heart_rate", "cadence", "temperature"):
            if col in df.columns:
                s = df[col].astype(float)
                pct_zero = float((s == 0).mean() * 100)
                print(
                    f"{col:<11} n={s.notna().sum():>5}  mean={s.mean():8.2f}  "
                    f"median={s.median():8.2f}  p95={s.quantile(0.95):8.2f}  "
                    f"max={s.max():8.2f}  zeros={pct_zero:5.1f}%"
                )
            else:
                print(f"{col:<11} MISSING")

        if "speed" in df.columns:
            v = df["speed"].astype(float)
            moving = v > 1.0
            print(
                f"moving time: {moving.mean() * 100:.1f}%  avg moving speed: {v[moving].mean() * 3.6:.1f} km/h"
            )
        if {"speed", "power"}.issubset(df.columns):
            v = df["speed"].astype(float)
            p = df["power"].astype(float)
            coasting = (v > 2.0) & (p < 20)
            print(f"coasting (v>2 m/s, P<20 W): {coasting.mean() * 100:.1f}% of records")


if __name__ == "__main__":
    main()
