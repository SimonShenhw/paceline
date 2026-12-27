"""Scan a directory of FIT files and classify indoor vs outdoor.

Outdoor = GPS fixes present and actually moving through space.
Prints a compact table sorted by date; use it to pick calibration inputs.

Run::

    python scripts/scan_fit_library.py "C:/Users/me/Downloads"
"""

from __future__ import annotations

import argparse
from pathlib import Path

from paceline.data import load_fit


def classify(path: Path) -> dict | None:
    try:
        df = load_fit(path)
    except Exception as e:  # noqa: BLE001 — corrupt files shouldn't kill the scan
        return {"name": path.name, "error": str(e)[:40]}
    if df.empty:
        return {"name": path.name, "error": "no records"}

    has_gps = "position_lat" in df.columns and df["position_lat"].notna().sum() > 60
    lat_range = float(df["position_lat"].max() - df["position_lat"].min()) if has_gps else 0.0
    outdoor = has_gps and lat_range > 0.005  # ~500 m of latitude movement

    out = {
        "name": path.name,
        "date": df.index.min().strftime("%m-%d"),
        "dur_min": (df.index.max() - df.index.min()).total_seconds() / 60,
        "outdoor": outdoor,
        "power": "power" in df.columns and df["power"].notna().mean() > 0.5,
        "avg_w": float(df["power"].mean()) if "power" in df.columns else float("nan"),
        "avg_kmh": float(df["speed"].mean() * 3.6) if "speed" in df.columns else float("nan"),
        "error": "",
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()

    rows = []
    # Files may end in upper-case ".FIT"; glob("*.fit") misses those on macOS and Linux.
    for path in sorted(p for p in args.directory.glob("*") if p.suffix.lower() == ".fit"):
        info = classify(path)
        if info:
            rows.append(info)

    print(f"{'file':<42} {'date':>5} {'min':>5} {'type':>8} {'avgW':>6} {'km/h':>6}")
    outdoor_files = []
    for r in rows:
        if r.get("error"):
            print(f"{r['name']:<42}  ERROR: {r['error']}")
            continue
        kind = "OUTDOOR" if r["outdoor"] else "indoor"
        if r["outdoor"] and r["power"]:
            outdoor_files.append(r["name"])
        print(
            f"{r['name']:<42} {r['date']:>5} {r['dur_min']:>5.0f} {kind:>8} "
            f"{r['avg_w']:>6.0f} {r['avg_kmh']:>6.1f}"
        )

    print(f"\noutdoor rides with power ({len(outdoor_files)}):")
    for n in outdoor_files:
        print(f"  {n}")


if __name__ == "__main__":
    main()
