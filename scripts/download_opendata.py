"""Stage GoldenCheetah OpenData FIT files into ``data/raw/goldencheetah/``.

The corpus lives on OSF: https://osf.io/6hfpz . Total size is ~50 GB across
hundreds of riders; download a subset for development.

Usage::

    python scripts/download_opendata.py --riders 5 --out data/raw/goldencheetah

This is a Phase 0 placeholder — fill in once you've picked an OSF API client
(``osfclient`` is fine) or settled on rsync/wget against the public mirror.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--riders", type=int, default=5, help="number of riders to fetch")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw/goldencheetah"),
        help="output directory",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raise SystemExit(
        "Not implemented yet — see https://osf.io/6hfpz and pick an access path."
    )


if __name__ == "__main__":
    main()
