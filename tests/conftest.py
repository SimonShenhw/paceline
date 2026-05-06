from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture
def sample_gpx(tmp_path: Path) -> Path:
    """Tiny synthetic GPX with three points at 10s spacing."""
    content = textwrap.dedent(
        """\
        <?xml version="1.0" encoding="UTF-8"?>
        <gpx version="1.1" creator="paceline-test" xmlns="http://www.topografix.com/GPX/1/1">
          <trk>
            <name>test ride</name>
            <trkseg>
              <trkpt lat="40.0000" lon="-105.0000">
                <ele>1600.0</ele>
                <time>2025-06-01T12:00:00Z</time>
              </trkpt>
              <trkpt lat="40.0010" lon="-105.0000">
                <ele>1605.0</ele>
                <time>2025-06-01T12:00:10Z</time>
              </trkpt>
              <trkpt lat="40.0020" lon="-105.0000">
                <ele>1610.0</ele>
                <time>2025-06-01T12:00:20Z</time>
              </trkpt>
            </trkseg>
          </trk>
        </gpx>
        """
    )
    p = tmp_path / "ride.gpx"
    p.write_text(content, encoding="utf-8")
    return p
