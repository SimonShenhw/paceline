"""Project a wind vector onto the direction of travel.

Sign convention: positive = headwind (slows you down), negative =
tailwind. ``wind_dir_from_deg`` follows the meteorological convention —
the compass direction the wind is blowing **from** (0 = north, 90 =
east). ``segment_bearing_deg`` is the direction of travel on the same
compass (0 = heading north).

Math: a wind blowing from direction ``φ_w`` projected onto a heading
``φ_t`` contributes ``|w| · cos(φ_w − φ_t)`` along the heading. Wind
blowing from north (``φ_w = 0``) onto a rider heading north
(``φ_t = 0``) gives a positive (head)wind; reverse the rider's heading
and the same wind becomes a tailwind.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def project_wind_along_bearing(
    wind_speed_ms: npt.ArrayLike,
    wind_dir_from_deg: npt.ArrayLike,
    segment_bearing_deg: npt.ArrayLike,
) -> np.ndarray:
    """Wind component along the direction of travel (m/s).

    Inputs broadcast like NumPy. Returns a float ndarray.
    """
    angle_rad = np.deg2rad(
        np.asarray(wind_dir_from_deg, dtype=float)
        - np.asarray(segment_bearing_deg, dtype=float)
    )
    return np.asarray(np.asarray(wind_speed_ms, dtype=float) * np.cos(angle_rad))
