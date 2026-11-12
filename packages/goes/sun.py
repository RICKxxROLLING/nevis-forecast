"""Solar elevation, accurate to a fraction of a degree: enough to decide
whether visible imagery is usable and to correct its brightness for the sun
angle (NOAA's general solar position formula)."""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np


def solar_elevation(t: datetime, lat, lon):
    """Degrees above the horizon; `lat`/`lon` may be scalars or arrays."""
    doy = t.timetuple().tm_yday
    hour = t.hour + t.minute / 60 + t.second / 3600
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                       - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    lat_r = np.radians(np.asarray(lat, dtype="float64"))
    tst = hour * 60 + eqtime + 4 * np.asarray(lon, dtype="float64")
    ha = np.radians(tst / 4 - 180)
    cosz = np.sin(lat_r) * math.sin(decl) + np.cos(lat_r) * math.cos(decl) * np.cos(ha)
    el = 90 - np.degrees(np.arccos(np.clip(cosz, -1, 1)))
    return float(el) if np.ndim(el) == 0 else el
