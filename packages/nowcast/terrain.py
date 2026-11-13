"""Terrain: how Nevis's slopes change warm trade-wind showers.

Air pushed up a windward slope cools and rains more; air coming down the
lee side warms and rains less (the rain shadow), and higher ground gets
more in general. Rain formed over a slope drifts a little downwind before
it lands. So for any point, a factor on the warm-shower layers:

    f = exp(gain_h · h/1000 + gain_w · w(x − U·t_drift)),   clipped
    w = U · ∇h   (m/s: the vertical speed forced by the wind up the terrain)

h and ∇h come from the elevation grid shipped for the map (AWS Terrain
Tiles, ~160 m), smoothed to ~1 km first; U is the steering wind. Over the
sea and outside the grid f = 1. The satellite layer is left alone: it is
what the satellite sees. Every number is a starting guess for the Tempest
to calibrate.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from importlib.resources import files

import numpy as np

from nevis_forecast.config import Terrain


@lru_cache(maxsize=4)
def _dem(smooth_km: float):
    from scipy.ndimage import gaussian_filter

    g = json.loads(files("nevis_forecast.web").joinpath("nevis_geo.json").read_text(encoding="utf-8"))["terrain"]
    h = np.asarray(g["elevation_m"], dtype="float64")
    step = float(g["step_deg"])
    lat_max, lon_min = float(g["lat_max"]), float(g["lon_min"])
    cos = math.cos(math.radians(lat_max - step * h.shape[0] / 2))
    dy, dx = step * 111_320.0, step * 111_320.0 * cos
    hs = gaussian_filter(h, smooth_km * 1000 / dy) if smooth_km > 0 else h
    gy, gx = np.gradient(hs, dy, dx)          # rows run south: d/d(row) is −∂/∂north
    return hs, gx, -gy, lat_max, lon_min, step


def _sample(a: np.ndarray, lat_max: float, lon_min: float, step: float, lat: float, lon: float) -> float | None:
    r, c = (lat_max - lat) / step, (lon - lon_min) / step
    if not (0 <= r <= a.shape[0] - 1 and 0 <= c <= a.shape[1] - 1):
        return None
    r0, c0 = min(int(r), a.shape[0] - 2), min(int(c), a.shape[1] - 2)
    fr, fc = r - r0, c - c0
    return float((1 - fr) * (1 - fc) * a[r0, c0] + (1 - fr) * fc * a[r0, c0 + 1]
                 + fr * (1 - fc) * a[r0 + 1, c0] + fr * fc * a[r0 + 1, c0 + 1])


def factor(lat: float, lon: float, steer_kmh: tuple[float, float], t: Terrain) -> dict:
    """The warm-shower factor at a point, with its parts."""
    hs, gx, gn, lat_max, lon_min, step = _dem(t.smooth_km)
    h = _sample(hs, lat_max, lon_min, step, lat, lon)
    if h is None:
        return {"factor": 1.0, "height_m": None, "uplift_ms": None}
    u_e, u_n = steer_kmh[0] / 3.6, steer_kmh[1] / 3.6
    # Lift where this point's rain formed: upwind by the fall-time drift.
    d = t.drift_minutes * 60
    cos = math.cos(math.radians(lat))
    la_u = lat - u_n * d / 111_320.0
    lo_u = lon - u_e * d / (111_320.0 * cos)
    ge = _sample(gx, lat_max, lon_min, step, la_u, lo_u)
    gn_ = _sample(gn, lat_max, lon_min, step, la_u, lo_u)
    w = 0.0 if ge is None or gn_ is None else u_e * ge + u_n * gn_
    f = math.exp(t.height_gain_per_km * max(h, 0.0) / 1000 + t.uplift_gain_per_ms * w)
    return {"factor": round(min(max(f, t.factor_min), t.factor_max), 3), "height_m": round(h), "uplift_ms": round(w, 2)}
