"""Terrain pattern from our own 1 km model (WRF), for the warm-shower layers.

The hand formula in terrain.py guesses how Nevis's slopes change trade-wind
showers. The 1 km model works the same thing out from the physics, for the
day's actual wind and moisture. Here its rain over the next few hours
(averaged, and smoothed by ~1.5 km, because exactly where a single shower
falls a day ahead is luck) becomes a factor per square:

    f = (rain here + eps) / (rain over the open sea around + eps),   clipped

The same yardstick as the formula: 1 over open sea, more on windward slopes
and peaks, less in the rain shadow. The models' hourly shower chance, which
behaves like an open-sea chance, is multiplied by it. Timing stays with the
satellite, the low cloud and the models: the 1 km map says where, not when.

When no run covers the window past its spin-up, or the window is dry in the
1 km model (nothing to learn a pattern from), the formula is used alone.
"""

from __future__ import annotations

import gzip
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from nevis_forecast.config import Terrain


@dataclass
class Pattern:
    factor_grid: np.ndarray        # (n, m) factor over the map
    lat_max: float
    lon_min: float
    step: float
    weight: float
    info: dict = field(default_factory=dict)

    def factor(self, lat: float, lon: float) -> float | None:
        """The 1 km factor at a point; None outside the map."""
        j = int(round((self.lat_max - lat) / self.step))
        i = int(round((lon - self.lon_min) / self.step))
        n, m = self.factor_grid.shape
        if not (0 <= j < n and 0 <= i < m):
            return None
        return float(self.factor_grid[j, i])

    def blend(self, formula: float, lat: float, lon: float) -> float:
        """Geometric blend with the hand formula: weight 1 is the 1 km map alone."""
        f = self.factor(lat, lon)
        if f is None:
            return formula
        return float(math.exp((1 - self.weight) * math.log(max(formula, 1e-6)) + self.weight * math.log(f)))


def build(rows: list[dict], now: datetime, t: Terrain, spinup_hours: float = 6.0) -> tuple[Pattern | None, dict]:
    """The pattern from the newest run that covers the window, or (None, why)."""
    from scipy.ndimage import gaussian_filter

    from nevis_forecast.wrf.post import decode_rain

    lo, hi = t.wrf_window_hours
    start, end = now + timedelta(hours=lo), now + timedelta(hours=hi)
    for r in rows:
        spin = r["cycle"] + timedelta(hours=spinup_hours)
        ks = [k for k, ve in enumerate(r["valid_end"]) if start < ve <= end and ve - timedelta(hours=1) >= spin]
        if len(ks) < 2:
            continue
        n, m = r["shape"]
        u8 = np.frombuffer(gzip.decompress(r["rain_u8"]), dtype="uint8").reshape(len(r["valid_end"]), n, m)
        land = np.unpackbits(np.frombuffer(gzip.decompress(r["land_gz"]), dtype="uint8"))[: n * m].reshape(n, m).astype(bool)
        mean = decode_rain(u8[ks]).astype("float64").mean(axis=0)          # mm per hour
        sigma = t.wrf_smooth_km / (r["step_deg"] * 111.32)
        rain = gaussian_filter(mean, sigma, mode="nearest") if sigma > 0 else mean
        sea = float(rain[~land].mean()) if (~land).any() else float(rain.mean())
        area = float(rain.mean())
        info = {"status": "ok", "model": r.get("model", "wrf_1km"), "cycle": r["cycle"].isoformat(),
                "hours": [r["valid_end"][k].isoformat() for k in (ks[0], ks[-1])],
                "sea_mm_per_h": round(sea, 3), "land_mm_per_h": round(float(rain[land].mean()) if land.any() else 0.0, 3)}
        if max(sea, area) < t.wrf_min_mm:
            return None, {**info, "status": "dry", "detail": "the 1 km model is dry here then: formula used"}
        f = np.clip((rain + t.wrf_eps_mm) / (sea + t.wrf_eps_mm), t.factor_min, t.factor_max)
        b = r["bounds"]
        return Pattern(f, float(b["lat_max"]), float(b["lon_min"]), float(r["step_deg"]), t.wrf_weight, info), info
    return None, {"status": "unavailable", "detail": "no 1 km run covers the next hours past its spin-up"}
