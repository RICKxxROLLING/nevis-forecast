"""Terrain pattern from our own 1 km model (WRF), for the warm-shower layers.

The hand formula in terrain.py guesses how Nevis's slopes change trade-wind
showers. The 1 km model works the same thing out from the physics. Exactly
where a single shower falls in one run is luck, so a few hours of one run
are mostly noise (checked on the first run: hour-to-hour the house swung
from x0.4 to x2.5). The pattern is therefore the mean rain of every run
stored in the last few days, over all its hours past spin-up, smoothed by
~1.5 km, against the open sea around:

    f = (rain here + eps) / (rain over the open sea + eps),   clipped

The same yardstick as the formula: 1 over open sea, more where the islands
make more rain. It firms up as runs accumulate and follows the current
regime. It is blended with the formula (geometric mean, `wrf_weight`) until
the scores say which is right. Timing stays with the satellite, the low
cloud and the models: the 1 km map only says where.

No recent run, or too little rain in them to show a pattern: the formula.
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
    """The pattern from the runs of the last `t.wrf_days`, or (None, why)."""
    from scipy.ndimage import gaussian_filter

    from nevis_forecast.wrf.post import decode_rain

    recent = [r for r in rows if timedelta(0) <= now - r["cycle"] <= timedelta(days=t.wrf_days)]
    if not recent:
        return None, {"status": "unavailable", "detail": f"no 1 km run in the last {t.wrf_days:g} days"}
    ref = recent[0]
    n, m = ref["shape"]
    total, hours, used = np.zeros((n, m)), 0, []
    for r in recent:
        if list(r["shape"]) != [n, m] or r["bounds"] != ref["bounds"] or r["step_deg"] != ref["step_deg"]:
            continue                                            # another map layout: not comparable
        spin = r["cycle"] + timedelta(hours=spinup_hours)
        ks = [k for k, ve in enumerate(r["valid_end"]) if ve - timedelta(hours=1) >= spin]
        if not ks:
            continue
        u8 = np.frombuffer(gzip.decompress(r["rain_u8"]), dtype="uint8").reshape(len(r["valid_end"]), n, m)
        total += decode_rain(u8[ks]).astype("float64").sum(axis=0)
        hours += len(ks)
        used.append(r["cycle"].isoformat())
    if not hours:
        return None, {"status": "unavailable", "detail": "no hours past spin-up"}
    land = np.unpackbits(np.frombuffer(gzip.decompress(ref["land_gz"]), dtype="uint8"))[: n * m].reshape(n, m).astype(bool)
    mean = total / hours                                         # mm per hour
    sigma = t.wrf_smooth_km / (ref["step_deg"] * 111.32)
    rain = gaussian_filter(mean, sigma, mode="nearest") if sigma > 0 else mean
    sea = float(rain[~land].mean()) if (~land).any() else float(rain.mean())
    info = {"status": "ok", "model": ref.get("model", "wrf_1km"), "cycle": used[0], "runs": used, "hours": hours,
            "weight": t.wrf_weight, "sea_mm_per_h": round(sea, 3),
            "land_mm_per_h": round(float(rain[land].mean()) if land.any() else 0.0, 3)}
    if max(sea, float(rain.mean())) < t.wrf_min_mm:
        return None, {**info, "status": "dry", "detail": "too little rain in the recent 1 km runs to show a pattern"}
    f = np.clip((rain + t.wrf_eps_mm) / (sea + t.wrf_eps_mm), t.factor_min, t.factor_max)
    b = ref["bounds"]
    return Pattern(f, float(b["lat_max"]), float(b["lon_min"]), float(ref["step_deg"]), t.wrf_weight, info), info
