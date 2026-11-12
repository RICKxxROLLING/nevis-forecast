"""Station nearcast: a shower falling on one gauge now, carried to the other
points along the steering wind.

Nevis's gauges are 1–6 km apart and the trades move showers at ~20–35 km/h,
so the lead time is minutes, not hours, and only for points downwind of the
raining station. It is still the one layer that sees warm showers directly.
Each member gets the shower with a chance that falls off with distance from
the station's track, at an arrival time with a spread that grows with
distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from nevis_forecast.config import Nearcast
from nevis_forecast.goes.geo import EARTH_KM_PER_DEG


@dataclass
class StationRain:
    name: str
    lat: float
    lon: float
    rain_mm: float              # in the last `window_minutes`
    first: datetime             # first increment in the window
    last: datetime              # latest increment


def offset_km(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    """b − a in km (east, north)."""
    cos = math.cos(math.radians((a[0] + b[0]) / 2))
    return (b[1] - a[1]) * EARTH_KM_PER_DEG * cos, (b[0] - a[0]) * EARTH_KM_PER_DEG


def wind_vector(readings: list[tuple[float, float]], to_steering: float) -> tuple[float, float] | None:
    """Mean steering (east, north km/h) from station winds given as (speed
    km/h, direction FROM in degrees)."""
    if not readings:
        return None
    e = n = 0.0
    for spd, frm in readings:
        e += -spd * math.sin(math.radians(frm))
        n += -spd * math.cos(math.radians(frm))
    e, n = e / len(readings) * to_steering, n / len(readings) * to_steering
    return (e, n) if math.hypot(e, n) >= 3 else None


def angle_between(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Degrees between two vectors (0–180)."""
    na, nb = math.hypot(*a), math.hypot(*b)
    if na == 0 or nb == 0:
        return 180.0
    c = (a[0] * b[0] + a[1] * b[1]) / (na * nb)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def showers(points: dict[str, tuple[float, float]], raining: list[StationRain], steer: tuple[float, float],
            valid_end: list[datetime], step_minutes: int, now: datetime, nc: Nearcast, members: int,
            rng: np.random.Generator) -> tuple[dict[str, np.ndarray], list[dict]]:
    n = len(valid_end)
    out = {p: np.zeros((members, n), dtype="float32") for p in points}
    diag: list[dict] = []
    speed = math.hypot(*steer)
    if not raining or speed < 1 or not n:
        return out, diag
    ux, uy = steer[0] / speed, steer[1] / speed
    ve = np.array([v.timestamp() for v in valid_end])
    step_s = step_minutes * 60
    for st in raining:
        rate = max(st.rain_mm / max((st.last - st.first).total_seconds() / 60, nc.window_minutes) * 60, 2.0)
        for name, (lat, lon) in points.items():
            dx, dy = offset_km((st.lat, st.lon), (lat, lon))
            along = dx * ux + dy * uy
            cross = abs(dx * uy - dy * ux)
            if cross > nc.cross_track_km or along < -1.0:
                continue
            p_hit = nc.hit_probability * (1 - cross / nc.cross_track_km)
            if p_hit <= 0:
                continue
            eta_min = max(along, 0.0) / speed * 60
            arrive = st.last + timedelta(minutes=eta_min)
            diag.append({"station": st.name, "point": name, "rain_mm": round(st.rain_mm, 2),
                         "rate_mm_h": round(rate, 1), "eta": arrive.isoformat(),
                         "minutes_from_now": round((arrive - now).total_seconds() / 60),
                         "distance_km": round(along, 1), "off_track_km": round(cross, 1), "chance": round(p_hit, 2)})
            for k in range(members):
                if rng.random() >= p_hit:
                    continue
                jitter = rng.normal(0, nc.timing_spread * max(eta_min, 5.0))
                t0 = (arrive + timedelta(minutes=jitter)).timestamp()
                t0 = max(t0, now.timestamp())
                dur = nc.duration_minutes * 60 * float(rng.uniform(0.6, 1.4))
                t1 = t0 + dur
                lo, hi = ve - step_s, ve
                overlap = np.clip(np.minimum(hi, t1) - np.maximum(lo, t0), 0, None)
                amt = (overlap / 3600 * rate).astype("float32")
                out[name][k] = np.maximum(out[name][k], amt)
    return out, diag
