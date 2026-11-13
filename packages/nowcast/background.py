"""Warm-shower background: what the IR proxy cannot see, from the models,
checked against the low cloud the satellite can see.

  1. Each fresh model run gives an hourly shower chance at Nevis: its own
     precipitation probability where Open-Meteo has one, otherwise 1 if it
     has ≥ `wet_mm` that hour, else 0. These are averaged with a small prior
     (a model consensus of "dry" is still not certainty).
  2. That chance is scaled by low-cloud cover where the air arriving at the
     point is now (upwind along the steering vector): clear sea upwind
     scales it down, a field of cumulus scales it up.
  3. Each ensemble member then gets random showers with that hourly chance,
     of the wet models' typical size, at random times within the hour.

The amounts and chances are uncalibrated starting guesses; the Tempest and
the weekly scores (satellite alone vs. with background) decide whether this
helps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from nevis_forecast.config import Background


@dataclass
class ModelHour:
    hour_end: datetime
    chance: float          # combined hourly shower chance from the models
    shower_mm: float       # typical shower size that hour
    n_models: int


def model_hours(values: pd.DataFrame, run_model: dict[int, str], bg: Background) -> list[ModelHour]:
    """`values`: run_values() rows (run_id, valid_time, variable, value) for
    precipitation and precipitation_probability."""
    if values is None or values.empty:
        return []
    v = values.copy()
    v["model"] = v["run_id"].map(run_model)
    v["valid_time"] = pd.to_datetime(v["valid_time"], utc=True)
    amt = v[v["variable"] == "precipitation"].pivot_table(index="valid_time", columns="model", values="value",
                                                          aggfunc="first")
    prob = v[v["variable"] == "precipitation_probability"].pivot_table(index="valid_time", columns="model",
                                                                       values="value", aggfunc="first")
    out = []
    for t in amt.index:
        chances, wet = [], []
        for m in amt.columns:
            a = amt.at[t, m]
            if a is None or (isinstance(a, float) and math.isnan(a)):
                continue
            p = prob.at[t, m] if (t in prob.index and m in prob.columns) else None
            if p is not None and not (isinstance(p, float) and math.isnan(p)):
                chances.append(min(max(float(p) / 100, 0.0), 1.0))
            else:
                chances.append(1.0 if a >= bg.wet_mm else 0.0)
            if a >= bg.wet_mm:
                wet.append(float(a))
        if not chances:
            continue
        chance = (sum(chances) + bg.prior_weight * bg.prior_hourly) / (len(chances) + bg.prior_weight)
        size = max(float(np.median(wet)) if wet else 0.0, bg.min_shower_mm)
        out.append(ModelHour(t.to_pydatetime(), chance, size, len(chances)))
    return out


def model_wind(values: pd.DataFrame, now: datetime, to_steering: float) -> tuple[float, float] | None:
    """Median of the models' 10 m wind (m/s, FROM direction) for the hour
    ending next, as steering (east, north km/h)."""
    if values is None or values.empty:
        return None
    v = values.copy()
    v["valid_time"] = pd.to_datetime(v["valid_time"], utc=True)
    h = pd.Timestamp(now).ceil("h")
    v = v[v["valid_time"] == h]
    spd = v[v["variable"] == "wind_speed_10m"].set_index("run_id")["value"]
    frm = v[v["variable"] == "wind_direction_10m"].set_index("run_id")["value"]
    ids = [i for i in spd.index if i in frm.index and pd.notna(spd[i]) and pd.notna(frm[i])]
    if not ids:
        return None
    e = [-spd[i] * 3.6 * math.sin(math.radians(frm[i])) for i in ids]
    n = [-spd[i] * 3.6 * math.cos(math.radians(frm[i])) for i in ids]
    east, north = float(np.median(e)) * to_steering, float(np.median(n)) * to_steering
    return (east, north) if math.hypot(east, north) >= 3 else None


def multiplier(cover: np.ndarray, bg: Background) -> np.ndarray:
    """Per step: how much more (or less) likely a shower is than the models
    say, from low-cloud cover upwind. No satellite information → 1."""
    m = np.clip(np.asarray(cover, dtype="float64") / bg.coverage_ref, bg.multiplier_min, bg.multiplier_max)
    return np.where(np.isfinite(m), m, 1.0)


def showers(valid_end: list[datetime], step_minutes: int, hours: list[ModelHour], mult: np.ndarray,
            bg: Background, members: int, rng: np.random.Generator, size_factor: float = 1.0
            ) -> tuple[np.ndarray, list[dict]]:
    """(members × steps) shower rain in mm per step, and per-hour diagnostics."""
    n = len(valid_end)
    out = np.zeros((members, n), dtype="float32")
    by_hour: dict[datetime, list[int]] = {}
    for i, ve in enumerate(valid_end):
        mid = ve - timedelta(minutes=step_minutes / 2)
        h = mid.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        by_hour.setdefault(h, []).append(i)
    table = {mh.hour_end: mh for mh in hours}
    diag = []
    for h, idx in sorted(by_hour.items()):
        mh = table.get(h)
        if mh is None:
            continue
        m = float(np.mean(mult[idx]))
        q = min(bg.max_hourly, mh.chance * m)
        frac = min(1.0, len(idx) * step_minutes / 60)       # a partial first or last hour
        q_eff = 1 - (1 - q) ** frac
        diag.append({"hour_end": h.isoformat(), "models": round(mh.chance, 3), "multiplier": round(m, 2),
                     "chance": round(q_eff, 3), "shower_mm": round(mh.shower_mm, 2), "n_models": mh.n_models})
        hit = rng.random(members) < q_eff
        for k in np.flatnonzero(hit):
            amount = mh.shower_mm * size_factor * float(rng.lognormal(0.0, 0.5))
            start = int(rng.integers(0, len(idx)))
            span = [j for j in (idx[start], idx[start] + 1) if j < n]
            for j in span:
                out[k, j] += amount / len(span)
    return out, diag
