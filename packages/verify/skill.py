"""The published 1-hour nowcast's Brier skill against persistence, trailing 30 days,
for `sensor.nevis_nowcast_skill`.

    BSS = 1 − Brier(nowcast chance) / Brier(persistence)

Persistence says "rain in the next hour" (probability 1) when the last hour
had more than the threshold, else 0. Positive means the nowcast beats it.
Scored at the gauge `pairing.precipitation` uses, on the uncorrected chances
(the calibration is fitted on the same cases, so scoring it here would flatter
it). None until there are enough scored hours to mean anything.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from nevis_forecast.config import Settings

from .baselines import nowcast_window_forecast, persistence, window_totals

MIN_CASES = 200
MIN_WET = 10


def nowcast_skill_1h(settings: Settings, db, now: datetime, days: int = 30) -> dict | None:
    key = settings.pairing.get("precipitation")
    start = now - timedelta(days=days)
    hourly = db.load_obs_hourly(key, start, now) if key else None
    if hourly is None or hourly.empty:
        return None
    from .report import load_nowcast, load_radar_nowcast

    # Score the nowcast Home Assistant gets: a radar variant when it is the
    # one published (its runs only; hours it fell back are not counted).
    want = settings.nowcast.publish
    runs = load_radar_nowcast(settings, db, start, now, variant=want) if want != "satellite" else None
    if runs is None:
        runs = load_nowcast(settings, db, start, now)
    if runs is None or runs.empty:
        return None
    thr = settings.verification.rain_threshold_mm
    targets = window_totals(hourly, 0, 1)
    pers = persistence(hourly, 1).reindex(targets.index)
    _, prob = nowcast_window_forecast(runs, targets.index, 0, 1, thr)
    ok = targets["complete"] & prob.notna() & pers.notna()
    if ok.sum() < MIN_CASES:
        return None
    y = (targets.loc[ok, "observed"] > thr).astype(float).to_numpy()
    if y.sum() < MIN_WET:
        return None
    p = prob[ok].to_numpy()
    q = (pers[ok] > thr).astype(float).to_numpy()
    bs, bp = float(np.mean((p - y) ** 2)), float(np.mean((q - y) ** 2))
    if bp <= 0:
        return None
    return {"bss": 1 - bs / bp, "n": int(ok.sum()), "n_wet": int(y.sum()), "gauge": key, "days": days}
