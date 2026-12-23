"""The 1 km verification job: score every stored 1 km map against the
Météo-France radar and write a summary for the /1km page and the weekly
report. Runs hourly in the forecast service (Nevis only, where the radar
archive is); the radar's hourly totals are cached so each hour is read once.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from nevis_forecast.config import Settings
from nevis_forecast.timeutil import utcnow

from . import spatial

log = logging.getLogger(__name__)

# What is scored, and how the page names it. Nevis: PEAK's own map (the
# forecast); Guadeloupe: the verification-only downscale and its 3 km parent.
AREAS = {
    "nevis": {"label": "Nevis and St Kitts", "table": "wrf_field",
              "models": {"wrf_1km": "PEAK 1 km"},
              "note": "PEAK's forecast map. 161 km from the Le Moule radar: its beam is ~1.6 km up here "
                      "(quality ~50–62), so very shallow showers can be missed by the radar itself."},
    "guadeloupe": {"label": "Guadeloupe (verification only)", "table": "wrf_verify_field",
                   "models": {"wrf_1km_gp": "1 km", "wrf_3km_gp": "3 km, same night"},
                   "note": "A 1 km grid run after the forecast, beside the Le Moule radar (quality 90+) and "
                           "La Soufrière (1467 m): a test of rain over high ground. The 3 km row is the same "
                           "night's parent grid, so the difference is what 1 km adds."},
}
# When the scores are worth reading: nights scored and rainy hours seen.
TARGETS = {"nights": 30, "wet_hours": 150}
DAYS = 45


def paths(settings: Settings) -> tuple[Path, Path]:
    root = Path(settings.storage.data_path) / "onekm"
    return root / "summary.json", root / "radar"


def radar_hours(settings: Settings, writable: bool = True) -> spatial.RadarHours:
    _, cache = paths(settings)
    return spatial.RadarHours(settings.mf_radar.archive_dir, cache if writable else cache, 40.0)


def load_fields(db, since: datetime) -> list[spatial.FieldRun]:
    out = []
    for row in db.wrf_fields_since(since):
        if row["model"] in AREAS["nevis"]["models"]:
            out.append(spatial.field_from_row("nevis", row))
    if hasattr(db, "wrf_verify_fields_since"):
        try:
            rows = db.wrf_verify_fields_since(since)
        except Exception as e:                       # table not there yet
            log.debug("wrf_verify_field unavailable: %s", e)
            rows = []
        for row in rows:
            if row["model"] in AREAS["guadeloupe"]["models"]:
                out.append(spatial.field_from_row("guadeloupe", row))
    return out


GAUGE_WET_MM = 0.25            # one tip of a home weather station's bucket
NEVIS_GRID = (16.98, 17.42, -62.90, -62.38, 0.01)   # PEAK's map (shares the radar cache)


def _peak_at(fields: list[spatial.FieldRun], t: datetime, lat: float, lon: float) -> float | None:
    """PEAK's rain in the hour ending `t` at a point, from the newest run
    issued before the hour began (what was available then)."""
    best = None
    for f in fields:
        if f.area == "nevis" and f.issued_at <= t - timedelta(hours=1) and t in f.valid_end:
            if best is None or f.issued_at > best.issued_at:
                best = f
    if best is None:
        return None
    i = int(round((best.bounds["lat_max"] - lat) / best.step))
    j = int(round((lon - best.bounds["lon_min"]) / best.step))
    if not (0 <= i < best.rain.shape[1] and 0 <= j < best.rain.shape[2]):
        return None
    return float(best.rain[best.valid_end.index(t), i, j])


def gauge_check(settings: Settings, db, radar: spatial.RadarHours, fields: list[spatial.FieldRun],
                now: datetime, days: int) -> dict:
    """How much of the rain the Nevis gauges measure does the radar see?
    Every hour with a complete gauge hour and a radar hour is a pair: the
    radar's square over the gauge, and the wettest square within ~1 km
    (position and drift). Hours where either had rain are summed."""
    import pandas as pd
    from nevis_forecast.goes.geo import Grid

    nf = next((f for f in fields if f.area == "nevis"), None)
    g = nf.grid if nf is not None else Grid(*NEVIS_GRID)
    end = now.replace(minute=0, second=0, microsecond=0)
    start = max(end - timedelta(days=days), datetime(2026, 11, 30, 17, tzinfo=end.tzinfo))
    hours = list(pd.date_range(start + timedelta(hours=1), end, freq="h").to_pydatetime())
    rad = {t: radar.hour(g, t, now) for t in hours}
    stations, recent = [], []
    tot = {"pairs": 0, "wet": 0, "gauge_mm": 0.0, "radar_mm": 0.0, "radar_near_mm": 0.0, "peak_mm": 0.0,
           "peak_gauge_mm": 0.0,               # the gauges' rain in the hours PEAK has a map for
           "gauge_wet": 0, "caught": 0, "radar_wet": 0, "confirmed": 0}
    for st in settings.stations:
        if not st.rain_key:
            continue
        h = db.load_obs_hourly(st.rain_key, start, end + timedelta(minutes=1))
        if h.empty:
            continue
        h = h.set_index(pd.to_datetime(h["hour_end"], utc=True))
        i = int(round((g.lat_max - st.latitude) / g.step_deg))
        j = int(round((st.longitude - g.lon_min) / g.step_deg))
        if not (1 <= i < g.shape[0] - 1 and 1 <= j < g.shape[1] - 1):
            continue
        s = {k: 0 if isinstance(v, int) else 0.0 for k, v in tot.items()}
        for t in hours:
            r = rad[t]
            ts = pd.Timestamp(t)
            if r is None or ts not in h.index or not bool(h.loc[ts, "complete"]) or not np.isfinite(r[i, j]):
                continue
            gv = max(float(h.loc[ts, "value"]), 0.0)
            rp = max(float(r[i, j]), 0.0)
            rn = float(np.nanmax(np.clip(r[i - 1:i + 2, j - 1:j + 2], 0, None)))
            pk = _peak_at(fields, t, st.latitude, st.longitude)
            s["pairs"] += 1
            gw, rw = gv >= GAUGE_WET_MM, rn >= GAUGE_WET_MM
            s["gauge_wet"] += gw
            s["caught"] += gw and rn >= 0.1
            s["radar_wet"] += rw
            s["confirmed"] += rw and gv > 0
            if gw or rw:
                s["wet"] += 1
                s["gauge_mm"] += gv
                s["radar_mm"] += rp
                s["radar_near_mm"] += rn
                if pk is not None:
                    s["peak_mm"] += pk
                    s["peak_gauge_mm"] += gv
                recent.append({"t": t.isoformat(), "station": st.name, "gauge_mm": round(gv, 2),
                               "radar_mm": round(rp, 2), "radar_near_mm": round(rn, 2),
                               "peak_mm": None if pk is None else round(pk, 2)})
        for k in tot:
            tot[k] += s[k]
        stations.append({"station": st.name, "elevation_m": st.elevation_m, **_gauge_result(s)})
    recent.sort(key=lambda x: x["t"], reverse=True)
    return {"wet_mm": GAUGE_WET_MM, "since": start.isoformat(), "all": _gauge_result(tot), "stations": stations,
            "recent": recent[:40]}


def _gauge_result(s: dict) -> dict:
    r = lambda a, b, d=2: round(a / b, d) if b else None  # noqa: E731
    return {"pairs": s["pairs"], "wet_hours": s["wet"], "gauge_mm": round(s["gauge_mm"], 2),
            "radar_mm": round(s["radar_mm"], 2), "radar_near_mm": round(s["radar_near_mm"], 2),
            "peak_mm": round(s["peak_mm"], 2),
            "radar_over_gauge": r(s["radar_mm"], s["gauge_mm"]), "radar_near_over_gauge": r(s["radar_near_mm"], s["gauge_mm"]),
            "peak_over_gauge": r(s["peak_mm"], s["peak_gauge_mm"]),
            "gauge_wet_hours": s["gauge_wet"], "caught_fraction": r(s["caught"], s["gauge_wet"]),
            "radar_wet_hours": s["radar_wet"], "confirmed_fraction": r(s["confirmed"], s["radar_wet"])}


def run(settings: Settings, db, now: datetime | None = None, days: int = DAYS) -> dict:
    now = now or utcnow()
    fields = load_fields(db, now - timedelta(days=days))
    scores = spatial.evaluate(fields, radar_hours(settings), now)
    try:
        gauges = gauge_check(settings, db, radar_hours(settings), fields, now, days)
    except Exception as e:                       # the map scores still stand
        log.exception("gauge check failed")
        gauges = {"error": str(e)}
    try:
        from . import screen

        screen_res = screen.evaluate(settings, db, radar_hours(settings), now, now - timedelta(days=days))
    except Exception as e:
        log.exception("physics screen scoring failed")
        screen_res = {"error": str(e)}
    areas = {}
    for key, meta in AREAS.items():
        models = {}
        for m, label in meta["models"].items():
            cyc = sorted({f.cycle for f in fields if f.area == key and f.model == m}, reverse=True)
            sc = scores.get(key, {}).get(m, {"leads": {}})
            nights = [n for n in sc.get("nights", []) if n["hours"]]
            day1 = sc["leads"].get(next(iter(spatial.LEADS)), {})
            models[m] = {
                "label": label, "cycles": [c.isoformat() for c in cyc],
                "progress": {"nights": len(nights), "wet_hours": day1.get("wet_hours", 0),
                             "hours": day1.get("hours", 0), "targets": TARGETS},
                "leads": sc["leads"], "nights": nights,
            }
        areas[key] = {"label": meta["label"], "note": meta["note"], "table": meta["table"], "models": models}
    out = {"generated_at": now.isoformat(), "days": days, "thresholds_mm": list(spatial.THRESHOLDS_MM),
           "scales_km": list(spatial.SCALES_KM), "spinup_h": spatial.SPINUP_H, "areas": areas,
           "radar": {"min_quality": 40, "source": "Météo-France Antilles mosaic (Le Moule, Diamant), 5-min, 500 m"},
           "gauges": gauges, "screen": screen_res}
    path, _ = paths(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    tmp.replace(path)
    done = {f"{a}/{m}": v["progress"]["hours"] for a, x in areas.items() for m, v in x["models"].items()}
    log.info("1 km verification: hours scored %s", done)
    return {"hours": done}


def load_summary(settings: Settings) -> dict | None:
    path, _ = paths(settings)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
