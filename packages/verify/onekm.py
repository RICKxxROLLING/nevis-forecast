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


def run(settings: Settings, db, now: datetime | None = None, days: int = DAYS) -> dict:
    now = now or utcnow()
    fields = load_fields(db, now - timedelta(days=days))
    scores = spatial.evaluate(fields, radar_hours(settings), now)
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
           "radar": {"min_quality": 40, "source": "Météo-France Antilles mosaic (Le Moule, Diamant), 5-min, 500 m"}}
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
