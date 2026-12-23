"""The PEAK physics screen, scored: each experiment against the nightly run
(the control) on the same nights and the same hours.

Experiments re-run past nights with one change (config/wrf_experiments.yaml)
and store their maps as `exp:<name>:<model>` in wrf_verify_field. Here each
is compared, hour for hour, with the nightly run's own maps for that cycle:

  Guadeloupe 1 km and 3 km  against the Le Moule radar (close, quality 90+):
                            rain ÷ radar (all, sea, land), rainy-area bias
                            and fractions skill at 11 and 21 km (> 0.5 mm)
  Nevis 1 km                against the three gauges: rain ÷ gauge, and how
                            many rainy gauge hours it caught

Only hours 6 h or more after the start (spin-up) and inside the
experiment's lead are used, so experiment and control cover the same hours.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from . import spatial

log = logging.getLogger(__name__)

PREFIX = "exp:"
CONTROL = "control"
# The nightly's maps on the nights only side tests ran (an experiment with
# its own `cycles:`): their own row, so "control" stays the screen's nights
# that promote.py compares against.
CONTROL_SIDE = "control_side_nights"


def _split(model: str) -> tuple[str, str]:
    """exp:<name>:<model> → (name, model); the nightly models → (control, model)."""
    if model.startswith(PREFIX):
        _, name, m = model.split(":", 2)
        return name, m
    return CONTROL, model


def _area(model: str) -> str:
    return "guadeloupe" if model.endswith("_gp") else "nevis"


def load(db, since) -> dict:
    """{(experiment, model): {cycle: FieldRun}} for every experiment map,
    plus the nightly maps of the same cycles as the control."""
    rows = [r for r in db.wrf_verify_fields_since(since) if r["model"].startswith(PREFIX)]
    if not rows:
        return {}
    cycles = {r["cycle"] for r in rows}
    out: dict = {}
    for r in rows:
        name, m = _split(r["model"])
        out.setdefault((name, m), {})[r["cycle"]] = spatial.field_from_row(_area(m), {**r, "model": m})
    for r in db.wrf_verify_fields_since(min(cycles)):
        if r["model"] in ("wrf_1km_gp", "wrf_3km_gp") and r["cycle"] in cycles:
            out.setdefault((CONTROL, r["model"]), {})[r["cycle"]] = spatial.field_from_row("guadeloupe", r)
    for r in db.wrf_fields_since(min(cycles)):
        if r["model"] == "wrf_1km" and r["cycle"] in cycles:
            out.setdefault((CONTROL, "wrf_1km"), {})[r["cycle"]] = spatial.field_from_row("nevis", r)
    return out


def _hours(f: spatial.FieldRun, max_lead: float) -> list[int]:
    return [k for k, t in enumerate(f.valid_end)
            if spatial.SPINUP_H < (t - f.cycle).total_seconds() / 3600 <= max_lead]


def radar_scores(runs: dict, radar: spatial.RadarHours, now, max_lead: dict) -> dict:
    """Per (experiment, model) on Guadeloupe: pooled over its cycles, only the
    hours the experiment covers (the control is cut to the same hours)."""
    out = {}
    for (name, model), by_cycle in runs.items():
        if not model.endswith("_gp"):
            continue
        acc = spatial.Accum()
        for cyc, f in by_cycle.items():
            lead = max_lead.get(cyc, 24) if name in (CONTROL, CONTROL_SIDE) else max(
                (t - cyc).total_seconds() / 3600 for t in f.valid_end)
            for k in _hours(f, lead):
                t = f.valid_end[k]
                if t > now - timedelta(minutes=15):
                    continue
                ob = radar.hour(f.grid, t, now)
                if ob is not None:
                    acc.add(f.rain[k], ob, f, t, -4.0)
        out[(name, model)] = acc.result()
    return out


def gauge_scores(runs: dict, settings, db, max_lead: dict) -> dict:
    """Per experiment on Nevis: rain at the gauges against what they caught."""
    out = {}
    cycles = sorted({c for (n, m), bc in runs.items() if m == "wrf_1km" for c in bc})
    if not cycles:
        return out
    stations = [st for st in settings.stations if st.rain_key]
    obs = {}
    for st in stations:
        h = db.load_obs_hourly(st.rain_key, min(cycles), max(cycles) + timedelta(days=3))
        if not h.empty:
            obs[st.name] = h.set_index(pd.to_datetime(h["hour_end"], utc=True))
    for (name, model), by_cycle in runs.items():
        if model != "wrf_1km":
            continue
        s = {"hours": 0, "gauge_mm": 0.0, "model_mm": 0.0, "gauge_wet": 0, "caught": 0, "false": 0}
        for cyc, f in by_cycle.items():
            lead = max_lead.get(cyc, 24)
            for k in _hours(f, lead):
                t = pd.Timestamp(f.valid_end[k])
                for st in stations:
                    h = obs.get(st.name)
                    if h is None or t not in h.index or not bool(h.loc[t, "complete"]):
                        continue
                    i = int(round((f.bounds["lat_max"] - st.latitude) / f.step))
                    j = int(round((st.longitude - f.bounds["lon_min"]) / f.step))
                    if not (0 <= i < f.rain.shape[1] and 0 <= j < f.rain.shape[2]):
                        continue
                    gv, fv = max(float(h.loc[t, "value"]), 0.0), float(f.rain[k, i, j])
                    s["hours"] += 1
                    s["gauge_mm"] += gv
                    s["model_mm"] += fv
                    s["gauge_wet"] += gv >= 0.25
                    s["caught"] += gv >= 0.25 and fv >= 0.25
                    s["false"] += gv < 0.25 and fv >= 0.25
        out[name] = {**{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()},
                     "ratio": round(s["model_mm"] / s["gauge_mm"], 2) if s["gauge_mm"] else None,
                     "caught_fraction": round(s["caught"] / s["gauge_wet"], 2) if s["gauge_wet"] else None}
    return out


def evaluate(settings, db, radar: spatial.RadarHours, now, since) -> dict | None:
    # The experiments are fixed past nights, so a moving window would drop them
    # one by one, and with them the nightly run's choice of physics.
    first = _first_cycle()
    runs = load(db, min(since, first) if first else since)
    if not runs:
        return None
    # The control is cut to the longest lead any experiment ran for that cycle.
    max_lead: dict = {}
    for (name, m), bc in runs.items():
        if name in (CONTROL, CONTROL_SIDE):
            continue
        for c, f in bc.items():
            max_lead[c] = max(max_lead.get(c, 0), max((t - c).total_seconds() / 3600 for t in f.valid_end))
    side = _side_cycles()
    for key in [k for k in runs if k[0] == CONTROL]:
        moved = {c: f for c, f in runs[key].items() if c.strftime("%Y%m%d%H") in side}
        if moved:
            runs[(CONTROL_SIDE, key[1])] = moved
            runs[key] = {c: f for c, f in runs[key].items() if c not in moved}
    runs = {k: v for k, v in runs.items() if v}
    rs = radar_scores(runs, radar, now, max_lead)
    gs = gauge_scores(runs, settings, db, max_lead)
    names = sorted({n for n, _ in runs}, key=lambda n: (n != CONTROL, n != CONTROL_SIDE, n))
    table = []
    for n in names:
        row = {"name": n, "cycles": sorted(c.isoformat()[:10] for c in runs.get((n, "wrf_1km_gp"), runs.get((n, "wrf_1km"), {})))}
        for m in ("wrf_1km_gp", "wrf_3km_gp"):
            r = rs.get((n, m))
            if not r or not r["hours"]:
                continue
            band = {b["band"]: b for b in r["height"]}
            fs = sum((b["forecast_mm_h"] or 0) * b["pixel_hours"] for b in r["height"])
            os_ = sum((b["radar_mm_h"] or 0) * b["pixel_hours"] for b in r["height"])
            land = [b for b in r["height"] if b["band"] != "sea"]
            lf = sum((b["forecast_mm_h"] or 0) * b["pixel_hours"] for b in land)
            lo = sum((b["radar_mm_h"] or 0) * b["pixel_hours"] for b in land)
            f05 = r["fss"]["0.5"]
            row[m] = {"hours": r["hours"], "rain_ratio": round(fs / os_, 2) if os_ else None,
                      "sea_ratio": band["sea"]["ratio"], "land_ratio": round(lf / lo, 2) if lo else None,
                      "area_bias": f05["area_bias"], "fss_11": f05["by_scale"]["11"],
                      "fss_21": f05["by_scale"]["21"], "useful": f05["useful"]}
        if n in gs:
            row["nevis_gauges"] = gs[n]
        table.append(row)
    return {"rows": table, "about": {k: v.get("about", "") for k, v in _spec().get("experiments", {}).items()}}


def _spec() -> dict:
    try:
        from nevis_forecast.wrf import experiments as wx

        return wx.load()
    except Exception:
        return {}


def _first_cycle() -> datetime | None:
    """The earliest night any experiment is set to run."""
    spec = _spec()
    cycles = [*spec.get("cycles", []),
              *(c for e in spec.get("experiments", {}).values() for c in e.get("cycles") or [])]
    return min((datetime.strptime(str(c), "%Y%m%d%H").replace(tzinfo=UTC) for c in cycles), default=None)


def _side_cycles() -> set[str]:
    try:
        from nevis_forecast.wrf import experiments as wx

        return wx.side_cycles(wx.load())
    except Exception as e:                       # loud: a silent miss mixes side nights into the control
        log.warning("screen: experiments file unreadable (%s); side nights stay in the control", e)
        return set()
