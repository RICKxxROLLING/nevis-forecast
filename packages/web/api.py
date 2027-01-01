"""Data behind the web page. Kept apart from FastAPI so it is testable with a
fake database, and so every number the page shows has one definition.

Honesty rules (plan §10) apply to every payload: each forecast carries its
age, scores always carry their baselines, and observations say which sensor
they came from — a nearby station is labelled as one.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nevis_forecast.config import Settings
from nevis_forecast.nowcast.engine import window_stats
from nevis_forecast.obs.ingest import catchment_missing_keys
from nevis_forecast.obs.series import covered_seconds
from nevis_forecast.timeutil import utcnow
from nevis_forecast.verify.report import (PEAK_MODEL, TRIAL_MODELS, at_station, load_nowcast, load_peak_fields,
                                          load_radar_nowcast, score_window, with_trial_models)
from nevis_forecast.verify import calibrate
from nevis_forecast.verify.scores import brier_skill

log = logging.getLogger(__name__)

PRECIP = "precipitation"
# Models on trial: shown and scored beside the others, never in the consensus.


def _iso(ts) -> str | None:
    if ts is None or (isinstance(ts, float) and np.isnan(ts)) or ts is pd.NaT:
        return None
    return pd.Timestamp(ts).tz_convert("UTC").isoformat()


def _num(x, nd: int = 3):
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else round(f, nd)


def _age_min(ts, now) -> float | None:
    if ts is None:
        return None
    return round((pd.Timestamp(now) - pd.Timestamp(ts)).total_seconds() / 60, 1)


def convergence_verdict(changes_24h: list[float], latest: list[float], tol_mm: float = 1.0,
                        tol_frac: float = 0.25) -> dict:
    """Settled when no model moved more than max(1 mm, 25 % of the median)
    over the last 24 h of runs. A plain description, not a skill claim."""
    if not changes_24h:
        return {"state": "unknown", "text": "not enough runs yet (needs 24 h of fetches)"}
    med = float(np.median(latest)) if latest else 0.0
    tol = max(tol_mm, tol_frac * med)
    worst = max(changes_24h)
    if worst <= tol:
        return {"state": "settled", "text": f"settled: no model moved more than {worst:.1f} mm in 24 h"}
    if worst <= 3 * tol:
        return {"state": "shifting", "text": f"still shifting: up to {worst:.1f} mm change in 24 h"}
    return {"state": "unsettled", "text": f"unsettled: a model moved {worst:.1f} mm in 24 h"}


def _layers_summary(layers: dict | None) -> dict | None:
    """What the page needs from a run's warm-shower layers: the house's
    hourly background chances, arrivals at any point, steering, low cloud."""
    layers = {k: v for k, v in (layers or {}).items() if k != "mf_radar"}   # the radar variant's note
    if not layers:
        return None
    out = {k: layers.get(k) for k in ("low_cloud", "steering", "version")}
    t = layers.get("terrain") or {}
    out["terrain"] = {"house": (t.get("points") or {}).get("house"), "error": t.get("error"),
                      "wrf": t.get("wrf"), "version": t.get("version")} if t else None
    bg = layers.get("background") or {}
    out["background"] = {"status": bg.get("status"), "n_models": bg.get("n_models"),
                         "house": (bg.get("points") or {}).get("house"), "detail": bg.get("detail")}
    nc = layers.get("nearcast") or {}
    out["nearcast"] = {"status": nc.get("status"), "raining": nc.get("raining") or [],
                       "arrivals": nc.get("arrivals") or [], "detail": nc.get("detail")}
    if layers.get("error"):
        out["error"] = layers["error"]
    return out


class WebData:
    def __init__(self, settings: Settings, db, status_path: Path | None = None):
        self.s = settings
        self.db = db
        self.status_path = status_path or Path(settings.storage.data_path) / "status.json"
        self._scores: dict | None = None
        self._scores_at = 0.0
        self._lock = threading.Lock()
        self._gate: dict | None = None
        self._gate_at = 0.0
        self._climate: dict | None = None
        self._climate_at = 0.0
        self.tiles = getattr(db, "tiles", None)
        if self.tiles is None and self.nowcast_enabled:
            from nevis_forecast.goes.tiles import TileStore

            self.tiles = TileStore(settings.goes.tiles_dir)
        self.vis_tiles = getattr(db, "vis_tiles", None)
        if self.vis_tiles is None and self.nowcast_enabled:
            from nevis_forecast.goes.tiles import TileStore

            self.vis_tiles = TileStore(settings.goes.tiles_dir, "vis")

    @property
    def radar_source(self) -> bool:
        return self.s.goes is not None and self.s.goes.source == "mrms"

    @property
    def nowcast_enabled(self) -> bool:
        return self.s.goes is not None and self.s.goes.enabled

    @property
    def rain_key(self) -> str:
        return self.s.pairing.get(PRECIP, "rain_today")

    @property
    def interim_station(self) -> bool:
        return self.s.scoring_point() != "house"

    @property
    def observed_rain_key(self) -> str:
        """The rain the page shows as observed: web.observed_rain_key, else
        the scored gauge's."""
        return self.s.web.observed_rain_key or self.rain_key

    @property
    def observed_at_station(self) -> bool:
        """True when the rain shown comes from a gauge away from the house."""
        return any(st.rain_key == self.observed_rain_key for st in self.s.stations)

    @property
    def rain_station(self) -> dict | None:
        """The away-from-house gauge that verification scores, by its public
        Weather Underground ID (names and positions are public there)."""
        name = self.s.scoring_point()
        if name == "house":
            return None
        return {"name": name, "url": f"https://www.wunderground.com/dashboard/pws/{name}"}

    def _status(self) -> dict:
        try:
            return json.loads(self.status_path.read_text())
        except (OSError, ValueError):
            return {}

    # -- health -------------------------------------------------------------------

    def health(self) -> dict:
        """Every check that would make the forecast untrustworthy. `ok` only
        when all pass — Uptime Kuma at Figtree alarms on anything else."""
        now = utcnow()
        w = self.s.web
        checks = {}
        try:
            self.db.ping()
            checks["database"] = {"ok": True}
        except Exception as e:
            checks["database"] = {"ok": False, "detail": str(e)}
            return {"ok": False, "checked_at": now.isoformat(), "checks": checks}

        runs = self.db.latest_runs(self.s.forecast_models())
        newest = max((r["fetched_at"] for r in runs), default=None)
        age = _age_min(newest, now)
        checks["forecasts"] = {
            "ok": age is not None and age <= w.forecast_max_age_minutes,
            "newest_fetch": _iso(newest), "age_min": age, "limit_min": w.forecast_max_age_minutes,
            "models_logged": len(runs), "models_configured": len(self.s.forecast_models()),
        }

        end = self.db.last_covered_end(self.s.home_assistant.source_name)
        iage = _age_min(end, now)
        live = self._status().get("jobs", {}).get("ha_live")
        checks["ha_ingest"] = {
            "ok": iage is not None and iage <= w.ingest_max_age_minutes,
            "last_confirmed": _iso(end), "age_min": iage, "limit_min": w.ingest_max_age_minutes,
            "last_error": None if (live is None or live.get("ok")) else live.get("detail"),
        }
        if self.nowcast_enabled:
            run = self.db.latest_nowcast()
            ft = run.get("frame_time") if run else None
            fage = _age_min(ft, now) if ft is not None else None
            limit = self.s.nowcast.max_frame_age_minutes
            checks["nowcast"] = {
                "ok": bool(run) and run["status"] in ("ok", "dry") and fage is not None and fage <= limit,
                "status": run["status"] if run else None, "issued_at": _iso(run["issued_at"]) if run else None,
                "frame_age_min": fage, "limit_min": limit,
                "detail": run.get("detail") if run else "no nowcast has run yet",
            }
        return {"ok": all(c["ok"] for c in checks.values()), "checked_at": now.isoformat(), "checks": checks}

    # -- summary ------------------------------------------------------------------

    def summary(self) -> dict:
        now = utcnow()
        src = self.s.home_assistant.source_name
        cov = {}
        for label, days in (("24h", 1), ("14d", 14)):
            start = now - timedelta(days=days)
            iv = self.db.coverage_intervals(src, start, now)
            cov[label] = round(covered_seconds(iv, start, now) / (days * 86400), 4)
        missing = catchment_missing_keys(self.s.home_assistant)
        est = None if missing or not self.s.catchment.enabled else self.db.latest_catchment()
        status = self._status()
        return {
            "site": {"name": self.s.site.name, "timezone": self.s.site.timezone},
            "title": self.s.web.title, "links": self.s.web.links, "radar_source": self.radar_source,
            "generated_at": now.isoformat(),
            "phase": ("1 — satellite nowcast (unverified) and raw model forecasts; no MOS yet"
                      if self.nowcast_enabled else "0 — observations and raw model forecasts; no nowcast or MOS yet"),
            "rain_source": {
                "key": self.rain_key,
                "entity_id": next((e.entity_id for e in self.s.home_assistant.entities if e.key == self.rain_key), None),
                "interim_station": self.interim_station,
                "station": self.rain_station,
            },
            "observed_source": {
                "key": self.observed_rain_key,
                "at_house": not self.observed_at_station,
            },
            "coverage": cov,
            "health": self.health(),
            "jobs": status.get("jobs", {}),
            "catchment": {
                "enabled": self.s.catchment.enabled,
                "available": not missing and est is not None,
                "reason": (f"needs {', '.join(missing)} (house Tempest and cistern gauge)" if missing
                           else None if est else "no qualifying storms yet"),
                "rolling_median_gal_per_in": _num(est.get("rolling_median_gal_per_in"), 0) if est else None,
                "n_events": est.get("n_events") if est else 0,
                "computed_at": _iso(est.get("computed_at")) if est else None,
                "dashboard_guess_gal_per_in": self.s.catchment.dashboard_guess_gal_per_inch,
                "label": "estimate",
            },
        }

    # -- forecast -----------------------------------------------------------------

    def forecast(self, hours: int = 96) -> dict:
        now = utcnow()
        runs = self.db.latest_runs(self.s.forecast_models())
        order = {m: i for i, m in enumerate(self.s.forecast_models())}
        runs = sorted(runs, key=lambda r: order.get(r["model"], 99))
        # Trial models (our own 1 km WRF): shown beside the others, never in the
        # median or range, and only while their newest run is fresh.
        trial = [r for r in self.db.latest_runs(TRIAL_MODELS)
                 if (now - r["fetched_at"]).total_seconds() <= self.WRF_STALE_HOURS * 3600]
        consensus = [r["model"] for r in runs]
        runs = runs + trial
        start = pd.Timestamp(now).floor("h")
        hrs = pd.date_range(start + pd.Timedelta(hours=1), periods=hours, freq="h", tz="UTC")
        if not runs:
            return {"generated_at": now.isoformat(), "models": [], "hours": [], "days": []}
        vals = self.db.run_values([r["run_id"] for r in runs], [PRECIP, "precipitation_probability"])
        by_run = {r["run_id"]: r["model"] for r in runs}
        vals["model"] = vals["run_id"].map(by_run)
        p = vals[vals["variable"] == PRECIP].pivot_table(index="valid_time", columns="model", values="value", aggfunc="first")
        p = p.reindex(hrs)
        prob = vals[vals["variable"] == "precipitation_probability"].pivot_table(
            index="valid_time", columns="model", values="value", aggfunc="first").reindex(hrs)
        models = [r["model"] for r in runs]
        hours_out = []
        for t in hrs:
            row = p.loc[t] if t in p.index else pd.Series(dtype=float)
            xs = [row.get(m) for m in consensus]
            xs_ok = [x for x in xs if x is not None and not np.isnan(x)]
            pr = prob.loc[t] if t in prob.index else pd.Series(dtype=float)
            hours_out.append({
                "t": t.isoformat(),
                "by_model": {m: _num(row.get(m), 2) for m in models},
                "median": _num(np.median(xs_ok), 2) if xs_ok else None,
                "min": _num(min(xs_ok), 2) if xs_ok else None,
                "max": _num(max(xs_ok), 2) if xs_ok else None,
                "prob_by_model": {m: _num(pr.get(m), 0) for m in models if _num(pr.get(m), 0) is not None},
            })
        # Local-day totals: what the house experiences as "tomorrow".
        local = p.copy()
        # Each value is stamped with the END of its hour, so the one stamped 00:00
        # fell before midnight: step back an hour, as the scoring does.
        local.index = (local.index - pd.Timedelta(hours=1)).tz_convert(self.s.site.timezone)
        days = []
        for day, g in local.groupby(local.index.date):
            full = len(g) == 24
            days.append({
                "date": str(day), "complete_day": full,
                # A model missing any hour of the day (AROME past 48 h) gets no
                # total: a partial sum would read as a drier forecast.
                "by_model": {m: _num(g[m].sum(), 1) if m in g and g[m].notna().all() else None
                             for m in models},
            })
        corrected = None
        try:
            from nevis_forecast.mos.model import chances

            corrected = chances(self.s, self.db, now)
        except Exception as e:
            log.warning("corrected chances failed: %s", e)
        return {
            "generated_at": now.isoformat(),
            "chances": corrected,
            "label": "raw model output, uncorrected — Open-Meteo, each model separately",
            "models": [{
                "model": r["model"], "fetched_at": _iso(r["fetched_at"]), "age_min": _age_min(r["fetched_at"], now),
                "model_init_time": _iso(r["model_init_time"]), "grid_elevation_m": _num(r["grid_elevation"], 0),
                "trial": r["model"] in TRIAL_MODELS,
            } for r in runs],
            "hours": hours_out,
            "days": days,
        }

    # -- recent: observed vs what was forecast a day ahead ----------------------------

    def recent(self, days: int = 7, min_lead_h: int = 24) -> dict:
        now = utcnow()
        start = now - timedelta(days=days)
        obs = self.db.load_obs_hourly(self.observed_rain_key, start, now)
        fc = self.db.dayahead_forecasts(PRECIP, start, now, min_lead_h)
        hrs = pd.date_range(pd.Timestamp(start).ceil("h"), pd.Timestamp(now).floor("h"), freq="h", tz="UTC")
        o = obs.set_index("hour_end") if not obs.empty else pd.DataFrame(columns=["value", "complete"])
        f = fc.pivot_table(index="valid_time", columns="model", values="value", aggfunc="first") if not fc.empty else pd.DataFrame()
        models = [m for m in self.s.forecast_models() if m in f.columns]
        trial = [m for m in TRIAL_MODELS if m in f.columns]
        out = []
        for t in hrs:
            ov = o["value"].get(t) if t in o.index else None
            oc = bool(o["complete"].get(t)) if t in o.index else False
            fr = f.loc[t] if t in f.index else pd.Series(dtype=float)
            xs = [fr.get(m) for m in models if fr.get(m) is not None and not np.isnan(fr.get(m))]
            out.append({
                "t": t.isoformat(),
                "observed": _num(ov, 2) if oc else None,
                "observed_partial": _num(ov, 2) if (ov is not None and not oc) else None,
                "forecast_median": _num(np.median(xs), 2) if xs else None,
                # Each model on its own, trial models included (never in the median).
                "by_model": {m: _num(fr.get(m), 2) for m in models + trial
                             if fr.get(m) is not None and not np.isnan(fr.get(m))},
            })
        return {
            "generated_at": now.isoformat(),
            "rain_source": self.observed_rain_key,
            "interim_station": self.observed_at_station,
            "min_lead_h": min_lead_h,
            "models_with_history": models,
            "trial_models": trial,
            "hours": out,
        }

    # -- run-to-run convergence -----------------------------------------------------

    def convergence(self, days: int = 3, history_hours: int = 72) -> dict:
        """How each model's forecast for each coming local day has moved
        across its successive runs. A forecast still swinging a day out is
        less trustworthy than one that has settled, whatever its value."""
        now = utcnow()
        tz = self.s.site.timezone
        models = list(self.s.forecast_models())
        today = pd.Timestamp(now).tz_convert(tz).normalize()
        out = {"generated_at": now.isoformat(), "history_hours": history_hours, "models": models,
               "label": "raw model output, uncorrected — each point is one hourly fetch",
               "days": []}
        since = now - timedelta(hours=history_hours)
        for k in range(days):
            d0 = today + pd.Timedelta(days=k)
            d1 = d0 + pd.Timedelta(days=1)
            start, end = d0.tz_convert("UTC").to_pydatetime(), d1.tz_convert("UTC").to_pydatetime()
            rows = self.db.run_window_totals(models, PRECIP, start, end, since)
            rows = rows[rows["hours"] >= 24] if not rows.empty else rows
            per = {}
            for m in models:
                r = rows[rows["model"] == m] if not rows.empty else rows
                pts = [{"t": _iso(x.fetched_at), "mm": _num(x.total, 2)} for x in r.itertuples()]
                latest = pts[-1]["mm"] if pts else None
                ref = r[r["fetched_at"] <= pd.Timestamp(now) - pd.Timedelta(hours=24)]
                ago = _num(ref["total"].iloc[-1], 2) if len(ref) else None
                vals = r["total"].to_numpy(dtype="float64") if len(r) else np.array([])
                tail = vals[-24:] if len(vals) else vals
                per[m] = {
                    "points": pts, "latest_mm": latest, "mm_24h_ago": ago,
                    "change_24h_mm": _num(latest - ago, 2) if latest is not None and ago is not None else None,
                    "range_24h_mm": _num(float(tail.max() - tail.min()), 2) if len(tail) else None,
                    "runs": len(pts),
                }
            latest = [v["latest_mm"] for v in per.values() if v["latest_mm"] is not None]
            changes = [abs(v["change_24h_mm"]) for v in per.values() if v["change_24h_mm"] is not None]
            out["days"].append({
                "date": str(d0.date()), "start": _iso(start), "end": _iso(end),
                "models": per,
                "spread_mm": _num(max(latest) - min(latest), 2) if len(latest) > 1 else None,
                "median_mm": _num(float(np.median(latest)), 2) if latest else None,
                "verdict": convergence_verdict(changes, latest),
            })
        return out

    # -- nowcast ------------------------------------------------------------------

    def _points(self) -> dict:
        pts = {"house": {"name": self.s.site.name, "lat": self.s.site.latitude, "lon": self.s.site.longitude}}
        scoring = self.s.scoring_point()
        pts["house"]["scored"] = scoring == "house"
        for st in self.s.stations:
            pts[st.name] = {"name": st.name, "lat": st.latitude, "lon": st.longitude,
                            "elevation_m": st.elevation_m, "has_gauge": st.rain_key is not None,
                            "scored": st.name == scoring}
        return pts

    def nowcast(self, history_hours: int = 24) -> dict:
        now = utcnow()
        out = {
            "enabled": self.nowcast_enabled, "generated_at": now.isoformat(),
            "label": ("Radar rain (NOAA MRMS, every 10 minutes) moved forward along its own motion as a "
                      "20-member STEPS ensemble. Unverified until the scores below say otherwise."
                      if self.radar_source else
                      "Three layers: GOES-19 infrared cloud-top PROXY (not a measurement; blind to warm "
                      "trade-wind showers), a model background for those showers scaled by the low cloud the "
                      "satellite sees upwind (visible by day), and showers already falling on a nearby station "
                      "carried downwind. Unverified until the scores below say otherwise."),
            "source": "radar" if self.radar_source else "satellite",
            "points": self._points(), "latest": None, "history": [], "bandwidth": None,
        }
        if not self.nowcast_enabled:
            return out
        thr = self.s.verification.rain_threshold_mm
        run = self.db.latest_nowcast()
        if run:
            ft = run.get("frame_time")
            latest = {
                "issued_at": _iso(run["issued_at"]), "frame_time": _iso(ft),
                "frame_age_min": _age_min(ft, now) if ft is not None else None,
                "status": run["status"], "method": run.get("method"), "detail": run.get("detail"),
                "motion": run.get("motion"), "wet_fraction": _num(run.get("wet_fraction"), 4),
                "proxy_version": run.get("proxy_version"), "windows": {},
                "layers": _layers_summary(run.get("layers")),
            }
            fresh = (latest["frame_age_min"] is not None
                     and latest["frame_age_min"] <= self.s.nowcast.max_frame_age_minutes)
            latest["current"] = run["status"] in ("ok", "dry") and fresh
            if latest["current"]:
                cal = calibrate.active(self.db) if hasattr(self.db, "latest_calibrations") else {}
                # The page shows the nowcast Home Assistant gets (nowcast.publish), when
                # that variant ran this cycle; else the satellite one, as the publisher does.
                want = self.s.nowcast.publish if not self.radar_source else "satellite"
                latest["published"] = "satellite"
                for name in out["points"]:
                    pts = self.db.nowcast_points(f"{name}|{want}", run["issued_at"], run["issued_at"]) \
                        if want != "satellite" else pd.DataFrame()
                    variant = not pts.empty
                    if variant:
                        latest["published"] = want
                    else:
                        pts = self.db.nowcast_points(name, run["issued_at"], run["issued_at"])
                    if pts.empty:
                        continue
                    r = pts.iloc[-1]
                    ve = [pd.Timestamp(v).to_pydatetime() for v in r["valid_end"]]
                    ws = []
                    sat = r.get("sat_member_mm") if hasattr(r, "get") else None
                    for hrs in (1, 2, 3):
                        w = window_stats(ve, np.asarray(r["member_mm"], dtype="float64"), int(r["step_minutes"]),
                                         now, hrs, thr)
                        if w:
                            # The calibration is fitted on the satellite nowcast: a variant goes without it.
                            c = None if variant else cal.get(hrs)
                            x = {"hours": hrs, "prob": _num(calibrate.apply(w["prob"], c), 3),
                                 "prob_raw": _num(w["prob"], 3), "calibrated": c is not None,
                                 "mean_mm": _num(w["mean_mm"], 2),
                                 "p10_mm": _num(w["p10_mm"], 2), "p90_mm": _num(w["p90_mm"], 2),
                                 "prob_satellite": None}
                            if sat is not None:
                                ws2 = window_stats(ve, np.asarray(sat, dtype="float64"), int(r["step_minutes"]),
                                                   now, hrs, thr)
                                x["prob_satellite"] = _num(ws2["prob"], 3) if ws2 else None
                            ws.append(x)
                    latest["windows"][name] = ws
            out["latest"] = latest

        start = now - timedelta(hours=history_hours)
        hist = self.db.nowcast_history(start, now)
        pts = self.db.nowcast_points("house", start, now)
        prob = {}
        for r in pts.itertuples():
            ve = [pd.Timestamp(v).to_pydatetime() for v in r.valid_end]
            w = window_stats(ve, np.asarray(r.member_mm, dtype="float64"), int(r.step_minutes),
                             pd.Timestamp(r.issued_at).to_pydatetime(), 1, thr)
            prob[pd.Timestamp(r.issued_at)] = None if w is None else _num(w["prob"], 3)
        out["history"] = [{"t": _iso(h.issued_at), "status": h.status,
                           "prob_1h": prob.get(pd.Timestamp(h.issued_at))} for h in hist.itertuples()]
        st = self.db.goes_frame_stats(start, self.s.goes.band)
        if st and st.get("frames"):
            out["bandwidth"] = {"frames_24h": int(st["frames"]), "mean_mb": _num(float(st["mean_bytes"]) / 1e6, 2),
                                "max_mb": _num(float(st["max_bytes"]) / 1e6, 2),
                                "budget_mb": self.s.goes.max_bytes_per_frame / 1e6}
            v = self.s.goes.visible
            sv = self.db.goes_frame_stats(start, v.band) if v.enabled else None
            if sv and sv.get("frames"):
                out["bandwidth"]["visible"] = {
                    "frames_24h": int(sv["frames"]), "mean_mb": _num(float(sv["mean_bytes"]) / 1e6, 2),
                    "max_mb": _num(float(sv["max_bytes"]) / 1e6, 2), "budget_mb": v.max_bytes_per_frame / 1e6}
        return out

    TB_LO, TB_HI = 190.0, 310.0

    def satellite(self, minutes: int = 120) -> dict:
        """The domain loop as compact uint8 brightness-temperature frames,
        plus the latest motion field as arrows."""
        now = utcnow()
        if not self.nowcast_enabled or self.tiles is None:
            return {"enabled": False, "frames": []}
        d = self.s.goes.domain
        frames = self.tiles.recent(now - timedelta(minutes=minutes), now)
        from nevis_forecast.nowcast.job import grid_from

        grid = grid_from(self.s)
        frames = [f for f in frames if f[1].shape == grid.shape]
        # Crop to the display window: rows/cols of the domain grid inside it.
        lv = self.s.web.loop_view
        rs, cs = slice(None), slice(None)
        bounds = {"lat_min": d.lat_min, "lat_max": d.lat_max, "lon_min": d.lon_min, "lon_max": d.lon_max}
        if lv is not None:
            ri = np.flatnonzero((grid.lats >= lv.lat_min) & (grid.lats <= lv.lat_max))
            ci = np.flatnonzero((grid.lons >= lv.lon_min) & (grid.lons <= lv.lon_max))
            if len(ri) > 1 and len(ci) > 1:
                rs, cs = slice(ri[0], ri[-1] + 1), slice(ci[0], ci[-1] + 1)
                bounds = {"lat_min": float(grid.lats[ri[-1]]), "lat_max": float(grid.lats[ri[0]]),
                          "lon_min": float(grid.lons[ci[0]]), "lon_max": float(grid.lons[ci[-1]])}
        frames = [(t, tb[rs, cs]) for t, tb in frames]
        enc = []
        for t, tb in frames:
            if self.radar_source:
                # Rain rate on a square-root scale: 0 → 0, 100 mm/h → 254.
                code = np.clip(np.round(np.sqrt(np.clip(tb, 0, 100) / 100) * 254), 0, 254)
            else:
                code = np.clip(np.round((tb - self.TB_LO) / (self.TB_HI - self.TB_LO) * 254), 0, 254)
            code = np.where(np.isfinite(tb), code, 255).astype("uint8")
            enc.append({"t": _iso(t), "data": base64.b64encode(code.tobytes()).decode()})
        shape = frames[-1][1].shape if frames else None
        arrows = []
        mo = self.tiles.motion()
        if mo is not None and not mo.get("reliable", True):
            mo = None                     # too little rain to track: no arrows
        if mo is not None and shape is not None and tuple(mo["velocity"].shape[1:]) == tuple(grid.shape):
            V = mo["velocity"][:, rs, cs]
            lats, lons = grid.lats[rs], grid.lons[cs]
            k = grid.km_per_pixel * 60 / mo["step_minutes"]
            stride = max(4, min(V.shape[1:]) // 6)
            for r in range(stride // 2, V.shape[1], stride):
                for c in range(stride // 2, V.shape[2], stride):
                    arrows.append([round(float(lats[r]), 3), round(float(lons[c]), 3),
                                   round(float(V[0, r, c] * k), 1), round(float(-V[1, r, c] * k), 1)])
        visible = None
        v = self.s.goes.visible
        if v.enabled and self.vis_tiles is not None:
            vf = self.vis_tiles.recent(now - timedelta(minutes=minutes), now)
            if vf:
                vf = [x for x in vf if x[1].shape == vf[-1][1].shape]   # skip tiles from an older strip
                venc = []
                for t, refl in vf:
                    # Square-root stretch: the sea is dark, cumulus bright.
                    code = np.clip(np.round(np.sqrt(np.clip(refl, 0, 1)) * 254), 0, 254)
                    code = np.where(np.isfinite(refl), code, 255).astype("uint8")
                    venc.append({"t": _iso(t), "data": base64.b64encode(code.tobytes()).decode()})
                vd = v.domain
                visible = {"bounds": {"lat_min": vd.lat_min, "lat_max": vd.lat_max, "lon_min": vd.lon_min,
                                      "lon_max": vd.lon_max},
                           "shape": list(vf[-1][1].shape), "frames": venc}
        return {
            "enabled": True, "generated_at": now.isoformat(), "visible": visible,
            "kind": "rain_rate" if self.radar_source else "tb", "rate_max_mm_h": 100,
            "bounds": bounds,
            "shape": list(shape) if shape else None, "tb_range_k": [self.TB_LO, self.TB_HI],
            "proxy_max_tb_k": self.s.nowcast.proxy.max_tb_k,
            "frames": enc, "points": self._points(),
            "motion": {"frame_time": _iso(mo["frame_time"]) if mo else None, "arrows_kmh": arrows},
        }

    # -- rain in the next few minutes ------------------------------------------------------

    def stations(self) -> dict:
        """Station health: reporting, usable hours, data-quality flags."""
        if not self.s.stations or not hasattr(self.db, "load_qc_flags"):
            return {"stations": []}
        from nevis_forecast.verify import quality

        return quality.health(self.s, self.db)

    def soon(self) -> dict:
        im = self.s.nowcast.imminent
        if not (self.nowcast_enabled and im.enabled):
            return {"enabled": False}
        out = {"enabled": True, "window_minutes": im.window_minutes, "alert_probability": im.alert_probability,
               "every_minutes": im.every_minutes, "status": "none"}
        if not hasattr(self.db, "latest_soon"):
            return out
        now = utcnow()
        row = self.db.latest_soon()
        if row:
            age = _age_min(row["issued_at"], now)
            out.update({"status": row["status"] if age is not None and age <= 3 * im.every_minutes + 2 else "stale",
                        "issued_at": _iso(row["issued_at"]), "age_min": age, "prob": _num(row["prob"]),
                        "minutes_until": _num(row["minutes_until"], 0), "raining_now": row["raining_now"],
                        "alert": row["alert"], "layers": row.get("layers")})
            if ((row.get("layers") or {}).get("radar") or {}).get("decides"):
                out["alert_probability"] = im.radar_alert_probability
        try:
            from nevis_forecast.nowcast.imminent import verify

            out["record"] = verify(self.s, self.db, now)
        except Exception as e:
            log.warning("rain-soon record failed: %s", e)
        return out

    # -- Phase 2 MOS ---------------------------------------------------------------------

    def mos(self) -> dict:
        m = self.s.mos
        if not m.enabled:
            return {"status": "disabled"}
        if not hasattr(self.db, "latest_mos_attempt"):
            return {"status": "not run yet"}
        last = self.db.latest_mos_attempt()
        active = self.db.active_mos_model()
        out = {"status": "active" if active else ("pass_through" if last else "not run yet"),
               "thresholds_mm": m.thresholds_mm, "issue_hour_utc": m.issue_hour_utc}
        if last:
            met = last.get("metrics") or {}
            out["last"] = {"version": last["version"], "trained_at": _iso(last["trained_at"]), "n_cases": last["n_cases"],
                           "promoted": last["promoted"], "reason": last.get("reason"), "gate": met.get("gate"),
                           "holdout": met.get("holdout")}
            out["last"]["history"] = met.get("history")
        past = None
        if not active:
            from nevis_forecast.mos import history

            past = history.load(self.s)
        if past:
            d = past[0]
            out["status"] = "active"
            out["active"] = {"version": d["version"], "trained_at": None, "n_cases": d["n_cases"], "holdout": d["holdout"],
                             "notes": d["notes"], "history": True, "trained_from": d["trained_from"],
                             "trained_through": d["trained_through"]}
        if active:
            met = active.get("metrics") or {}
            out["active"] = {"version": active["version"], "trained_at": _iso(active["trained_at"]),
                             "n_cases": active["n_cases"], "holdout": met.get("holdout"), "notes": met.get("notes")}
        if active or past:
            try:
                from nevis_forecast.mos.model import forecast_now

                out["now"] = forecast_now(self.s, self.db)
            except Exception as e:
                log.warning("MOS forecast failed: %s", e)
        return out

    # -- calibration -------------------------------------------------------------------

    def calibration(self) -> dict:
        c = self.s.verification.calibration
        if not c.enabled:
            return {"status": "disabled"}
        rows = self.db.latest_calibrations() if hasattr(self.db, "latest_calibrations") else []
        if not rows:
            return {"status": "not run yet", "require_key": c.require_key}
        wins = []
        for r in sorted(rows, key=lambda r: r["window_h"]):
            d = r.get("detail") or {}
            wins.append({"hours": r["window_h"], "adopted": r["adopted"], "n": r["n"], "n_wet": r["n_wet"],
                         "params": r.get("params"), "brier_raw": r.get("brier_raw"),
                         "brier_calibrated": r.get("brier_calibrated"), "reason": d.get("reason"),
                         "fitted_at": _iso(r["fitted_at"])})
        gate = ((rows[0].get("detail") or {}).get("gate")) or {}
        return {"status": "active" if any(w["adopted"] for w in wins) else "waiting" if not gate.get("open") else "not adopted",
                "method": c.version, "require_key": c.require_key, "lookback_days": c.lookback_days,
                "gate": gate, "windows": wins}

    # -- synthetic radar ---------------------------------------------------------------

    def radar(self) -> dict:
        now = utcnow()
        if not self.nowcast_enabled or self.tiles is None or not self.s.nowcast.radar.enabled:
            return {"enabled": False}
        r = self.tiles.radar() if hasattr(self.tiles, "radar") else None
        if r is None:
            return {"enabled": True, "status": "none"}
        age = (now - r["issued_at"]).total_seconds() / 60
        lat_min, lat_max, lon_min, lon_max, step = r["grid"]
        return {
            "enabled": True, "status": "ok" if age <= self.s.nowcast.max_frame_age_minutes else "stale",
            "issued_at": _iso(r["issued_at"]), "age_min": round(age, 1), "layered": r["layered"],
            "bounds": {"lat_min": lat_min, "lat_max": lat_max, "lon_min": lon_min, "lon_max": lon_max},
            "step_deg": step, "shape": list(r["prob"].shape[1:]), "step_minutes": r["step_minutes"],
            "steps": [{"t": _iso(t), "prob": np.round(r["prob"][k], 2).tolist(), "rate": np.round(r["rate"][k], 1).tolist()}
                      for k, t in enumerate(r["valid_end"])],
            "points": self._points(),
            "source": "radar" if self.radar_source else r.get("source", "satellite"),
            # Hybrid: the last hour as measured by Météo-France's radar (mm/h; null = no usable data).
            "observed": [{"t": _iso(o["t"]),
                          "rate": [[None if not np.isfinite(v) else round(float(v), 1) for v in row]
                                   for row in o["rate"]]}
                         for o in r.get("observed", [])],
            "label": ("Radar nowcast: not a measurement. Each square shows the chance of rain in that 10 minutes, "
                      "from the radar rain moved forward along its own motion."
                      if self.radar_source else
                      "Hybrid radar. The first frames are measured: the last hour of rain seen by Météo-France's "
                      "radars on Guadeloupe and Martinique (161 km away, so very shallow showers can be missed). "
                      "After that it is a forecast, not a measurement: the radar rain moved forward along its own "
                      "motion, plus model background showers and showers carried in from the stations, the last "
                      "two strengthened on windward slopes and high ground and weakened in the lee. Each forecast "
                      "square shows the chance of rain in that 10 minutes."
                      if r.get("source") == "hybrid" else
                      "The first frames are measured: the last hour of rain seen by Météo-France's radars on "
                      "Guadeloupe and Martinique (161 km away, so very shallow showers can be missed). After that "
                      "it is a forecast, not a measurement: the radar rain moved forward along its own motion. Each "
                      "forecast square shows the chance of rain in that 10 minutes."
                      if r.get("source") == "measured" else
                      "Synthetic radar: not a measurement. Each square shows the nowcast's chance of rain in that "
                      "10 minutes: satellite, model background showers and showers carried in from the stations, "
                      "the last two strengthened on windward slopes and high ground and weakened in the lee."),
        }

    # -- 1 km verification against the Météo-France radar (/1km) ----------------

    def onekm(self) -> dict:
        """The hourly verification job's summary (scores, progress, cycles)."""
        from nevis_forecast.verify import onekm

        s = onekm.load_summary(self.s)
        return s if s is not None else {"status": "none"}

    def onekm_hour(self, area: str, model: str, cycle: str, i: int) -> dict:
        """One hour of one run: the forecast map, the radar map and their
        scores, as uint8 on a square-root scale (0 → 0, 254 = 100 mm; 255 = no
        radar), plus terrain and land for drawing."""
        from datetime import datetime as _dt

        from nevis_forecast.verify import onekm, spatial
        from nevis_forecast.wrf.post import encode_rain

        meta = onekm.AREAS.get(area)
        if meta is None or model not in meta["models"]:
            return {"error": "unknown area or model"}
        try:
            cyc = _dt.fromisoformat(cycle)
        except ValueError:
            return {"error": "bad cycle"}
        row = self.db.wrf_map(meta["table"], model, cyc)
        if row is None:
            return {"error": "no such run"}
        f = spatial.field_from_row(area, row)
        if not 0 <= i < len(f.valid_end):
            return {"error": "hour out of range"}
        d = spatial.hour_detail(f, i, onekm.radar_hours(self.s), utcnow())

        def enc(a):
            return base64.b64encode(encode_rain(np.nan_to_num(a)).tobytes()).decode()

        radar = None
        if d["radar_mm"] is not None:
            code = encode_rain(np.nan_to_num(d["radar_mm"]))
            code[~np.isfinite(d["radar_mm"])] = 255
            radar = base64.b64encode(code.tobytes()).decode()
        return {
            "area": area, "model": model, "cycle": cyc.isoformat(), "i": i, "n": len(f.valid_end),
            "t": d["t"], "lead_h": d["lead_h"], "spinup": d["lead_h"] <= spatial.SPINUP_H,
            "bounds": f.bounds, "step_deg": f.step, "shape": list(f.rain.shape[1:]),
            "forecast": enc(d["forecast_mm"]), "radar": radar,
            "land": base64.b64encode(np.packbits(f.land).tobytes()).decode(),
            "terrain_max_m": round(float(f.terrain.max()), 0),
            "valid_fraction": d.get("valid_fraction"), "fss": d.get("fss"),
            "times": [t.isoformat() for t in f.valid_end],
        }

    # -- Phase 3 trial: the home-run 1 km model ------------------------------------

    WRF_STALE_HOURS = 36
    WRF_SPINUP_HOURS = 6

    def wrf(self) -> dict:
        """The newest 1 km WRF run's rain map, hourly, for the page. Nothing
        to show until the PC has stored a run; never part of the scores."""
        if not hasattr(self.db, "latest_wrf_field"):
            return {"enabled": False}
        try:
            rows = (self.db.wrf_fields(self.WRF_LAG_RUNS) if hasattr(self.db, "wrf_fields")
                    else [r for r in [self.db.latest_wrf_field()] if r])
        except Exception as e:                          # table not there yet: an older schema
            log.debug("wrf_field unavailable: %s", e)
            rows = []
        if not rows:
            return {"enabled": False}
        import gzip

        from nevis_forecast.wrf.post import decode_rain

        row = rows[0]
        now = utcnow()
        n, m = row["shape"]
        times = row["valid_end"]
        rain = np.frombuffer(gzip.decompress(row["rain_u8"]), dtype="uint8").reshape(len(times), n, m)
        terrain = np.frombuffer(gzip.decompress(row["terrain_gz"]), dtype="float32").reshape(n, m)
        land = np.unpackbits(np.frombuffer(gzip.decompress(row["land_gz"]), dtype="uint8"))[: n * m].reshape(n, m)
        b, step = row["bounds"], row["step_deg"]
        age_h = (now - row["issued_at"]).total_seconds() / 3600
        # Rain at the house: the map square it falls in.
        h = self._points()["house"]
        hj = int(round((b["lat_max"] - h["lat"]) / step))
        hi = int(round((h["lon"] - b["lon_min"]) / step))
        inside = 0 <= hj < n and 0 <= hi < m

        house = [{"t": _iso(t), "mm": round(float(decode_rain(rain[k, hj, hi])), 2)} for k, t in enumerate(times)]             if inside else []
        lagged = self._wrf_lagged(rows, rain, (hj, hi) if inside else None)
        detail = row.get("detail") or {}
        return {
            "enabled": True, "status": "ok" if age_h <= self.WRF_STALE_HOURS else "stale",
            "model": row["model"], "cycle": _iso(row["cycle"]), "issued_at": _iso(row["issued_at"]),
            "age_h": round(age_h, 1),
            "compute_minutes": round(detail["compute_seconds"] / 60) if detail.get("compute_seconds") else None,
            "bounds": b, "step_deg": step, "shape": [n, m],
            "terrain": np.round(terrain).astype(int).tolist(), "land": land.tolist(),
            "steps": [{"t": _iso(t), "data": base64.b64encode(rain[k].tobytes()).decode()} for k, t in enumerate(times)],
            "scale": "sqrt100",
            # A cold start has no cloud or rain: the first hours are dry while
            # the model builds its showers (the first run showed ~4 h).
            "spinup_hours": self.WRF_SPINUP_HOURS,
            "house": house, "points": self._points(), "lagged": lagged,
            "label": ("Trial: PEAK (Precipitation Estimates At 1 Km), our own weather model (WRF), run once a night on a PC from the 00 UTC GFS. "
                      "Each square is the rain it forecasts in that hour. Scored in the tables further down, but not used in the "
                      "forecast above; a shower in the wrong place by a few km is normal."),
        }

    WRF_LAG_RUNS = 3          # the newest run and up to two before it
    WRF_WET_MM = 0.2          # rain in the hour that counts as "rain"
    WRF_NEAR_CELLS = 2        # "nearby": within 2 squares (~2 km)

    def _wrf_lagged(self, rows: list[dict], rain_new: np.ndarray, house_ij: tuple[int, int] | None) -> dict:
        """A free, time-lagged ensemble: for each hour of the newest run, the
        earlier nightly runs that also cover it (outside their spin-up). Per
        hour and map square, how many runs have rain nearby; at the house,
        each run's amount. One run gives `members` of 1 everywhere."""
        import gzip

        from scipy.ndimage import maximum_filter

        from nevis_forecast.wrf.post import decode_rain

        new = rows[0]
        n, m = new["shape"]
        spin = timedelta(hours=self.WRF_SPINUP_HOURS)
        runs = [new]
        grids = [rain_new]
        for r in rows[1:]:
            if list(r["shape"]) != [n, m] or r["bounds"] != new["bounds"] or r["step_deg"] != new["step_deg"]:
                continue                                # a different map layout: not comparable
            grids.append(np.frombuffer(gzip.decompress(r["rain_u8"]), dtype="uint8").reshape(len(r["valid_end"]), n, m))
            runs.append(r)
        index = [{t: k for k, t in enumerate(r["valid_end"]) if t - r["cycle"] > spin} for r in runs]
        r0 = self.WRF_NEAR_CELLS
        yy, xx = np.mgrid[-r0:r0 + 1, -r0:r0 + 1]
        disc = (yy ** 2 + xx ** 2) <= r0 ** 2 + 0.5              # "within 2 km": round, not square
        members, agree, house = [], [], []
        for k, t in enumerate(new["valid_end"]):
            have = [g[ix[t]] for g, ix in zip(grids[1:], index[1:]) if t in ix]
            stack = [grids[0][k]] + have
            wet = [maximum_filter(decode_rain(s) >= self.WRF_WET_MM, footprint=disc, mode="constant") for s in stack]
            count = np.sum(wet, axis=0).astype("uint8")
            members.append(len(stack))
            # With one run there is nothing to agree on: the page shows that run.
            agree.append(base64.b64encode(count.tobytes()).decode() if len(stack) > 1 else None)
            if house_ij:
                hj, hi = house_ij
                mm = [round(float(decode_rain(g[ix[t]][hj, hi])), 2) if t in ix else None
                      for g, ix in zip(grids[1:], index[1:])]
                house.append({"t": _iso(t), "earlier_mm": mm, "near": int(count[hj, hi]), "members": len(stack)})
        return {"runs": [{"cycle": _iso(r["cycle"])} for r in runs], "wet_mm": self.WRF_WET_MM,
                "near_km": self.WRF_NEAR_CELLS, "members": members, "agree": agree, "house": house}

    # -- multi-year climate -----------------------------------------------------------

    def climate(self, force: bool = False) -> dict:
        if not self.s.climate.enabled:
            return {"status": "disabled"}
        with self._lock:
            if not force and self._climate is not None and time.monotonic() - self._climate_at < 3 * 3600:
                return self._climate
        from nevis_forecast.climate.job import summarize

        try:
            out = summarize(self.s, self.db)
        except Exception as e:
            log.warning("climate summary failed: %s", e)
            return {"status": "unavailable", "detail": str(e)}
        with self._lock:
            # Cache only a finished summary, so a fresh deploy's back-fill shows as soon as it lands.
            if out.get("status") == "ok":
                self._climate, self._climate_at = out, time.monotonic()
        return out

    # -- Phase 3 gate tracker --------------------------------------------------------

    def gate(self, force: bool = False) -> dict:
        ttl = 6 * 3600
        with self._lock:
            if not force and self._gate is not None and time.monotonic() - self._gate_at < ttl:
                return self._gate
            self._gate = self._compute_gate()
            self._gate_at = time.monotonic()
            return self._gate

    def _compute_gate(self) -> dict:
        from nevis_forecast.verify import gate as g

        if not self.s.web.gate_tracker:
            return {"enabled": False}

        now = utcnow()
        c = g.GateCriteria()
        start = now - timedelta(days=400)
        hourly = self.db.load_obs_hourly(self.rain_key, start, now)
        regional = self.s.arome.model if self.s.arome is not None and self.s.arome.enabled else None
        globals_ = list(self.s.open_meteo.models)
        fc = {m: self.db.load_forecast_values_near(m, PRECIP, start, now, c.issue_hour_utc)
              for m in globals_ + ([regional] if regional else []) + TRIAL_MODELS}
        primary = "house" if self.s.scoring_point() == "house" else next(
            (st.name for st in self.s.stations if st.rain_key == self.rain_key), self.rain_key)
        second = next(((st.name, st.rain_key) for st in self.s.stations
                       if st.rain_key and st.rain_key != self.rain_key), None)
        second_data = (second[0], self.db.load_obs_hourly(second[1], start, now)) if second else None
        out = g.evaluate(hourly, fc, globals_, regional, self.s.site.timezone, second_data, primary, c,
                         phase2_built=False, trial=[m for m in TRIAL_MODELS if not fc[m].empty])
        out["generated_at"] = now.isoformat()
        out["rain_source"] = self.rain_key
        out["interim_station"] = self.interim_station
        out["station"] = primary
        out["long_term"] = g.long_term(self.s.site.latitude, self.s.site.longitude)
        return out

    # -- scores ---------------------------------------------------------------------

    def scores(self, force: bool = False) -> dict:
        ttl = self.s.web.score_cache_minutes * 60
        with self._lock:
            if not force and self._scores is not None and time.monotonic() - self._scores_at < ttl:
                return self._scores
            self._scores = self._compute_scores()
            self._scores_at = time.monotonic()
            return self._scores

    def _compute_scores(self) -> dict:
        now = utcnow()
        days = self.s.web.score_days
        start = now - timedelta(days=days)
        hourly = self.db.load_obs_hourly(self.rain_key, start, now)
        base = {
            "generated_at": now.isoformat(), "days": days, "rain_source": self.rain_key,
            "interim_station": self.interim_station,
            "threshold_mm": self.s.verification.rain_threshold_mm, "windows": [],
            "nowcast_published": self.s.nowcast.publish,
        }
        if hourly.empty:
            base["note"] = "No hourly observations yet — nothing can be scored."
            return base
        model_fc = {m: self.db.load_forecast_values(m, PRECIP, start, now) for m in self.s.forecast_models()}
        model_fc = with_trial_models(self.db, model_fc, PRECIP, start, now)
        # PEAK is scored on its rain over the gauge, not over the house.
        scored = next((st for st in self.s.stations if st.rain_key == self.rain_key), None)
        if scored is not None and PEAK_MODEL in model_fc:
            model_fc = at_station(model_fc, load_peak_fields(self.db, start, now), scored.latitude, scored.longitude)
        nowcast = load_nowcast(self.s, self.db, start, now)
        radar = load_radar_nowcast(self.s, self.db, start, now)
        hybrid = load_radar_nowcast(self.s, self.db, start, now, variant="hybrid")
        for w in self.s.verification.windows:
            rows = score_window(hourly, model_fc, w, self.s, nowcast, radar, hybrid)
            base["windows"].append({
                "name": w.name, "start_h": w.start_h, "length_h": w.length_h,
                "rows": [{
                    "forecast": r.forecast, "kind": r.kind, "n": r.s.n,
                    "base_rate": _num(r.s.base_rate), "csi": _num(r.s.csi),
                    "persistence_csi": _num(r.persistence_csi), "pod": _num(r.s.pod), "far": _num(r.s.far),
                    "brier": _num(r.s.brier), "bss_vs_climatology": _num(brier_skill(r.s.brier, r.climatology_brier)),
                    "mae_mm": _num(r.s.mae_mm),
                } for r in rows],
            })
        return base
