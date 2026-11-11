"""Data behind the web page. Kept apart from FastAPI so it is testable with a
fake database, and so every number the page shows has one definition.

Honesty rules (plan §10) apply to every payload: each forecast carries its
age, scores always carry their baselines, and observations say which sensor
they came from — a nearby station is labelled as one.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nevis_forecast.config import Settings
from nevis_forecast.obs.ingest import catchment_missing_keys
from nevis_forecast.obs.series import covered_seconds
from nevis_forecast.timeutil import utcnow
from nevis_forecast.verify.report import score_window
from nevis_forecast.verify.scores import brier_skill

PRECIP = "precipitation"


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


class WebData:
    def __init__(self, settings: Settings, db, status_path: Path | None = None):
        self.s = settings
        self.db = db
        self.status_path = status_path or Path(settings.storage.data_path) / "status.json"
        self._scores: dict | None = None
        self._scores_at = 0.0
        self._lock = threading.Lock()

    @property
    def rain_key(self) -> str:
        return self.s.pairing.get(PRECIP, "rain_today")

    @property
    def interim_station(self) -> bool:
        return self.rain_key.startswith("pws_")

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

        runs = self.db.latest_runs(self.s.open_meteo.models)
        newest = max((r["fetched_at"] for r in runs), default=None)
        age = _age_min(newest, now)
        checks["forecasts"] = {
            "ok": age is not None and age <= w.forecast_max_age_minutes,
            "newest_fetch": _iso(newest), "age_min": age, "limit_min": w.forecast_max_age_minutes,
            "models_logged": len(runs), "models_configured": len(self.s.open_meteo.models),
        }

        end = self.db.last_covered_end(self.s.home_assistant.source_name)
        iage = _age_min(end, now)
        live = self._status().get("jobs", {}).get("ha_live")
        checks["ha_ingest"] = {
            "ok": iage is not None and iage <= w.ingest_max_age_minutes,
            "last_confirmed": _iso(end), "age_min": iage, "limit_min": w.ingest_max_age_minutes,
            "last_error": None if (live is None or live.get("ok")) else live.get("detail"),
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
        est = None if missing else self.db.latest_catchment()
        status = self._status()
        return {
            "site": {"name": self.s.site.name, "timezone": self.s.site.timezone},
            "generated_at": now.isoformat(),
            "phase": "0 — observations and raw model forecasts; no nowcast or MOS yet",
            "rain_source": {
                "key": self.rain_key,
                "entity_id": next((e.entity_id for e in self.s.home_assistant.entities if e.key == self.rain_key), None),
                "interim_station": self.interim_station,
            },
            "coverage": cov,
            "health": self.health(),
            "jobs": status.get("jobs", {}),
            "catchment": {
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
        runs = self.db.latest_runs(self.s.open_meteo.models)
        order = {m: i for i, m in enumerate(self.s.open_meteo.models)}
        runs = sorted(runs, key=lambda r: order.get(r["model"], 99))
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
            xs = [row.get(m) for m in models]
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
        local.index = local.index.tz_convert(self.s.site.timezone)
        days = []
        for day, g in local.groupby(local.index.date):
            full = len(g) == 24
            days.append({
                "date": str(day), "complete_day": full,
                "by_model": {m: _num(g[m].sum(min_count=1), 1) if m in g else None for m in models},
            })
        return {
            "generated_at": now.isoformat(),
            "label": "raw model output, uncorrected — Open-Meteo, each model separately",
            "models": [{
                "model": r["model"], "fetched_at": _iso(r["fetched_at"]), "age_min": _age_min(r["fetched_at"], now),
                "model_init_time": _iso(r["model_init_time"]), "grid_elevation_m": _num(r["grid_elevation"], 0),
            } for r in runs],
            "hours": hours_out,
            "days": days,
        }

    # -- recent: observed vs what was forecast a day ahead ----------------------------

    def recent(self, days: int = 7, min_lead_h: int = 24) -> dict:
        now = utcnow()
        start = now - timedelta(days=days)
        obs = self.db.load_obs_hourly(self.rain_key, start, now)
        fc = self.db.dayahead_forecasts(PRECIP, start, now, min_lead_h)
        hrs = pd.date_range(pd.Timestamp(start).ceil("h"), pd.Timestamp(now).floor("h"), freq="h", tz="UTC")
        o = obs.set_index("hour_end") if not obs.empty else pd.DataFrame(columns=["value", "complete"])
        f = fc.pivot_table(index="valid_time", columns="model", values="value", aggfunc="first") if not fc.empty else pd.DataFrame()
        models = [m for m in self.s.open_meteo.models if m in f.columns]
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
            })
        return {
            "generated_at": now.isoformat(),
            "rain_source": self.rain_key,
            "interim_station": self.interim_station,
            "min_lead_h": min_lead_h,
            "models_with_history": models,
            "hours": out,
        }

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
        }
        if hourly.empty:
            base["note"] = "No hourly observations yet — nothing can be scored."
            return base
        model_fc = {m: self.db.load_forecast_values(m, PRECIP, start, now) for m in self.s.open_meteo.models}
        for w in self.s.verification.windows:
            rows = score_window(hourly, model_fc, w, self.s)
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
