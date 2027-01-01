"""Phase 3 gate tracker: is the evidence building toward a 1 km model, or
away from one?

The plan's gate (§7) opens only when Phases 0–2 have run for six months and
the reports show a specific gap downscaling could plausibly fill. This
module measures, from what is already logged:

  progress   complete observed days toward six months, both seasons, and
             enough rain days to judge by;
  resolution does AROME-Antilles (2.5 km, terrain resolved) beat the best
             global model on the day-ahead total, on the same days? A paired
             comparison with a bootstrap confidence interval, so noise is
             not read as a signal;
  bias       how far each global model's totals are from what fell. A large,
             steady bias is what Phase 2 corrects cheaply — evidence against
             needing 1 km;
  contrast   how differently rain falls at the two stations a few km apart:
             the hyperlocal effect a 1 km model would exist to capture.

The verdict is only ever a lean until Phase 2 exists, because the plan's
real test is beating the corrected forecast, not the raw one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import model_window_forecast, window_totals

WET_MONTHS = {6, 7, 8, 9, 10, 11}   # Leeward Islands wet season


@dataclass(frozen=True)
class GateCriteria:
    min_days: int = 182
    min_wet_days: int = 60
    min_dry_days: int = 60
    min_rain_days: int = 30
    rain_day_mm: float = 1.0
    # One day-ahead case per day, issued at this UTC hour (08:00 AST), so
    # cases don't overlap and the bootstrap can treat days as independent.
    issue_hour_utc: int = 12
    min_paired_days: int = 60
    bootstrap: int = 2000


def _daily_complete(hourly: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Local days with all 24 hours completely observed, and their totals."""
    if hourly.empty:
        return pd.DataFrame(columns=["date", "total"])
    h = hourly.copy()
    h["date"] = pd.to_datetime(h["hour_end"], utc=True).dt.tz_convert(tz).sub(pd.Timedelta(seconds=1)).dt.date
    g = h.groupby("date").agg(n=("value", "size"), ok=("complete", "sum"), total=("value", "sum"))
    g = g[(g["n"] == 24) & (g["ok"] == 24)]
    return g.reset_index()[["date", "total"]]


def progress(hourly: pd.DataFrame, tz: str, c: GateCriteria) -> dict:
    d = _daily_complete(hourly, tz)
    months = pd.to_datetime(d["date"]).dt.month if len(d) else pd.Series(dtype=int)
    wet = int(months.isin(WET_MONTHS).sum())
    items = [
        {"name": "complete days", "have": int(len(d)), "need": c.min_days},
        {"name": "wet-season days (Jun–Nov)", "have": wet, "need": c.min_wet_days},
        {"name": "dry-season days (Dec–May)", "have": int(len(d)) - wet, "need": c.min_dry_days},
        {"name": f"rain days (≥ {c.rain_day_mm:g} mm)", "have": int((d["total"] >= c.rain_day_mm).sum()) if len(d) else 0,
         "need": c.min_rain_days},
    ]
    for it in items:
        it["fraction"] = round(min(it["have"] / it["need"], 1.0), 3) if it["need"] else 1.0
    first = str(d["date"].min()) if len(d) else None
    return {"items": items, "ready": all(it["have"] >= it["need"] for it in items), "first_complete_day": first}


def _csi(obs: np.ndarray, fc: np.ndarray, thr: float) -> float | None:
    o, f = obs >= thr, fc >= thr
    hits, miss, fa = (o & f).sum(), (o & ~f).sum(), (~o & f).sum()
    d = hits + miss + fa
    return None if d == 0 else float(hits / d)


def day_ahead_cases(hourly: pd.DataFrame, fc_by_model: dict[str, pd.DataFrame], c: GateCriteria) -> pd.DataFrame:
    """One row per day: observed 24 h total after the daily issue time, and
    each model's total from its latest run fetched at or before it."""
    if hourly.empty:
        return pd.DataFrame()
    t = window_totals(hourly, 0, 24)
    t = t[(t.index.hour == c.issue_hour_utc) & t["complete"]]
    out = pd.DataFrame({"observed": t["observed"]})
    for m, fc in fc_by_model.items():
        out[m] = model_window_forecast(fc, t.index, 0, 24) if fc is not None and not fc.empty else np.nan
    return out


def model_stats(cases: pd.DataFrame, models: list[str], c: GateCriteria) -> list[dict]:
    rows = []
    for m in models:
        if m not in cases:
            continue
        ok = cases[["observed", m]].dropna()
        if ok.empty:
            rows.append({"model": m, "n": 0})
            continue
        o, f = ok["observed"].to_numpy(), ok[m].to_numpy()
        rows.append({
            "model": m, "n": int(len(ok)),
            "mae_mm": round(float(np.abs(f - o).mean()), 2),
            "bias_ratio": round(float(f.sum() / o.sum()), 2) if o.sum() > 0 else None,
            "csi": None if (c_ := _csi(o, f, c.rain_day_mm)) is None else round(c_, 2),
        })
    return rows


def paired_resolution_test(cases: pd.DataFrame, regional: str, globals_: list[str], c: GateCriteria,
                           seed: int = 1, label: str = "the 2.5 km model") -> dict:
    """Mean of |error regional| − |error best global| per day, with a
    bootstrap 95 % interval. Negative = the regional model is better.
    The best global model is picked on the paired days only."""
    have = [m for m in globals_ if m in cases]
    if regional not in cases or not have:
        return {"state": "unknown", "n": 0, "text": "no regional model logged"}
    common = cases[["observed", regional, *have]].dropna()
    n = len(common)
    if n < 10:
        days = "paired day" if n == 1 else "paired days"
        return {"state": "unknown", "n": n, "text": f"{n} {days} so far; need {c.min_paired_days}"}
    o = common["observed"].to_numpy()
    maes = {m: float(np.abs(common[m].to_numpy() - o).mean()) for m in have}
    best = min(maes, key=maes.get)
    d = np.abs(common[regional].to_numpy() - o) - np.abs(common[best].to_numpy() - o)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, n, size=(c.bootstrap, n))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    res = {"n": n, "best_global": best, "regional_mae_mm": round(float(np.abs(common[regional] - common["observed"]).mean()), 2),
           "best_global_mae_mm": round(maes[best], 2), "mean_diff_mm": round(float(d.mean()), 2),
           "ci95_mm": [round(float(lo), 2), round(float(hi), 2)]}
    if n < c.min_paired_days:
        res["state"], res["text"] = "early", f"{n} of {c.min_paired_days} paired days; provisional"
    elif hi < 0:
        res["state"], res["text"] = "helps", f"{label} is clearly better: terrain detail helps here"
    elif lo > 0:
        res["state"], res["text"] = "hurts", f"{label} is clearly worse than the best global model"
    else:
        res["state"], res["text"] = "unclear", "no clear difference: higher resolution isn't showing an edge"
    return res


def station_contrast(a: pd.DataFrame, b: pd.DataFrame, tz: str, c: GateCriteria) -> dict | None:
    """How differently rain falls at two gauges a few km apart."""
    da, db = _daily_complete(a, tz), _daily_complete(b, tz)
    if da.empty or db.empty:
        return None
    j = da.merge(db, on="date", suffixes=("_a", "_b"))
    if len(j) < 7:
        return {"n": int(len(j)), "text": f"{len(j)} common complete days so far"}
    wa, wb = j["total_a"] >= c.rain_day_mm, j["total_b"] >= c.rain_day_mm
    either = wa | wb
    return {
        "n": int(len(j)),
        "ratio": round(float(j["total_a"].sum() / j["total_b"].sum()), 2) if j["total_b"].sum() > 0 else None,
        "disagree_fraction": round(float((wa ^ wb).sum() / either.sum()), 2) if either.any() else None,
        "correlation": round(float(j["total_a"].corr(j["total_b"])), 2) if j["total_a"].std() > 0 and j["total_b"].std() > 0 else None,
    }


def verdict(prog: dict, resolution: dict, stats: list[dict], globals_: list[str], phase2_built: bool) -> dict:
    g = [s for s in stats if s["model"] in globals_ and s.get("bias_ratio") is not None]
    biased = bool(g) and np.median([s["bias_ratio"] for s in g]) < 0.7
    state = resolution.get("state")
    reasons = []
    if not prog["ready"]:
        reasons.append("not enough data yet for the plan's six-month gate")
    if state == "helps":
        lean = "toward"
        reasons.append("the 2.5 km model beats the best global model on the same days")
    elif state in ("unclear", "hurts"):
        lean = "away"
        reasons.append("higher resolution isn't beating the global models, so 1 km is unlikely to")
    else:
        lean = None
    if biased:
        reasons.append("the global models under-forecast consistently, which Phase 2 correction should fix cheaply")
        if lean is None:
            lean = "away"
    if not phase2_built:
        reasons.append("Phase 2 isn't built: a 1 km model must beat the corrected forecast, not the raw one")
    if prog["ready"] and lean == "toward" and phase2_built:
        st, text = "open", "Gate open: start the 1 km trial on the PC at Beach"
    elif prog["ready"] and lean == "away":
        st, text = "closed", "Evidence says no 1 km gap"
    elif lean == "toward":
        st, text = "leaning_toward", "Leaning toward a 1 km trial (provisional)"
    elif lean == "away":
        st, text = "leaning_away", "Leaning away from a 1 km model (provisional)"
    else:
        st, text = "too_early", "Too early to tell"
    return {"state": st, "text": text, "reasons": reasons}


def long_term(latitude: float, longitude: float) -> dict | None:
    """Years of day-ahead scores at another Nevis gauge (built offline by
    scripts/studies/longterm_rank.py), or None for a site it doesn't cover."""
    d = json.loads(Path(__file__).with_name("longterm.json").read_text(encoding="utf-8"))
    lat0, lat1, lon0, lon1 = d.pop("bounds")
    return d if lat0 <= latitude <= lat1 and lon0 <= longitude <= lon1 else None


def evaluate(hourly: pd.DataFrame, fc_by_model: dict[str, pd.DataFrame], globals_: list[str], regional: str | None,
             tz: str, second_station: tuple[str, pd.DataFrame] | None = None, primary_name: str = "",
             c: GateCriteria = GateCriteria(), phase2_built: bool = False,
             trial: list[str] | None = None) -> dict:
    """`trial` models (our own WRF) get a row in the model table only; the
    verdict and the resolution test use the operational models."""
    prog = progress(hourly, tz, c)
    cases = day_ahead_cases(hourly, fc_by_model, c)
    models = list(globals_) + ([regional] if regional else []) + list(trial or [])
    stats = model_stats(cases, models, c) if not cases.empty else []
    res = (paired_resolution_test(cases, regional, globals_, c) if regional and not cases.empty
           else {"state": "unknown", "n": 0, "text": "no day-ahead cases yet"})
    # The same test for our own trial models, shown beside AROME; never fed
    # to the verdict.
    trial_res = {m: paired_resolution_test(cases, m, globals_, c, label="PEAK (our 1 km model)")
                 for m in (trial or []) if not cases.empty}
    contrast = None
    if second_station is not None:
        contrast = station_contrast(hourly, second_station[1], tz, c)
        if contrast is not None:
            contrast["stations"] = [primary_name, second_station[0]]
    return {
        "criteria": c.__dict__, "progress": prog, "models": stats, "resolution": res,
        "resolution_trial": trial_res,
        "contrast": contrast, "phase2_built": phase2_built,
        "verdict": verdict(prog, res, stats, globals_, phase2_built),
    }
