"""Auto-calibration of the nowcast's rain chances, gated on verification data.

What it corrects: the probability the nowcast states for rain in the next
1, 2 and 3 hours, against how often it actually rained at the gauge. A
two-parameter logistic map on the log-odds (Platt scaling),

    p' = σ(a + b · logit(p)),

fitted per window on the last `lookback_days` of hourly cases. Two
parameters need far less data than a free-form curve and cannot invent
structure that isn't there. It corrects the net effect of every layer
(satellite proxy, model background, nearcast, terrain) at once; the layers'
own settings stay as configured.

The gate (all must hold, or it stays off and says what it is waiting for):
  * the scored gauge is the one named in `calibration.require_key` (the
    house Tempest), so it never tunes itself to a station kilometres away;
  * at least `min_cases` complete hourly cases and `min_wet` rainy ones
    in the window;
  * the fit beats the uncorrected chances on the newest `holdout_fraction`
    of the cases, which it was not fitted on. Otherwise the chances are
    used as they are.

Every fit is recorded (adopted or not) with its numbers.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from nevis_forecast.config import Settings
from nevis_forecast.timeutil import utcnow

from .baselines import nowcast_window_forecast, window_totals

EPS = 0.01


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def apply(p: float | None, params: dict | None) -> float | None:
    """Calibrated chance; unchanged when there is no adopted fit."""
    if p is None or params is None:
        return p
    z = params["a"] + params["b"] * float(_logit(np.array([p]))[0])
    return float(1 / (1 + math.exp(-z)))


def fit_platt(p: np.ndarray, y: np.ndarray, iters: int = 50) -> dict:
    """Maximum-likelihood (a, b) by Newton's method, lightly regularised
    toward the identity (a=0, b=1) so a thin sample can't swing it far."""
    x = _logit(np.asarray(p, dtype="float64"))
    y = np.asarray(y, dtype="float64")
    a, b, lam = 0.0, 1.0, 1.0
    for _ in range(iters):
        z = np.clip(a + b * x, -30, 30)
        q = 1 / (1 + np.exp(-z))
        w = q * (1 - q)
        ga = np.sum(q - y) + lam * a
        gb = np.sum((q - y) * x) + lam * (b - 1)
        haa = np.sum(w) + lam
        hab = np.sum(w * x)
        hbb = np.sum(w * x * x) + lam
        det = haa * hbb - hab * hab
        if det <= 1e-12:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        a, b = a - da, b - db
        if abs(da) < 1e-8 and abs(db) < 1e-8:
            break
    return {"a": round(float(a), 4), "b": round(float(b), 4)}


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def gate(settings: Settings, n: int, n_wet: int) -> dict:
    c = settings.verification.calibration
    key = settings.pairing.get("precipitation")
    items = [
        {"name": "models scored at the house's own gauge"
         + ("" if key == c.require_key else " (still a nearby station; switch planned once the house gauge has a few weeks of data)"), "have": int(key == c.require_key), "need": 1},
        {"name": "complete hourly cases", "have": n, "need": c.min_cases},
        {"name": "rainy hours", "have": n_wet, "need": c.min_wet},
    ]
    return {"items": items, "open": all(i["have"] >= i["need"] for i in items), "scored_key": key}


def cases(settings: Settings, db, hours: int, end: datetime) -> pd.DataFrame:
    """Hourly (issue time, nowcast chance, rained?) for one window length."""
    c = settings.verification.calibration
    key = settings.pairing.get("precipitation")
    start = end - timedelta(days=c.lookback_days)
    hourly = db.load_obs_hourly(key, start, end) if key else pd.DataFrame()
    if hourly is None or hourly.empty:
        return pd.DataFrame(columns=["t", "p", "y"])
    from .report import load_nowcast

    runs = load_nowcast(settings, db, start, end)
    if runs is None or runs.empty:
        return pd.DataFrame(columns=["t", "p", "y"])
    targets = window_totals(hourly, 0, hours)
    _, prob = nowcast_window_forecast(runs, targets.index, 0, hours, settings.verification.rain_threshold_mm)
    ok = targets["complete"] & prob.notna()
    df = pd.DataFrame({"t": targets.index[ok], "p": prob[ok].to_numpy(),
                       "y": (targets.loc[ok, "observed"] > settings.verification.rain_threshold_mm).astype(float).to_numpy()})
    return df.sort_values("t").reset_index(drop=True)


def fit_window(settings: Settings, df: pd.DataFrame, hours: int) -> dict:
    """Gate, fit on the older cases, check on the newest, decide."""
    c = settings.verification.calibration
    n, n_wet = len(df), int(df["y"].sum()) if len(df) else 0
    g = gate(settings, n, n_wet)
    out = {"hours": hours, "n": n, "n_wet": n_wet, "gate": g, "adopted": False, "params": None,
           "method": c.version}
    if not g["open"]:
        out["reason"] = "waiting for verification data"
        return out
    k = int(n * (1 - c.holdout_fraction))
    train, test = df.iloc[:k], df.iloc[k:]
    if test["y"].sum() < 5 or train["y"].sum() < 10:
        out["reason"] = "too few rainy hours in the fit or the check period"
        return out
    params = fit_platt(train["p"].to_numpy(), train["y"].to_numpy())
    raw = brier(test["p"].to_numpy(), test["y"].to_numpy())
    cal = brier(np.array([apply(p, params) for p in test["p"]]), test["y"].to_numpy())
    out.update({"params": params, "brier_raw": round(raw, 4), "brier_calibrated": round(cal, 4),
                "n_check": len(test)})
    if cal < raw * (1 - c.min_improvement):
        # Adopt, refitted on everything so the newest weeks count too.
        out["params"] = fit_platt(df["p"].to_numpy(), df["y"].to_numpy())
        out["adopted"] = True
        out["reason"] = "beats the uncorrected chances on the newest cases"
    else:
        out["reason"] = "did not beat the uncorrected chances on the newest cases; not used"
    return out


def run(settings: Settings, db, now: datetime | None = None) -> dict:
    """Refit every window and record the outcome. Safe to run daily."""
    c = settings.verification.calibration
    now = now or utcnow()
    if not c.enabled:
        return {"status": "disabled"}
    out = {}
    for h in (1, 2, 3):
        r = fit_window(settings, cases(settings, db, h, now), h)
        db.insert_calibration({"fitted_at": now, "window_h": h, "method": c.version, "adopted": r["adopted"],
                               "n": r["n"], "n_wet": r["n_wet"], "params": r["params"],
                               "brier_raw": r.get("brier_raw"), "brier_calibrated": r.get("brier_calibrated"),
                               "detail": {"reason": r.get("reason"), "gate": r["gate"]}})
        out[f"{h}h"] = {k: r.get(k) for k in ("adopted", "n", "n_wet", "params", "brier_raw", "brier_calibrated", "reason")}
    return out


def active(db) -> dict[int, dict]:
    """The adopted parameters per window (hours), newest fit only."""
    try:
        rows = db.latest_calibrations()
    except Exception:
        return {}
    return {int(r["window_h"]): r["params"] for r in rows if r.get("adopted") and r.get("params")}
