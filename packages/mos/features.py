"""MOS features: one case per day, built only from what was known at the
issue time, plus the same features for "now" at inference.

Per case (issue time t, target = rain in (t, t + 24 h]):
  qpf_<model>     each model's 24 h total from its latest run fetched ≤ t
  qpf_median / qpf_mean / qpf_spread / qpf_n   the consensus and its spread
  frac_ge_<thr>   fraction of models at or above each threshold
  wind_u / wind_v primary model's mean 10 m wind over the window (m/s,
                  toward east / north): the windward/leeward split
  rh              primary model's mean 2 m relative humidity (%)
  msl_tend        primary model's pressure change over the window (hPa)
  month_sin/cos   season
  persist         rain observed in the 24 h before t
  observed        the target (training only)
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from nevis_forecast.config import Settings
from nevis_forecast.verify.baselines import model_window_forecast, window_totals

FEATURE_ORDER_TAIL = ["wind_u", "wind_v", "rh", "msl_tend", "month_sin", "month_cos", "persist"]


def _mean_window(fc: pd.DataFrame, times: pd.DatetimeIndex) -> pd.Series:
    return model_window_forecast(fc, times, 0, 24) / 24 if fc is not None and not fc.empty else pd.Series(np.nan, index=times)


def _uv(speed: pd.DataFrame, direction: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Speed + FROM-direction rows → u (toward east) and v (toward north)."""
    if speed.empty or direction.empty:
        return pd.DataFrame(), pd.DataFrame()
    m = speed.merge(direction, on=["fetched_at", "valid_time"], suffixes=("_s", "_d"))
    rad = np.radians(m["value_d"].astype(float))
    u = m[["fetched_at", "valid_time"]].assign(value=-m["value_s"].astype(float) * np.sin(rad))
    v = m[["fetched_at", "valid_time"]].assign(value=-m["value_s"].astype(float) * np.cos(rad))
    return u, v


def add_derived(df: pd.DataFrame, models: list[str], thresholds: list[float]) -> pd.DataFrame:
    q = df[[f"qpf_{m}" for m in models if f"qpf_{m}" in df]]
    df["qpf_median"] = q.median(axis=1)
    df["qpf_mean"] = q.mean(axis=1)
    df["qpf_spread"] = q.max(axis=1) - q.min(axis=1)
    df["qpf_n"] = q.notna().sum(axis=1)
    for t in thresholds:
        df[f"frac_ge_{t:g}"] = (q >= t).sum(axis=1) / df["qpf_n"].where(df["qpf_n"] > 0)
    month = pd.DatetimeIndex(df.index).month
    df["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    return df


def build_cases(s: Settings, db, start: datetime, end: datetime) -> pd.DataFrame:
    """Training cases between start and end (observed target included)."""
    m = s.mos
    key = s.pairing.get("precipitation")
    hourly = db.load_obs_hourly(key, start - timedelta(days=1), end) if key else pd.DataFrame()
    if hourly is None or hourly.empty:
        return pd.DataFrame()
    t = window_totals(hourly, 0, 24)
    t = t[(t.index.hour == m.issue_hour_utc) & t["complete"]]
    t = t[(t.index >= pd.Timestamp(start)) & (t.index <= pd.Timestamp(end))]
    if t.empty:
        return pd.DataFrame()
    idx = t.index
    df = pd.DataFrame({"observed": t["observed"]}, index=idx)
    models = s.forecast_models()
    for mod in models:
        fc = db.load_forecast_values_near(mod, "precipitation", start, end, m.issue_hour_utc)
        df[f"qpf_{mod}"] = model_window_forecast(fc, idx, 0, 24) if not fc.empty else np.nan
    p = m.primary_model
    near = lambda var: db.load_forecast_values_near(p, var, start, end, m.issue_hour_utc)  # noqa: E731
    u, v = _uv(near("wind_speed_10m"), near("wind_direction_10m"))
    df["wind_u"], df["wind_v"] = _mean_window(u, idx), _mean_window(v, idx)
    df["rh"] = _mean_window(near("relative_humidity_2m"), idx)
    df["msl_tend"] = _msl_tendency(near("pressure_msl"), idx)
    # Persistence: what fell in the 24 h before the issue time.
    past = window_totals(hourly, -24, 24)
    df["persist"] = past["observed"].where(past["complete"]).reindex(idx)
    return add_derived(df, models, m.thresholds_mm)


def _msl_tendency(fc: pd.DataFrame, times: pd.DatetimeIndex) -> pd.Series:
    """Pressure at +24 h minus at +1 h, from the latest run fetched ≤ t."""
    out = pd.Series(np.nan, index=times, dtype="float64")
    if fc is None or fc.empty:
        return out
    fc = fc.sort_values(["fetched_at", "valid_time"])
    fetched = pd.DatetimeIndex(fc["fetched_at"].unique()).sort_values()
    by = {k: g.set_index("valid_time")["value"] for k, g in fc.groupby("fetched_at")}
    for t in times:
        i = fetched.searchsorted(t, side="right") - 1
        if i < 0:
            continue
        g = by[fetched[i]]
        a, b = t + pd.Timedelta(hours=1), t + pd.Timedelta(hours=24)
        if a in g.index and b in g.index:
            out[t] = float(g[b]) - float(g[a])
    return out


def current(s: Settings, db, now: datetime, start: datetime | None = None) -> pd.DataFrame | None:
    """Features for the next 24 h from now (or from `start`, on the hour), from the latest fresh runs."""
    m = s.mos
    runs = [r for r in db.latest_runs(s.forecast_models())
            if (now - r["fetched_at"]).total_seconds() < s.web.model_max_age_minutes * 60]
    if not runs:
        return None
    vals = db.run_values([r["run_id"] for r in runs],
                         ["precipitation", "wind_speed_10m", "wind_direction_10m", "relative_humidity_2m", "pressure_msl"])
    if vals is None or vals.empty:
        return None
    vals = vals.copy()
    vals["valid_time"] = pd.to_datetime(vals["valid_time"], utc=True)
    model_of = {r["run_id"]: r["model"] for r in runs}
    vals["model"] = vals["run_id"].map(model_of)
    t0 = pd.Timestamp(now if start is None else start).floor("h")
    win = vals[(vals["valid_time"] > t0) & (vals["valid_time"] <= t0 + pd.Timedelta(hours=24))]
    row: dict = {}
    for mod in s.forecast_models():
        r = win[(win["model"] == mod) & (win["variable"] == "precipitation")]
        row[f"qpf_{mod}"] = float(r["value"].sum()) if len(r) == 24 else np.nan
    pm = win[win["model"] == m.primary_model].pivot_table(index="valid_time", columns="variable", values="value")
    if len(pm) == 24 and {"wind_speed_10m", "wind_direction_10m"} <= set(pm.columns):
        rad = np.radians(pm["wind_direction_10m"])
        row["wind_u"] = float((-pm["wind_speed_10m"] * np.sin(rad)).mean())
        row["wind_v"] = float((-pm["wind_speed_10m"] * np.cos(rad)).mean())
    row["rh"] = float(pm["relative_humidity_2m"].mean()) if "relative_humidity_2m" in pm and len(pm) == 24 else np.nan
    row["msl_tend"] = (float(pm["pressure_msl"].iloc[-1] - pm["pressure_msl"].iloc[0])
                       if "pressure_msl" in pm and len(pm) == 24 else np.nan)
    key = s.pairing.get("precipitation")
    hourly = db.load_obs_hourly(key, now - timedelta(hours=26), now) if key and start is None else None
    if hourly is not None and not hourly.empty:
        last = hourly[hourly["hour_end"] > pd.Timestamp(now) - pd.Timedelta(hours=24)]
        row["persist"] = float(last["value"].sum()) if len(last) >= 24 and last["complete"].all() else np.nan
    df = pd.DataFrame([row], index=pd.DatetimeIndex([t0]))
    return add_derived(df, s.forecast_models(), m.thresholds_mm)


def feature_columns(s: Settings) -> list[str]:
    cols = [f"qpf_{m}" for m in s.forecast_models()]
    cols += ["qpf_median", "qpf_mean", "qpf_spread", "qpf_n"]
    cols += [f"frac_ge_{t:g}" for t in s.mos.thresholds_mm]
    return cols + FEATURE_ORDER_TAIL

