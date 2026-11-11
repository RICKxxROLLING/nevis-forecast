"""Reference forecasts that anything we build must beat.

All baselines are built on an hourly grid of issue times `t` and a target
window (t + start, t + start + length]. They use only information available
at `t` — no leakage from the future.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def window_totals(hourly: pd.DataFrame, start_h: int, length_h: int) -> pd.DataFrame:
    """For each issue time t on the hourly grid: observed total over the
    target window, and whether every hour in it was completely observed.

    `hourly`: columns hour_end, value, complete (obs_hourly, rain in mm).
    Returns index = issue time, columns observed, complete.
    """
    s = hourly.set_index("hour_end").sort_index()
    idx = pd.date_range(s.index.min(), s.index.max(), freq="h", tz="UTC")
    s = s.reindex(idx)
    val = s["value"].astype("float64")
    comp = s["complete"].fillna(False).astype(bool) & val.notna()
    # Window (t+start, t+start+length] = hour_ends t+start+1 ... t+start+length.
    tot = val.rolling(length_h, min_periods=length_h).sum()
    ok = comp.rolling(length_h, min_periods=length_h).sum() == length_h
    shift = start_h + length_h
    return pd.DataFrame({
        "observed": tot.shift(-shift),
        "complete": ok.shift(-shift, fill_value=False).astype(bool),
    }, index=idx)


def persistence(hourly: pd.DataFrame, length_h: int) -> pd.Series:
    """Forecast for any window = what fell in the same-length window just
    ended at issue time. NaN if that past window was not fully observed."""
    s = hourly.set_index("hour_end").sort_index()
    idx = pd.date_range(s.index.min(), s.index.max(), freq="h", tz="UTC")
    s = s.reindex(idx)
    val = s["value"].astype("float64")
    comp = s["complete"].fillna(False).astype(bool) & val.notna()
    tot = val.rolling(length_h, min_periods=length_h).sum()
    ok = comp.rolling(length_h, min_periods=length_h).sum() == length_h
    return tot.where(ok)


def climatology_prob(targets: pd.DataFrame, start_h: int, length_h: int, threshold: float,
                     tz: str, prior_strength: float) -> pd.Series:
    """P(window total > threshold | month, local hour of issue), estimated
    only from windows that had fully ended by issue time, shrunk toward the
    overall rate known at that time.

    Rows sharing (month, hour) are ≥ 24 h apart, so skipping the k most
    recent same-key rows, k = ceil((start+length)/24), guarantees every
    window used had ended. NaN until any history exists.
    """
    lag_rows = max(1, math.ceil((start_h + length_h) / 24))
    df = targets.copy()
    df["y"] = np.where(df["complete"], (df["observed"] > threshold).astype(float), np.nan)
    local = df.index.tz_convert(tz)
    df["key"] = list(zip(local.month, local.hour))
    df["has"] = df["y"].notna().astype(float)
    df["y0"] = df["y"].fillna(0.0)

    g = df.groupby("key", sort=False)
    df["k_sum"] = g["y0"].cumsum() - df["y0"]
    df["k_n"] = g["has"].cumsum() - df["has"]
    # Shift within key by lag_rows-1 more so the last lag_rows rows are skipped.
    if lag_rows > 1:
        g2 = df.groupby("key", sort=False)
        df["k_sum"] = g2["k_sum"].shift(lag_rows - 1)
        df["k_n"] = g2["k_n"].shift(lag_rows - 1)

    lag_h = start_h + length_h
    all_sum = df["y0"].cumsum().shift(lag_h)
    all_n = df["has"].cumsum().shift(lag_h)
    p0 = all_sum / all_n.replace(0, np.nan)
    a = prior_strength
    p = (df["k_sum"] + a * p0) / (df["k_n"] + a)
    return p.where(all_n > 0)


def model_window_forecast(fc: pd.DataFrame, issue_times: pd.DatetimeIndex, start_h: int, length_h: int) -> pd.Series:
    """For each issue time t: total precipitation the model predicted for the
    target window, from the most recent run fetched at or before t. NaN if
    that run does not cover every hour of the window.

    `fc`: columns fetched_at, valid_time, value (one model, precipitation).
    """
    if fc.empty:
        return pd.Series(np.nan, index=issue_times)
    out = pd.Series(np.nan, index=issue_times, dtype="float64")
    runs = {k: g.set_index("valid_time")["value"] for k, g in fc.groupby("fetched_at")}
    fetched = np.array(sorted(runs))
    for t in issue_times:
        i = np.searchsorted(fetched, t, side="right") - 1
        if i < 0:
            continue
        run = runs[fetched[i]]
        hrs = pd.date_range(t + pd.Timedelta(hours=start_h + 1), periods=length_h, freq="h")
        vals = run.reindex(hrs)
        if vals.notna().all():
            out[t] = float(vals.sum())
    return out
