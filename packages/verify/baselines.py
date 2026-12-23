"""Reference forecasts that anything we build must beat.

All baselines are built on an hourly grid of issue times `t` and a target
window (t + start, t + start + length]. They use only information available
at `t` — no leakage from the future.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# Forecasts come in 0.1 mm steps, so totals often land exactly on the rain
# threshold. A running sum leaves 0.2 mm as 0.20000000000000018, which then
# counts as rain: totals are rounded to this many decimals (mm) first.
SUM_DECIMALS = 6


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
    tot = val.rolling(length_h, min_periods=length_h).sum().round(SUM_DECIMALS)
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
    tot = val.rolling(length_h, min_periods=length_h).sum().round(SUM_DECIMALS)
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
    # Vectorised: a window sum ending at every valid hour of every run, valid
    # only where the run has `length_h` consecutive hourly values ending there.
    fc = fc.sort_values(["fetched_at", "valid_time"]).reset_index(drop=True)
    g = fc.groupby("fetched_at", sort=False)
    total = g["value"].rolling(length_h, min_periods=length_h).sum().reset_index(level=0, drop=True).round(SUM_DECIMALS)
    span = fc["valid_time"] - g["valid_time"].shift(length_h - 1)
    total = total.where(span == pd.Timedelta(hours=length_h - 1))
    lookup = pd.Series(total.to_numpy(), index=pd.MultiIndex.from_arrays([fc["fetched_at"], fc["valid_time"]]))
    lookup = lookup[~lookup.index.duplicated()]

    fetched = pd.DatetimeIndex(fc["fetched_at"].unique()).sort_values()
    pos = fetched.searchsorted(issue_times, side="right") - 1
    has_run = pos >= 0
    run_for_t = fetched[np.clip(pos, 0, None)].where(has_run)
    window_end = issue_times + pd.Timedelta(hours=start_h + length_h)
    vals = lookup.reindex(pd.MultiIndex.from_arrays([run_for_t, window_end])).to_numpy()
    out = pd.Series(np.where(has_run, vals, np.nan), index=issue_times, dtype="float64")
    return out


def nowcast_window_forecast(runs: pd.DataFrame, issue_times: pd.DatetimeIndex, start_h: int, length_h: int,
                            threshold: float, max_age_minutes: float = 30) -> tuple[pd.Series, pd.Series]:
    """Ensemble mean amount and P(rain > threshold) for (t+start, t+start+length],
    from the latest nowcast run issued at or before each issue time t and at
    most `max_age_minutes` before it. Nothing from after t is used.

    `runs`: columns issued_at, step_minutes, valid_end, member_mm (as
    `Database.nowcast_points` returns them).
    """
    from nevis_forecast.nowcast.engine import window_stats

    amount = pd.Series(np.nan, index=issue_times, dtype="float64")
    prob = pd.Series(np.nan, index=issue_times, dtype="float64")
    if runs is None or runs.empty or not len(issue_times):
        return amount, prob
    r = runs.sort_values("issued_at").reset_index(drop=True)
    left = pd.DataFrame({"t": issue_times.sort_values()})
    m = pd.merge_asof(left, r.assign(row=r.index)[["issued_at", "row"]], left_on="t", right_on="issued_at",
                      direction="backward", tolerance=pd.Timedelta(minutes=max_age_minutes))
    for t, row in zip(m["t"], m["row"]):
        if pd.isna(row):
            continue
        run = r.loc[int(row)]
        ve = [pd.Timestamp(v).to_pydatetime() for v in run["valid_end"]]
        w = window_stats(ve, np.asarray(run["member_mm"], dtype="float64"), int(run["step_minutes"]),
                         (t + pd.Timedelta(hours=start_h)).to_pydatetime(), length_h, threshold)
        if w is not None:
            amount[t] = w["mean_mm"]
            prob[t] = w["prob"]
    return amount, prob
