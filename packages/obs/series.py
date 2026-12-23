"""Pure time-series logic for observations: parsing HA states, turning
resetting daily totals into increments, hourly rollups, and coverage."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

UNAVAILABLE_STATES = {"unavailable", "unknown", "none", ""}


def parse_state(state: str | None) -> tuple[float | None, str | None]:
    """Return (value, raw_state). value is None when the state is not a
    finite number; raw_state is kept only in that case."""
    if state is None:
        return None, "none"
    s = str(state).strip()
    try:
        v = float(s)
    except ValueError:
        return None, s
    if not math.isfinite(v):
        return None, s
    return v, None


def increments(values: pd.Series, noise_tolerance: float = 0.0) -> pd.Series:
    """Per-sample increments of a resetting cumulative series.

    - value rises: increment is the rise
    - value drops by more than `noise_tolerance`: a reset; the new value is
      what accumulated since the reset
    - value drops by no more than the tolerance: sensor noise; increment 0
      and the baseline stays at the previous high, so recovering to it is
      not double-counted
    NaN samples (unavailable) produce 0 and do not move the baseline.
    The first sample has increment 0: it is the baseline.
    """
    out = np.zeros(len(values))
    baseline: float | None = None
    for i, v in enumerate(values.to_numpy(dtype="float64")):
        if np.isnan(v):
            continue
        if baseline is None:
            baseline = v
            continue
        if v >= baseline:
            out[i] = v - baseline
            baseline = v
        elif baseline - v > noise_tolerance:
            out[i] = v
            baseline = v
        # else: noise, keep baseline
    return pd.Series(out, index=values.index)


def stale_intervals(samples: list[pd.DataFrame], start: datetime, end: datetime,
                    max_quiet: timedelta) -> list[tuple[datetime, datetime]]:
    """Spells in [start, end] when a station stopped reporting but Home
    Assistant kept showing its last values.

    A Weather Underground station that goes offline is not "unavailable" in
    HA: every sensor just holds its last reading, so a frozen rain gauge
    looks exactly like a dry one. `samples` are the station's busy sensors
    (temperature, humidity, pressure, wind direction: frames with columns
    ts, value); between them something changes every few minutes while the
    station is alive. Any spell longer than `max_quiet` in which none of them
    changed value is returned, as (last change, next change), or up to `end`
    if nothing has changed since.
    """
    times: list[pd.Timestamp] = []
    for df in samples:
        if df is None or df.empty:
            continue
        d = df.dropna(subset=["value"]).sort_values("ts")
        changed = d["value"].ne(d["value"].shift())
        times.extend(d.loc[changed, "ts"])
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    gaps = []
    prev = lo
    for t in sorted(times):
        if t <= prev:
            continue
        if t - prev > max_quiet:
            gaps.append((prev.to_pydatetime(), t.to_pydatetime()))
        prev = t
    if hi - prev > max_quiet:
        gaps.append((prev.to_pydatetime(), hi.to_pydatetime()))
    return gaps


# A sensor gone for no longer than this is treated as holding its value (a
# reconnect, a restart of its integration); longer, the hours are unobserved.
MAX_DROPOUT = timedelta(minutes=5)


def dropouts(obs: pd.DataFrame, start: datetime, end: datetime,
             tolerance: timedelta = MAX_DROPOUT) -> list[tuple[datetime, datetime]]:
    """Spells longer than `tolerance`, touching [start, end], in which the
    sensor itself had no number ("unavailable", "unknown"): from the first
    such state to the next reading, or to `end`. `obs`: columns ts, value,
    with the non-numeric rows still in."""
    if obs.empty:
        return []
    out, since = [], None
    d = obs.sort_values("ts")
    for t, v in zip(d["ts"], d["value"]):
        if pd.isna(v):
            since = t if since is None else since
        elif since is not None:
            out.append((since, t))
            since = None
    if since is not None:
        out.append((since, pd.Timestamp(end)))
    return [(s.to_pydatetime(), e.to_pydatetime()) for s, e in out
            if e - s > tolerance and e > pd.Timestamp(start)]


def mask_stale(hourly: pd.DataFrame, stale: list[tuple[datetime, datetime]]) -> pd.DataFrame:
    """Mark hours (hour_end - 1h, hour_end] that touch a stale spell as
    unobserved: value None, complete False. The hour in which the spell ends
    is masked too, because a daily total that catches up after a freeze puts
    the whole frozen spell's rain into that one hour."""
    if hourly.empty or not stale:
        return hourly
    out = hourly.copy()
    he = pd.to_datetime(out["hour_end"], utc=True)
    hs = he - pd.Timedelta(hours=1)
    bad = pd.Series(False, index=out.index)
    for s, e in stale:
        bad |= (hs < pd.Timestamp(e)) & (he > pd.Timestamp(s))
    out["value"] = out["value"].astype(object)
    out.loc[bad, "value"] = None
    out.loc[bad, "complete"] = False
    return out


def merge_intervals(intervals: list[tuple[datetime, datetime]]) -> list[tuple[datetime, datetime]]:
    merged: list[list[datetime]] = []
    for s, e in sorted(intervals):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def covered_seconds(intervals: list[tuple[datetime, datetime]], start: datetime, end: datetime) -> float:
    total = 0.0
    for s, e in merge_intervals(intervals):
        lo, hi = max(s, start), min(e, end)
        if hi > lo:
            total += (hi - lo).total_seconds()
    return total


def uncovered(intervals: list[tuple[datetime, datetime]], start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
    """The gaps in [start, end) not covered by any interval."""
    gaps = []
    cursor = start
    for s, e in merge_intervals(intervals):
        if e <= cursor:
            continue
        if s >= end:
            break
        if s > cursor:
            gaps.append((cursor, min(s, end)))
        cursor = max(cursor, e)
    if cursor < end:
        gaps.append((cursor, end))
    return gaps


def backfill_window(last_covered_end: datetime | None, now: datetime, margin: timedelta,
                    initial_lookback: timedelta) -> tuple[datetime, datetime]:
    """Where to backfill from after a (re)connect: from just before the last
    known-good moment, or `initial_lookback` on first start."""
    if last_covered_end is None:
        return now - initial_lookback, now
    return min(last_covered_end - margin, now), now


def hourly_rollup(
    obs: pd.DataFrame,
    kind: str,
    hour_ends: pd.DatetimeIndex,
    coverage: list[tuple[datetime, datetime]],
    noise_tolerance: float = 0.0,
) -> pd.DataFrame:
    """Roll native-cadence observations (columns ts, value — value already in
    canonical units) up to hours ending at `hour_ends`.

    daily_total → sum of increments in (hour_end - 1h, hour_end]
    instant     → time-weighted mean over the hour, holding each value until
                  the next sample (HA records on change)
    rate        → time integral over the hour (a rate in units/h → units),
                  holding each value until the next sample
    `complete` is True only when coverage spans the whole hour.
    """
    rows = []
    obs = obs.sort_values("ts").reset_index(drop=True) if not obs.empty else obs
    if kind == "daily_total" and not obs.empty:
        inc = increments(obs["value"], noise_tolerance)
        inc.index = obs["ts"]
    for he in hour_ends:
        hs = he - pd.Timedelta(hours=1)
        complete = covered_seconds(coverage, hs.to_pydatetime(), he.to_pydatetime()) >= 3600 - 1e-6
        if obs.empty:
            rows.append((he, None, 0, complete))
            continue
        if kind == "daily_total":
            in_hour = inc[(inc.index > hs) & (inc.index <= he)]
            n = int(len(in_hour))
            # Zero samples in a fully covered hour means nothing changed: 0.
            value = float(in_hour.sum()) if (n or complete) else None
            rows.append((he, value, n, complete))
        elif kind == "instant":
            value, n = _time_weighted_mean(obs, hs, he)
            rows.append((he, value, n, complete))
        elif kind == "rate":
            value, n = _time_integral(obs, hs, he)
            # No reading before or inside the hour: nothing known, unless the
            # hour was fully covered (then nothing fell).
            rows.append((he, value if value is not None else (0.0 if complete else None), n, complete))
        else:
            raise ValueError(f"cannot roll up kind {kind!r}")
    return pd.DataFrame(rows, columns=["hour_end", "value", "n_samples", "complete"])


def _time_integral(obs: pd.DataFrame, hs: pd.Timestamp, he: pd.Timestamp) -> tuple[float | None, int]:
    """∫ rate dt over the hour, in rate-units × hours, holding each reading
    until the next (HA records on change). Before the first known reading
    nothing is assumed."""
    mean, n = _time_weighted_mean(obs, hs, he)
    if mean is None:
        return None, n
    before = obs[obs["ts"] <= hs]
    inside = obs[(obs["ts"] > hs) & (obs["ts"] < he)]
    start = hs if not before.empty else inside["ts"].iloc[0]
    return mean * (he - start).total_seconds() / 3600, n


def _time_weighted_mean(obs: pd.DataFrame, hs: pd.Timestamp, he: pd.Timestamp) -> tuple[float | None, int]:
    before = obs[obs["ts"] <= hs]
    inside = obs[(obs["ts"] > hs) & (obs["ts"] < he)]
    pts = []
    if not before.empty:
        pts.append((hs, before["value"].iloc[-1]))
    pts.extend(zip(inside["ts"], inside["value"]))
    if not pts:
        return None, 0
    total_w, total = 0.0, 0.0
    for i, (t, v) in enumerate(pts):
        t_next = pts[i + 1][0] if i + 1 < len(pts) else he
        w = (t_next - t).total_seconds()
        if v is None or (isinstance(v, float) and np.isnan(v)) or w <= 0:
            continue
        total_w += w
        total += w * v
    if total_w == 0:
        return None, len(inside)
    return total / total_w, len(inside)
