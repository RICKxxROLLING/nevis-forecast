"""Catchment ratio: gallons into the cistern per inch of measured rain.

This is an ESTIMATE. It depends on the rain gauge, the cistern gauge, and an
event-segmentation heuristic. It is reported per storm and as a rolling
median; when enough events exist, a regression slope and intercept are given
too — the intercept is roughly the first-flush loss per storm, and a falling
slope over time means a blocked gutter or a stuck diverter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nevis_forecast.config import Catchment


@dataclass
class Estimate:
    rolling_median: float | None
    n_events: int
    slope: float | None
    intercept: float | None
    method: str

    def as_dict(self) -> dict:
        return {
            "rolling_median": self.rolling_median,
            "n_events": self.n_events,
            "slope": self.slope,
            "intercept": self.intercept,
            "method": self.method,
        }


def segment_events(rain_inc_in: pd.Series, dry_gap_h: float) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Group rain increments (inches, indexed by timestamp) into storms
    separated by at least `dry_gap_h` hours with no rain."""
    wet = rain_inc_in[rain_inc_in > 0].sort_index()
    if wet.empty:
        return []
    gap = pd.Timedelta(hours=dry_gap_h)
    events = []
    start = prev = wet.index[0]
    for t in wet.index[1:]:
        if t - prev >= gap:
            events.append((start, prev))
            start = t
        prev = t
    events.append((start, prev))
    return events


def on_intervals(states: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(start, end) spans during which a binary sensor's state was "on";
    `states`: ts, state (HA records on change; an open span runs to now)."""
    out, start = [], None
    for ts, s in zip(states["ts"], states["state"].astype(str).str.lower()):
        if s == "on" and start is None:
            start = ts
        elif s != "on" and start is not None:
            out.append((start, ts))
            start = None
    if start is not None:
        out.append((start, pd.Timestamp.max.tz_localize("UTC")))
    return out


def analyse_events(
    rain_inc_in: pd.Series,
    caught_inc_gal: pd.Series,
    volume_gal: pd.Series,
    cfg: Catchment,
    now: pd.Timestamp | None = None,
    flags: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] | None = None,
) -> pd.DataFrame:
    """One row per storm: rain, gallons caught, ratio, and whether it is
    excluded from the estimate (and why)."""
    lag = pd.Timedelta(hours=cfg.inflow_lag_hours)
    # Rain increments are reported at the end of their interval; inflow can
    # register slightly before the first logged rain increment.
    lead = pd.Timedelta(minutes=15)
    rows = []
    for start, end in segment_events(rain_inc_in, cfg.event_dry_gap_hours):
        rain = float(rain_inc_in[(rain_inc_in.index >= start) & (rain_inc_in.index <= end)].sum())
        w0, w1 = start - lead, end + lag
        caught = float(caught_inc_gal[(caught_inc_gal.index >= w0) & (caught_inc_gal.index <= w1)].sum())
        vol = volume_gal[(volume_gal.index >= w0) & (volume_gal.index <= w1)] if not volume_gal.empty else volume_gal
        reason = None
        if now is not None and w1 > now:
            reason = "inflow window still open"
        elif rain < cfg.min_event_rain_in:
            reason = f"rain {rain:.2f} in below {cfg.min_event_rain_in} in"
        elif any(a < w1 and b > w0 for a, b in sum((flags or {}).values(), [])):
            names = [k for k, iv in (flags or {}).items() if any(a < w1 and b > w0 for a, b in iv)]
            reason = f"{', '.join(names)} on during the event"
        elif cfg.usable_capacity_gal and not vol.empty and vol.max() >= cfg.usable_capacity_gal * cfg.overflow_fraction:
            reason = "cistern near full; overflow would bias the ratio low"
        ratio = caught / rain if rain > 0 else None
        rows.append({
            "start": start, "end": end, "rain_in": rain, "caught_gal": caught,
            "ratio": ratio, "excluded": reason is not None, "exclude_reason": reason,
        })
    return pd.DataFrame(rows, columns=["start", "end", "rain_in", "caught_gal", "ratio", "excluded", "exclude_reason"])


def estimate(events: pd.DataFrame, cfg: Catchment) -> Estimate:
    ok = events[~events["excluded"]] if not events.empty else events
    if ok.empty:
        return Estimate(None, 0, None, None, "no qualifying storm events yet")
    if len(ok) < cfg.min_valid_events:
        return Estimate(None, int(len(ok)), None, None,
                        f"{len(ok)} valid storm events; needs {cfg.min_valid_events} before publishing")
    recent = ok.sort_values("start").tail(cfg.rolling_events)
    median = float(recent["ratio"].median())
    slope = intercept = None
    method = f"median of last {len(recent)} events"
    if len(ok) >= cfg.min_events_for_regression and ok["rain_in"].nunique() > 1:
        slope, intercept = (float(x) for x in np.polyfit(ok["rain_in"], ok["caught_gal"], 1))
        method += f"; OLS over {len(ok)} events"
    return Estimate(median, int(len(ok)), slope, intercept, method)
