"""Station data quality: per-key, per-hour flags that keep bad observations
out of everything that learns from or is scored against them.

A flagged hour is read back as incomplete by `Database.load_obs_hourly`, so
verification, MOS, calibration, the gate, the 1 km checks and the nightly
auto-pick all skip it without knowing why. Checks:

  stuck    an instant sensor whose value has not changed for `stuck_hours`
           (e.g. a humidity sensor reading 100 % for a month)
  range    an hourly value outside the plausible range for its quantity
  lone_wet a gauge hour of `lone_wet_mm` or more while every other gauge
           and the radar over it were dry within an hour either side
           (sprinkler, knocked bucket, data spike)
  missed   a dry gauge hour, an hour either side included, while every
           other gauge had `missed_neighbour_mm` and the radar over it
           `missed_radar_mm` (blocked funnel, missed tips)
  ratio    a gauge whose `ratio_days`-day total is more than `ratio_band`
           times off the median of all gauges (calibration drift, siting)

A frozen station (HA showing the last values of a station that went
offline) is caught earlier, in the rollup (`stations[].alive_keys`).

Rain checks are deliberately conservative: on Nevis a shower can wet one
gauge and miss another 2 km away, and that is exactly what the forecast is
for. Only agreement of every neighbour AND the radar against one gauge
flags an hour.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from nevis_forecast.config import Settings
from nevis_forecast.obs.series import stale_intervals
from nevis_forecast.timeutil import utcnow

log = logging.getLogger(__name__)

CHECKS = ("stuck", "range", "lone_wet", "missed", "ratio")


@dataclass(frozen=True)
class Flag:
    key: str
    hour_end: datetime
    flag: str
    detail: str

    def row(self) -> tuple:
        return (self.key, self.hour_end, self.flag, self.detail)


# -- pure checks ----------------------------------------------------------------


def stuck_hours(key: str, obs: pd.DataFrame, hour_ends: pd.DatetimeIndex, start: datetime, end: datetime,
                min_hours: float) -> list[Flag]:
    """Hours inside a spell of at least `min_hours` without any change of value."""
    spells = stale_intervals([obs], start, end, timedelta(hours=min_hours))
    out = []
    for s, e in spells:
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        last = obs.loc[obs["ts"] <= s, "value"].dropna()
        held = f" at {last.iloc[-1]:g}" if not last.empty else ""
        for he in hour_ends:
            if he - pd.Timedelta(hours=1) < e and he > s:
                out.append(Flag(key, he.to_pydatetime(), "stuck",
                                f"unchanged{held} for {(e - s).total_seconds() / 3600:.0f} h"))
    return out


def out_of_range(key: str, hourly: pd.DataFrame, lo: float, hi: float) -> list[Flag]:
    out = []
    for r in hourly.itertuples():
        v = r.value
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        if v < lo or v > hi:
            out.append(Flag(key, pd.Timestamp(r.hour_end).to_pydatetime(), "range", f"{v:g} outside {lo:g}–{hi:g}"))
    return out


def _window_max(s: pd.Series, t: pd.Timestamp) -> float | None:
    """Max over t-1h..t+1h; None unless all three hours are known."""
    w = s.reindex([t - pd.Timedelta(hours=1), t, t + pd.Timedelta(hours=1)])
    return None if w.isna().any() else float(w.max())


def rain_neighbours(rain: dict[str, pd.Series], keys: dict[str, str], radar: dict[str, pd.Series] | None,
                    lone_wet_mm: float, missed_neighbour_mm: float, missed_radar_mm: float) -> list[Flag]:
    """lone_wet and missed. `rain`: station → hourly mm indexed by hour_end,
    NaN where the hour is not complete. `radar`: station → hourly mm (the
    wettest radar square within ~1 km), NaN or absent where unusable. Both
    checks need the radar: without it nothing is flagged."""
    out = []
    if radar is None or len(rain) < 2:
        return out
    for name, s in rain.items():
        others = {n: o for n, o in rain.items() if n != name}
        rad = radar.get(name)
        if rad is None:
            continue
        for t, v in s.items():
            if v is None or np.isnan(v):
                continue
            r = _window_max(rad, t)
            if r is None:
                continue
            # Judge against the neighbours that reported. A gauge with no
            # data here (offline, or just added) must not blind the check
            # for all the others, but it takes two that did to judge.
            nb = [x for x in (_window_max(o, t) for o in others.values()) if x is not None]
            if len(nb) < 2:
                continue
            if v >= lone_wet_mm and max(nb) == 0 and r < 0.1:
                out.append(Flag(keys[name], t.to_pydatetime(), "lone_wet",
                                f"{v:.1f} mm; other gauges and radar dry"))
            mine = _window_max(s, t)
            if mine == 0 and min(nb) >= missed_neighbour_mm and r >= missed_radar_mm:
                out.append(Flag(keys[name], t.to_pydatetime(), "missed",
                                f"dry; other gauges ≥{min(nb):.1f} mm, radar {r:.1f} mm"))
    return out


def rain_ratio(rain: dict[str, pd.Series], keys: dict[str, str], tz: str, days: int, min_mm: float,
               band: float) -> list[Flag]:
    """Each local day, compare each gauge's total over the `days` days ending
    that day with the median of all gauges; flag that day's hours of a gauge
    off by more than `band` either way. Needs three gauges, so one bad gauge
    cannot move the median far.

    Totals are over the hours every compared gauge reported, or a gauge that
    was offline for the wet part of the week would look far too dry. One with
    less than half the hours is left out rather than shrinking them for all."""
    out = []
    if len(rain) < 3:
        return out
    local = {n: s.copy() for n, s in rain.items()}
    for s in local.values():
        s.index = s.index.tz_convert(tz)
    table = pd.DataFrame(local).sort_index()
    dates = np.array(table.index.date)
    all_days = sorted(set(dates))
    for i, day in enumerate(all_days):
        if i + 1 < days:
            continue
        win = table[(dates >= all_days[i + 1 - days]) & (dates <= day)]
        win = win.loc[:, win.notna().sum() >= len(win) / 2]
        common = win.dropna()
        if win.shape[1] < 3 or len(common) < len(win) / 2:
            continue
        tot = common.sum()
        med = statistics.median(tot.tolist())
        for n, v in tot.items():
            if max(v, med) < min_mm:
                continue
            ratio = v / med if med > 0 else float("inf")
            if ratio > band or ratio < 1 / band:
                hours = local[n].index[local[n].index.date == day]
                txt = f"{days}-day total {v:.0f} mm vs median {med:.0f} mm of all gauges, same hours"
                out.extend(Flag(keys[n], h.tz_convert("UTC").to_pydatetime(), "ratio", txt) for h in hours)
    return out


def station_keys(settings: Settings, st) -> list[str]:
    """A station's keys: those named on it, plus every entity key with the
    same prefix as its rain key (pws3_humidity belongs with pws3_rain_today)."""
    named = {st.rain_key, st.wind_speed_key, st.wind_direction_key, *st.alive_keys} - {None}
    prefix = st.rain_key.split("_")[0] + "_" if st.rain_key else None
    same = {e.key for e in settings.home_assistant.entities if prefix and e.key.startswith(prefix)}
    return sorted(named | same)


# -- job ------------------------------------------------------------------------


def _hourly_series(h: pd.DataFrame) -> pd.Series:
    if h is None or h.empty:
        # A UTC time index even when empty, so a gauge with no hours yet (a
        # station just added) compares with timestamps like the others.
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC"))
    idx = pd.to_datetime(h["hour_end"], utc=True)
    v = pd.to_numeric(h["value"], errors="coerce").where(h["complete"].astype(bool))
    return pd.Series(v.to_numpy(dtype="float64"), index=idx)


def radar_at_stations(settings: Settings, hours: list[datetime], now: datetime) -> dict[str, pd.Series] | None:
    """The wettest radar square within ~1 km of each gauge, per hour, from the
    Antilles radar archive; None when there is no radar here."""
    if not settings.mf_radar.enabled:
        return None
    try:
        from nevis_forecast.goes.geo import Grid
        from nevis_forecast.obs import mfradar

        from . import onekm
        if not mfradar.covers(settings.site):
            return None
        radar = onekm.radar_hours(settings)
        g = Grid(*onekm.NEVIS_GRID)
    except Exception as e:
        log.warning("quality: no radar (%s)", e)
        return None
    cells = {}
    for st in settings.stations:
        i = int(round((g.lat_max - st.latitude) / g.step_deg))
        j = int(round((st.longitude - g.lon_min) / g.step_deg))
        if st.rain_key and 1 <= i < g.shape[0] - 1 and 1 <= j < g.shape[1] - 1:
            cells[st.name] = (i, j)
    vals: dict[str, list[float]] = {n: [] for n in cells}
    for t in hours:
        r = radar.hour(g, t, now)
        for n, (i, j) in cells.items():
            if r is None:
                vals[n].append(np.nan)
                continue
            box = r[i - 1:i + 2, j - 1:j + 2]
            vals[n].append(float(np.nanmax(np.clip(box, 0, None))) if np.isfinite(box).any() else np.nan)
    idx = pd.DatetimeIndex(pd.to_datetime(hours, utc=True))
    return {n: pd.Series(v, index=idx, dtype="float64") for n, v in vals.items()}


def evaluate(settings: Settings, db, start: datetime, end: datetime, now: datetime | None = None,
             radar: dict[str, pd.Series] | None | bool = True) -> list[Flag]:
    """Every flag for hours ending in (start, end]. Reads the hourly table
    unfiltered, so earlier flags never feed back into later checks."""
    q = settings.quality
    now = now or utcnow()
    src = settings.home_assistant.source_name
    hour_ends = pd.date_range(pd.Timestamp(start).ceil("h"), pd.Timestamp(end).floor("h"), freq="h", tz="UTC")
    hour_ends = hour_ends[hour_ends > pd.Timestamp(start)]
    flags: list[Flag] = []
    look = timedelta(hours=q.stuck_hours)
    for e in settings.home_assistant.entities:
        if e.kind == "instant":
            obs = db.load_observations(src, e.key, start - look, end)
            if not obs.empty:
                flags += stuck_hours(e.key, obs.dropna(subset=["value"]), hour_ends, start - look, end, q.stuck_hours)
        if e.kind in ("instant", "daily_total", "rate") and e.quantity in q.ranges:
            lo, hi = q.ranges[e.quantity]
            h = db.load_obs_hourly(e.key, start, end, raw=True)
            if not h.empty:
                flags += out_of_range(e.key, h, lo, hi)
    flags = [f for f in flags if pd.Timestamp(f.hour_end) > pd.Timestamp(start)]

    gauges = [st for st in settings.stations if st.rain_key]
    if len(gauges) >= 2:
        pad = timedelta(days=q.ratio_days + 1)
        keys = {st.name: st.rain_key for st in gauges}
        long = {st.name: _hourly_series(db.load_obs_hourly(st.rain_key, start - pad, end + timedelta(hours=1),
                                                           raw=True)) for st in gauges}
        near = {n: s[(s.index > pd.Timestamp(start) - pd.Timedelta(hours=1))] for n, s in long.items()}
        if radar is True:
            hrs = sorted(set().union(*[set(s.index) for s in near.values()]))
            radar = radar_at_stations(settings, [t.to_pydatetime() for t in hrs], now) if hrs else None
        rflags = rain_neighbours(near, keys, radar or None, q.lone_wet_mm, q.missed_neighbour_mm, q.missed_radar_mm)
        rflags += rain_ratio(long, keys, settings.site.timezone, q.ratio_days, q.ratio_min_mm, q.ratio_band)
        flags += [f for f in rflags if pd.Timestamp(start) < pd.Timestamp(f.hour_end) <= pd.Timestamp(end)]
    return flags


def run(settings: Settings, db, days: float | None = None, now: datetime | None = None) -> dict:
    """Recompute the flags for the last `days` (default quality.days) and
    replace whatever was stored for those hours."""
    q = settings.quality
    if not q.enabled:
        return {"enabled": False}
    now = now or utcnow()
    end = now.replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=days if days is not None else q.days)
    flags = evaluate(settings, db, start, end, now)
    db.replace_qc_flags(start, end, [f.row() for f in flags])
    counts: dict[str, int] = {}
    for f in flags:
        counts[f.flag] = counts.get(f.flag, 0) + 1
    log.info("quality: %d flagged key-hours %s", len(flags), counts)
    return {"flagged": len(flags), **counts}


def health(settings: Settings, db, now: datetime | None = None, days: int = 7) -> dict:
    """Per-station health for the site: is it reporting, how much of the last
    `days` is usable, what was flagged, and how its rain compares."""
    now = now or utcnow()
    src = settings.home_assistant.source_name
    start = now - timedelta(days=days)
    scored = settings.pairing.get("precipitation")
    flags = db.load_qc_flags(start, now)
    stations, totals = [], {}
    for st in settings.stations:
        keys = station_keys(settings, st)
        last_change = None
        for k in st.alive_keys:
            obs = db.load_observations(src, k, now - timedelta(days=2), now)
            if obs.empty:
                continue
            d = obs.dropna(subset=["value"])
            ch = d.loc[d["value"].ne(d["value"].shift()), "ts"]
            if not ch.empty:
                last_change = max(last_change, ch.iloc[-1]) if last_change is not None else ch.iloc[-1]
        quiet_min = None if last_change is None else (pd.Timestamp(now) - last_change).total_seconds() / 60
        frozen = bool(st.alive_keys) and (quiet_min is None or quiet_min > st.stale_after_minutes)
        rain = {"hours": 0, "usable": 0, "mm": None}
        if st.rain_key:
            h = db.load_obs_hourly(st.rain_key, start, now, raw=True)
            clean = db.load_obs_hourly(st.rain_key, start, now)
            rain["hours"] = int(len(h))
            rain["usable"] = int(clean["complete"].sum()) if not clean.empty else 0
            if not clean.empty:
                rain["mm"] = round(float(clean.loc[clean["complete"], "value"].sum()), 1)
                totals[st.name] = rain["mm"]
        f = flags[flags["key"].isin(keys)] if not flags.empty else flags
        by_check = {}
        sensors = {}
        if not f.empty:
            for (k, c), g in f.groupby(["key", "flag"]):
                by_check[c] = by_check.get(c, 0) + int(len(g))
                sensors.setdefault(k, []).append(c)
        status = "frozen" if frozen else ("warning" if by_check else "ok")
        stations.append({
            "station": st.name, "scored": st.rain_key == scored and scored is not None,
            "status": status, "last_change": None if last_change is None else last_change.isoformat(),
            "quiet_minutes": None if quiet_min is None else round(quiet_min),
            "rain": rain, "flags": by_check,
            "sensors": [{"key": k, "flags": sorted(set(v))} for k, v in sorted(sensors.items())],
        })
    if len(totals) >= 2:
        med = statistics.median(totals.values())
        for s in stations:
            mm = totals.get(s["station"])
            s["rain"]["vs_median"] = round(mm / med, 2) if mm is not None and med > 0 else None
    return {"generated_at": now.isoformat(), "days": days, "stations": stations,
            "checks": {"stuck_hours": settings.quality.stuck_hours, "lone_wet_mm": settings.quality.lone_wet_mm,
                       "ratio_band": settings.quality.ratio_band, "ratio_days": settings.quality.ratio_days}}
