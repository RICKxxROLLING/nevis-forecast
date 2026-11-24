"""Fetching and summarising the long record.

Sources (both free, no key):
  * ERA5 reanalysis daily rain from Open-Meteo's historical API, 1991 to
    about a week ago, for the 0.25° cell over Nevis. Its absolute totals are
    low for Nevis (one grid cell, mostly sea); it is used for how unusual a
    period is against its own 1991–2020 climate, not for amounts.
  * NOAA CPC's Oceanic Niño Index (ONI): El Niño / La Niña, which shifts
    Caribbean wet-season rain.

The house's own gauges take over as their record grows: the summary already
sets their totals beside ERA5's on the same days.
"""

from __future__ import annotations

import calendar
import logging
from datetime import date, datetime, time, timedelta, timezone  # noqa: F401
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

from nevis_forecast.config import Settings
from nevis_forecast.timeutil import utcnow

from . import indices as ix

log = logging.getLogger(__name__)
UA = {"User-Agent": "nevis-forecast/0.3"}


def fetch_era5(client: httpx.Client, s: Settings, start: date, end: date,
               url: str | None = None, model: str | None = None) -> pd.Series:
    """Daily rain for the fixed Nevis cell (no house coordinates are sent)."""
    c = s.climate
    params = {"latitude": c.latitude, "longitude": c.longitude,
              "start_date": start.isoformat(), "end_date": end.isoformat(), "daily": "precipitation_sum",
              "timezone": s.site.timezone, "models": model or c.model}
    r = client.get(url or c.base_url, params=params, timeout=120)
    r.raise_for_status()
    d = r.json()["daily"]
    return pd.Series(d["precipitation_sum"], index=pd.to_datetime(d["time"]).date, dtype="float64").dropna()


def fill_gap(s: Settings, db, client: httpx.Client, end: date) -> dict:
    """ECMWF IFS daily rain for the days ERA5 has not reached yet, scaled to
    ERA5 by the ratio of their totals over the last year of overlap."""
    c = s.climate
    era = db.load_climate_daily(c.source_name)
    if era is None or era.empty:
        return {"days": 0}
    last = max(era.index)
    ifs = fetch_era5(client, s, last - timedelta(days=c.gap_overlap_days), end, c.gap_url, c.gap_model)
    common = [d for d in ifs.index if d in era.index]
    ratio = 1.0
    if len(common) >= 90 and ifs[common].sum() > 0:
        ratio = float(min(max(era[common].sum() / ifs[common].sum(), 0.2), 5.0))
    gap = ifs[[d for d in ifs.index if d > last]] * ratio
    n = db.replace_climate_daily(c.gap_source_name, [(d, round(float(v), 2)) for d, v in gap.items()])
    db.upsert_climate_index("ifs_scale", [("ratio", 0, ratio), ("overlap_days", 0, len(common))])
    return {"days": n, "ratio": round(ratio, 3), "overlap_days": len(common),
            "through": str(gap.index[-1]) if len(gap) else None}


def parse_oni(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        p = line.split()
        if len(p) == 4 and p[1].isdigit():
            try:
                rows.append((p[0], int(p[1]), float(p[2]), float(p[3])))
            except ValueError:
                continue
    return pd.DataFrame(rows, columns=["season", "year", "total", "anom"])


def update(s: Settings, db, client: httpx.Client | None = None, now: datetime | None = None) -> dict:
    c = s.climate
    now = now or utcnow()
    client = client or httpx.Client(headers=UA, follow_redirects=True)
    have = db.climate_last_day(c.source_name)
    start = date.fromisoformat(c.start) if have is None else have - timedelta(days=c.refresh_days)
    # Yesterday in Nevis: today is not a complete day yet.
    end = pd.Timestamp(now).tz_convert(s.site.timezone).date() - timedelta(days=1)
    era = fetch_era5(client, s, start, end)
    n = db.upsert_climate_daily(c.source_name, list(era.items()))
    out = {"era5_days": n, "era5_last": str(era.index[-1]) if len(era) else None, "backfill": have is None}
    if c.fill_gap:
        try:
            out["gap"] = fill_gap(s, db, client, end)
        except Exception as e:  # the ERA5 record stands without it
            log.warning("ERA5 gap fill failed: %s", e)
            out["gap"] = {"error": str(e)}
    try:
        r = client.get(c.oni_url, timeout=60)
        r.raise_for_status()
        oni = parse_oni(r.text)
        out["oni_rows"] = db.upsert_climate_index("oni", [(row.season, row.year, row.anom) for row in oni.itertuples()])
    except Exception as e:  # ENSO is context; its absence must not block the rain record
        log.warning("ONI fetch failed: %s", e)
        out["oni_error"] = str(e)
    return out


def _gauge_daily(s: Settings, db, start: datetime, end: datetime, key: str | None = None) -> pd.Series:
    """The scored gauge's complete local days (mm); `key` reads another
    hourly series (e.g. its imported long-term statistics) the same way."""
    key = key or s.pairing.get("precipitation")
    if not key:
        return pd.Series(dtype="float64")
    h = db.load_obs_hourly(key, start, end)
    if h is None or h.empty:
        return pd.Series(dtype="float64")
    h = h.copy()
    h["day"] = (h["hour_end"] - pd.Timedelta(seconds=1)).dt.tz_convert(s.site.timezone).dt.date
    g = h.groupby("day").agg(total=("value", "sum"), n=("value", "count"), ok=("complete", "all"))
    return g.loc[(g["n"] == 24) & g["ok"], "total"]


def gauge_year(s: Settings, db, year: int, end_day: date, daily_era5: pd.Series) -> dict | None:
    """The scored gauge's own rain this calendar year, as a cumulative curve on
    the year chart's day axis (29 Feb dropped, like year_curve). Days from the
    raw record; before it, from HA's long-term statistics; days in neither
    count as 0 and are reported."""
    from nevis_forecast.obs.ingest import gauge_history_key

    key = s.pairing.get("precipitation")
    if not key or not s.climate.gauge_label:
        return None
    tz = ZoneInfo(s.site.timezone)
    t0 = datetime(year, 1, 1, tzinfo=tz).astimezone(timezone.utc)
    t1 = datetime.combine(end_day + timedelta(days=1), time(), tzinfo=tz).astimezone(timezone.utc)
    raw = _gauge_daily(s, db, t0, t1)
    hist = _gauge_daily(s, db, t0, t1, key=gauge_history_key(key))
    days = {**{d: float(v) for d, v in hist.items()}, **{d: float(v) for d, v in raw.items()}}
    days = {d: v for d, v in days.items() if d.year == year and d <= end_day}
    if not days:
        return None
    first = min(days)
    cal = [first + timedelta(days=k) for k in range((end_day - first).days + 1)]
    cal = [d for d in cal if not (d.month == 2 and d.day == 29)]
    missing = sum(d not in days for d in cal)
    doy = lambda d: (d - date(year, 1, 1)).days - (1 if d.month > 2 and calendar.isleap(year) else 0)
    cum, tot = [None] * (doy(end_day) + 1), 0.0
    for d in cal:
        tot += days.get(d, 0.0)
        cum[doy(d)] = round(tot, 1)
    era = daily_era5[(daily_era5.index >= pd.Timestamp(first)) & (daily_era5.index <= pd.Timestamp(end_day))]
    return {"label": s.climate.gauge_label, "key": key, "since": str(first), "through": str(end_day),
            "total_mm": round(tot, 1), "days": len(cal), "missing_days": missing,
            "from_statistics_days": sum(d in hist.index and d not in raw.index for d in cal),
            "era5_mm": round(float(era.sum()), 1) if len(era) else None, "this_year": cum}


def summarize(s: Settings, db, now: datetime | None = None) -> dict:
    c = s.climate
    now = now or utcnow()
    base = (c.baseline_start, c.baseline_end)
    daily = db.load_climate_daily(c.source_name)
    gap = db.load_climate_daily(c.gap_source_name) if c.fill_gap else None
    era_last = max(daily.index) if daily is not None and not daily.empty else None
    if era_last is not None and gap is not None and not gap.empty:
        gap = gap[[d for d in gap.index if d > era_last]]
        daily = pd.concat([daily, gap]).sort_index()
    out: dict = {"source": c.label, "baseline": list(base), "generated_at": now.isoformat(),
                 "caveat": c.caveat}
    if daily is None or len(daily) < 365 * 25:
        out["status"] = "no data yet" if daily is None or daily.empty else "backfilling"
        return out
    daily.index = pd.DatetimeIndex(daily.index)
    last = daily.index.max().date()
    out["status"] = "ok"
    out["as_of"] = str(last)
    out["era5_through"] = str(era_last)
    n_gap = 0 if gap is None else len(gap)
    if n_gap:
        sc = db.load_climate_index("ifs_scale")
        ratio = None
        if sc is not None and not sc.empty and (sc["season"] == "ratio").any():
            ratio = float(sc.loc[sc["season"] == "ratio", "anom"].iloc[0])
        out["provisional"] = {"days": n_gap, "from": str(min(gap.index)), "source": "ECMWF IFS forecasts",
                              "scale": None if ratio is None else round(ratio, 2)}
    out["windows"] = [ix.window_vs_baseline(daily, last, d, base) for d in (30, 90, 182, 365)]

    monthly = ix.complete_months(daily)
    spis = {}
    for k in (1, 3, 6, 12):
        sp = ix.spi(monthly, k, base)
        latest = sp.dropna()
        if latest.empty:
            continue
        v = float(latest.iloc[-1])
        label, level = ix.spi_class(v)
        spis[f"spi{k}"] = {"value": round(v, 2), "month": latest.index[-1].strftime("%Y-%m"), "label": label,
                           "level": level}
        if k in (3, 12):
            tail = sp[sp.index >= latest.index[-1] - pd.DateOffset(years=c.history_years)]
            spis[f"spi{k}"]["history"] = [{"month": t.strftime("%Y-%m"), "value": None if not np.isfinite(x) else round(float(x), 2)}
                                          for t, x in tail.items()]
    out["spi"] = spis

    year = last.year
    out["year"] = ix.year_curve(daily, year, base)
    ann = ix.annual(daily)
    normal = float(ann[(ann.index >= base[0]) & (ann.index <= base[1])].mean())
    out["annual"] = {"normal_mm": round(normal), "years": [{"year": int(y), "total_mm": None if pd.isna(v) else round(float(v))}
                                                            for y, v in ann.items()],
                     "trend": ix.trend(ann[ann.index < year])}
    ytd = daily[daily.index.year == year]
    cur_doy = len(ytd)
    norm_ytd = out["year"]["p50"][min(cur_doy, 365) - 1] if out["year"]["p50"] and cur_doy else None
    out["ytd"] = {"total_mm": round(float(ytd.sum()), 1), "days": cur_doy,
                  "median_mm": norm_ytd,
                  "pct_of_median": round(100 * float(ytd.sum()) / norm_ytd) if norm_ytd else None}

    spells = ix.dry_spells(daily, c.dry_day_mm)
    yearly_max = spells.groupby(pd.DatetimeIndex(spells.index).year).max()
    base_max = yearly_max[(yearly_max.index >= base[0]) & (yearly_max.index <= base[1])]
    out["dry_spell"] = {"current_days": int(spells.iloc[-1]), "longest_this_year": int(yearly_max.get(year, 0)),
                        "normal_longest": int(base_max.median()) if len(base_max) else None,
                        "record_longest": int(base_max.max()) if len(base_max) else None, "dry_day_mm": c.dry_day_mm}

    seas = ix.seasons(daily)
    oni = db.load_climate_index("oni")
    if oni is not None and not oni.empty:
        o = oni.iloc[-1]
        out["enso"] = {"oni": round(float(o["anom"]), 2), "season": f"{o['season']} {int(o['year'])}",
                       "label": ix.oni_label(float(o["anom"])),
                       "by_phase": ix.enso_composite(seas, oni, base)}
    # The season so far, against the same stretch of every baseline year.
    wet = 6 <= last.month <= 11
    s0 = date(last.year, 6, 1) if wet else date(last.year if last.month == 12 else last.year - 1, 12, 1)
    so_far = ix.window_vs_baseline(daily, last, (last - s0).days + 1, base)
    out["season"] = {"name": "wet season (Jun–Nov)" if wet else "dry season (Dec–May)", "start": str(s0),
                     **{k: so_far[k] for k in ("total_mm", "normal_mm", "pct_of_normal", "percentile", "label")}}

    # The gauge beside ERA5 on the same complete days.
    try:
        g = _gauge_daily(s, db, now - timedelta(days=400), now)
        common = [d for d in g.index if pd.Timestamp(d) in daily.index]
        if common:
            gt = float(g[common].sum())
            et = float(daily.loc[[pd.Timestamp(d) for d in common]].sum())
            out["gauge"] = {"key": s.pairing.get("precipitation"), "days": len(common), "gauge_mm": round(gt, 1),
                            "era5_mm": round(et, 1), "ratio": round(gt / et, 2) if et > 0 else None,
                            "since": str(min(common))}
    except Exception as e:
        log.warning("gauge comparison failed: %s", e)
    # The gauge's own total this year, through yesterday (local).
    try:
        today = now.astimezone(ZoneInfo(s.site.timezone)).date()
        gy = gauge_year(s, db, year, min(today - timedelta(days=1), date(year, 12, 31)), daily)
        if gy:
            out["gauge_year"] = gy
    except Exception as e:
        log.warning("gauge year failed: %s", e)
    return out
