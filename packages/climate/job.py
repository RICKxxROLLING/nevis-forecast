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

import logging
from datetime import date, datetime, timedelta  # noqa: F401

import httpx
import numpy as np
import pandas as pd

from nevis_forecast.config import Settings
from nevis_forecast.timeutil import utcnow

from . import indices as ix

log = logging.getLogger(__name__)
UA = {"User-Agent": "nevis-forecast/0.3"}


def fetch_era5(client: httpx.Client, s: Settings, start: date, end: date) -> pd.Series:
    c = s.climate
    # ERA5 cells are 0.25°: one decimal is the same cell and says less about
    # where the house is.
    params = {"latitude": round(s.site.latitude, 1), "longitude": round(s.site.longitude, 1),
              "start_date": start.isoformat(), "end_date": end.isoformat(), "daily": "precipitation_sum",
              "timezone": s.site.timezone, "models": c.model}
    r = client.get(c.base_url, params=params, timeout=120)
    r.raise_for_status()
    d = r.json()["daily"]
    return pd.Series(d["precipitation_sum"], index=pd.to_datetime(d["time"]).date, dtype="float64").dropna()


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
    end = (now - timedelta(days=1)).date()
    era = fetch_era5(client, s, start, end)
    n = db.upsert_climate_daily(c.source_name, list(era.items()))
    out = {"era5_days": n, "era5_last": str(era.index[-1]) if len(era) else None, "backfill": have is None}
    try:
        r = client.get(c.oni_url, timeout=60)
        r.raise_for_status()
        oni = parse_oni(r.text)
        out["oni_rows"] = db.upsert_climate_index("oni", [(row.season, row.year, row.anom) for row in oni.itertuples()])
    except Exception as e:  # ENSO is context; its absence must not block the rain record
        log.warning("ONI fetch failed: %s", e)
        out["oni_error"] = str(e)
    return out


def _gauge_daily(s: Settings, db, start: datetime, end: datetime) -> pd.Series:
    """The scored gauge's complete local days (mm)."""
    key = s.pairing.get("precipitation")
    if not key:
        return pd.Series(dtype="float64")
    h = db.load_obs_hourly(key, start, end)
    if h is None or h.empty:
        return pd.Series(dtype="float64")
    h = h.copy()
    h["day"] = (h["hour_end"] - pd.Timedelta(seconds=1)).dt.tz_convert(s.site.timezone).dt.date
    g = h.groupby("day").agg(total=("value", "sum"), n=("value", "count"), ok=("complete", "all"))
    return g.loc[(g["n"] == 24) & g["ok"], "total"]


def summarize(s: Settings, db, now: datetime | None = None) -> dict:
    c = s.climate
    now = now or utcnow()
    base = (c.baseline_start, c.baseline_end)
    daily = db.load_climate_daily(c.source_name)
    out: dict = {"source": c.label, "baseline": list(base), "generated_at": now.isoformat(),
                 "caveat": ("ERA5 sees Nevis as one 25 km grid cell, mostly sea, so its totals are lower than "
                            "the island's real rain. Use it for how unusual a period is, not for amounts.")}
    if daily is None or len(daily) < 365 * 25:
        out["status"] = "no data yet" if daily is None or daily.empty else "backfilling"
        return out
    daily.index = pd.DatetimeIndex(daily.index)
    last = daily.index.max().date()
    out["status"] = "ok"
    out["as_of"] = str(last)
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
    return out
