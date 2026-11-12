"""Climate indicators from a daily rainfall record. Pure functions.

The baseline is the WMO normal period (1991–2020 by default). Everything is
judged against the record's own climate, so a source that is biased low
everywhere (ERA5 at 25 km over a small mountainous island) still says
correctly whether a period was unusually wet or dry.

  * percent of normal and percentile of rolling totals (30 d … 12 months),
    compared with the same calendar window in every baseline year;
  * SPI (Standardized Precipitation Index, McKee et al. 1993): k-month
    totals fitted per calendar month to a gamma distribution with a
    probability of zero, mapped to a standard normal. The usual drought
    classes follow from it;
  * dry spells, the year-to-date curve against the baseline's spread,
    annual totals with a linear trend, and rain by ENSO phase.
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
from scipy import stats

SPI_CLASSES = [  # (lower bound, label, level for the page)
    (2.0, "extremely wet", "wet3"),
    (1.5, "very wet", "wet2"),
    (1.0, "moderately wet", "wet1"),
    (-0.99, "near normal", "normal"),
    (-1.49, "moderate drought", "dry1"),
    (-1.99, "severe drought", "dry2"),
    (-math.inf, "extreme drought", "dry3"),
]


def spi_class(v: float | None) -> tuple[str, str] | tuple[None, None]:
    if v is None or not math.isfinite(v):
        return None, None
    for lo, label, level in SPI_CLASSES:
        if v >= lo:
            return label, level
    return SPI_CLASSES[-1][1], SPI_CLASSES[-1][2]


def percentile_label(p: float | None) -> str | None:
    if p is None:
        return None
    if p < 10:
        return "much drier than normal"
    if p < 30:
        return "drier than normal"
    if p <= 70:
        return "about normal"
    if p <= 90:
        return "wetter than normal"
    return "much wetter than normal"


def complete_months(daily: pd.Series, min_days: int = 28) -> pd.Series:
    """Monthly totals, NaN for months with too few days of data. Index:
    month start (Timestamp)."""
    d = daily.copy()
    d.index = pd.DatetimeIndex(d.index)
    tot = d.resample("MS").sum(min_count=1)
    n = d.resample("MS").count()
    days = tot.index.days_in_month
    ok = n >= np.minimum(min_days, days)
    return tot.where(ok)


def spi(monthly: pd.Series, scale: int, baseline: tuple[int, int]) -> pd.Series:
    """SPI-`scale` for every month with a complete `scale`-month total."""
    roll = monthly.rolling(scale, min_periods=scale).sum()
    out = pd.Series(np.nan, index=roll.index)
    for m in range(1, 13):
        sel = roll.index.month == m
        hist = roll[sel & (roll.index.year >= baseline[0]) & (roll.index.year <= baseline[1])].dropna()
        if len(hist) < 20:
            continue
        zeros = (hist <= 0).mean()
        pos = hist[hist > 0]
        if len(pos) < 10:
            continue
        a, _, scl = stats.gamma.fit(pos.to_numpy(), floc=0)
        x = roll[sel]
        h = zeros + (1 - zeros) * stats.gamma.cdf(np.maximum(x.to_numpy(), 0), a, loc=0, scale=scl)
        h = np.clip(h, 1e-6, 1 - 1e-6)
        out[sel] = np.where(np.isfinite(x.to_numpy()), stats.norm.ppf(h), np.nan)
    return out


def window_vs_baseline(daily: pd.Series, end: date, days: int, baseline: tuple[int, int]) -> dict:
    """Total of the `days` days ending `end`, against the same calendar
    window in each baseline year."""
    d = daily.copy()
    d.index = pd.DatetimeIndex(d.index)
    e = pd.Timestamp(end)
    cur = d[(d.index > e - pd.Timedelta(days=days)) & (d.index <= e)]
    total = float(cur.sum()) if cur.count() >= days * 0.95 else None
    hist = []
    for y in range(baseline[0], baseline[1] + 1):
        try:
            ey = e.replace(year=y)
        except ValueError:          # 29 Feb
            ey = e.replace(year=y, day=28)
        w = d[(d.index > ey - pd.Timedelta(days=days)) & (d.index <= ey)]
        if w.count() >= days * 0.95:
            hist.append(float(w.sum()))
    if total is None or len(hist) < 20:
        return {"days": days, "total_mm": total, "normal_mm": None, "pct_of_normal": None, "percentile": None,
                "label": None, "n_years": len(hist)}
    hist_a = np.array(hist)
    normal = float(np.mean(hist_a))
    pctl = float(stats.percentileofscore(hist_a, total, kind="mean"))
    return {"days": days, "total_mm": round(total, 1), "normal_mm": round(normal, 1),
            "pct_of_normal": round(100 * total / normal) if normal > 0 else None,
            "percentile": round(pctl), "label": percentile_label(pctl), "n_years": len(hist),
            "driest_mm": round(float(hist_a.min()), 1), "wettest_mm": round(float(hist_a.max()), 1)}


def dry_spells(daily: pd.Series, dry_mm: float) -> pd.Series:
    """Length of the dry run (days below `dry_mm`) ending on each day."""
    d = daily.dropna()
    run, out = 0, []
    for v in d.to_numpy():
        run = run + 1 if v < dry_mm else 0
        out.append(run)
    return pd.Series(out, index=d.index)


def year_curve(daily: pd.Series, year: int, baseline: tuple[int, int]) -> dict:
    """Cumulative rain through the year: this year, and the baseline's
    10th/50th/90th percentile by day of year (29 Feb dropped)."""
    d = daily.copy()
    d.index = pd.DatetimeIndex(d.index)
    d = d[~((d.index.month == 2) & (d.index.day == 29))]
    curves = {}
    for y in range(baseline[0], baseline[1] + 1):
        s = d[d.index.year == y]
        if s.count() >= 360:
            curves[y] = s.fillna(0).cumsum().to_numpy()[:365]
    cur = d[d.index.year == year]
    cur_c = cur.fillna(0).cumsum().where(cur.notna()) if len(cur) else cur
    if len(curves) < 20:
        return {"year": year, "days": [], "this_year": [], "p10": [], "p50": [], "p90": []}
    m = np.vstack([c for c in curves.values() if len(c) == 365])
    return {"year": year,
            "p10": np.round(np.percentile(m, 10, axis=0), 1).tolist(),
            "p50": np.round(np.percentile(m, 50, axis=0), 1).tolist(),
            "p90": np.round(np.percentile(m, 90, axis=0), 1).tolist(),
            "this_year": [None if not np.isfinite(v) else round(float(v), 1) for v in cur_c.to_numpy()]}


def annual(daily: pd.Series, min_days: int = 360) -> pd.Series:
    d = daily.copy()
    d.index = pd.DatetimeIndex(d.index)
    tot = d.groupby(d.index.year).sum(min_count=1)
    n = d.groupby(d.index.year).count()
    return tot.where(n >= min_days)


def trend(totals: pd.Series) -> dict | None:
    t = totals.dropna()
    if len(t) < 15:
        return None
    r = stats.linregress(t.index.to_numpy(dtype="float64"), t.to_numpy())
    mean = float(t.mean())
    return {"mm_per_decade": round(float(10 * r.slope), 1),
            "pct_per_decade": round(float(1000 * r.slope / mean), 1) if mean else None,
            "p_value": round(float(r.pvalue), 3), "years": [int(t.index[0]), int(t.index[-1])],
            "significant": bool(r.pvalue < 0.05)}


def seasons(daily: pd.Series) -> pd.DataFrame:
    """Wet (Jun–Nov) and dry (Dec–May, labelled by the year it ends) season
    totals, NaN when incomplete."""
    d = daily.copy()
    d.index = pd.DatetimeIndex(d.index)
    m = d.index.month
    season = np.where((m >= 6) & (m <= 11), "wet", "dry")
    year = np.where(m == 12, d.index.year + 1, d.index.year)
    df = pd.DataFrame({"v": d.to_numpy(), "season": season, "year": year})
    g = df.groupby(["year", "season"])["v"]
    tot = g.sum(min_count=1)
    n = g.count()
    need = pd.Series({"wet": 180, "dry": 178})
    ok = n >= need.reindex(n.index.get_level_values("season")).to_numpy()
    return tot.where(ok).unstack("season")


def oni_label(v: float | None) -> str | None:
    if v is None:
        return None
    a = abs(v)
    if a < 0.5:
        return "neutral"
    strength = "weak" if a < 1.0 else "moderate" if a < 1.5 else "strong" if a < 2.0 else "very strong"
    return f"{strength} {'El Niño' if v > 0 else 'La Niña'}"


def enso_composite(seas: pd.DataFrame, oni: pd.DataFrame, baseline: tuple[int, int]) -> dict:
    """Wet-season rain as % of normal, averaged by the ENSO phase of that
    season (ONI for Jul–Sep)."""
    if seas is None or "wet" not in seas or oni is None or oni.empty:
        return {}
    wet = seas["wet"]
    base = wet[(wet.index >= baseline[0]) & (wet.index <= baseline[1])].dropna()
    if len(base) < 20:
        return {}
    normal = float(base.mean())
    jas = oni[oni["season"] == "JAS"].set_index("year")["anom"]
    out = {}
    for phase, test in (("El Niño", lambda x: x >= 0.5), ("La Niña", lambda x: x <= -0.5),
                        ("neutral", lambda x: -0.5 < x < 0.5)):
        yrs = [y for y in wet.dropna().index if y in jas.index and test(jas[y])]
        if len(yrs) >= 3:
            out[phase] = {"pct_of_normal": round(100 * float(wet[yrs].mean()) / normal), "n": len(yrs),
                          "years": [int(y) for y in yrs]}
    return out
