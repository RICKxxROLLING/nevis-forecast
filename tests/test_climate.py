"""Multi-year climate: the indices on synthetic records with known answers,
the fetch against a fake API, and the summary and page endpoint."""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from nevis_forecast.climate import indices as ix
from nevis_forecast.climate import job
from nevis_forecast.config import load_settings
from nevis_forecast.web.app import create_app
from nevis_forecast.web.demo import DemoDatabase

S = load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.yaml")
BASE = (1991, 2020)


def record(seed=1, end="2026-11-05", dry_from=None, factor=1.0):
    """Wet-day gamma rain, wetter Aug–Nov; optionally scaled down from a date."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("1991-01-01", end, freq="D")
    doy = days.day_of_year.to_numpy()
    p = 0.3 + 0.15 * np.sin((doy - 150) / 365 * 2 * np.pi)
    r = np.where(rng.random(len(days)) < p, rng.gamma(0.7, 7.0, len(days)), 0.0)
    if dry_from:
        r = np.where(days >= pd.Timestamp(dry_from), r * factor, r)
    return pd.Series(r, index=days.date)


def test_spi_is_standard_normal_over_the_baseline():
    m = ix.complete_months(record())
    for k in (1, 3, 12):
        sp = ix.spi(m, k, BASE)
        b = sp[(sp.index.year >= 1991) & (sp.index.year <= 2020)].dropna()
        assert abs(b.mean()) < 0.1 and 0.85 < b.std() < 1.15


def test_a_dry_spell_shows_as_drought_and_a_low_percentile():
    d = record(dry_from="2026-05-01", factor=0.35)
    m = ix.complete_months(d)
    v = ix.spi(m, 3, BASE).dropna().iloc[-1]
    assert v < -1.0 and ix.spi_class(v)[1].startswith("dry")
    w = ix.window_vs_baseline(d, date(2026, 11, 5), 90, BASE)
    assert w["pct_of_normal"] < 60 and w["percentile"] < 10 and "drier" in w["label"]
    same = ix.window_vs_baseline(record(), date(2026, 11, 5), 90, BASE)      # same weather, not dried
    assert same["percentile"] > w["percentile"] and same["pct_of_normal"] > w["pct_of_normal"]


def test_incomplete_windows_are_not_scored():
    d = record()
    d = d[~((pd.to_datetime(d.index) > "2026-10-01") & (pd.to_datetime(d.index) < "2026-10-20"))]
    w = ix.window_vs_baseline(d, date(2026, 11, 5), 90, BASE)
    assert w["total_mm"] is None and w["percentile"] is None


def test_dry_spells_and_year_curve():
    d = pd.Series([5, 0, 0, 0.5, 2, 0, 0], index=pd.date_range("2026-01-01", periods=7).date, dtype="float64")
    assert list(ix.dry_spells(d, 1.0)) == [0, 1, 2, 3, 0, 1, 2]
    y = ix.year_curve(record(), 2026, BASE)
    assert len(y["p50"]) == 365 and all(a <= b <= c for a, b, c in zip(y["p10"], y["p50"], y["p90"]))
    assert y["this_year"][-1] is not None and len(y["this_year"]) <= 365


def test_trend_detects_a_real_drift_and_not_noise():
    years = pd.Index(range(1991, 2026))
    rng = np.random.default_rng(4)
    flat = pd.Series(800 + rng.normal(0, 150, len(years)), index=years)
    up = pd.Series(600 + 12 * (years - 1991) + rng.normal(0, 40, len(years)), index=years)
    assert not ix.trend(flat)["significant"]
    t = ix.trend(up)
    assert t["significant"] and 100 < t["mm_per_decade"] < 140 and isinstance(t["mm_per_decade"], float)


def test_oni_parse_label_and_enso_composite():
    text = "SEAS  YR   TOTAL   ANOM\n  DJF 1991  27.0   0.4\n  JAS 2026  29.12   2.16\n  bad line\n"
    o = job.parse_oni(text)
    assert list(o["season"]) == ["DJF", "JAS"] and o["anom"].iloc[1] == 2.16
    assert ix.oni_label(2.46) == "very strong El Niño" and ix.oni_label(-0.7) == "weak La Niña" and ix.oni_label(0.2) == "neutral"
    years = list(range(1991, 2021))
    seas = pd.DataFrame({"wet": [400.0 if y % 3 == 0 else 600.0 for y in years]}, index=years)
    oni = pd.DataFrame({"season": ["JAS"] * len(years), "year": years, "anom": [1.0 if y % 3 == 0 else 0.0 for y in years]})
    c = ix.enso_composite(seas, oni, BASE)
    assert c["El Niño"]["pct_of_normal"] < 100 < c["neutral"]["pct_of_normal"] and "La Niña" not in c


class MemDB:
    def __init__(self, gauge=None):
        self.d, self.ix, self.gauge = {}, None, gauge

    def climate_last_day(self, src):
        return max(self.d) if self.d else None

    def upsert_climate_daily(self, src, rows):
        self.d.update(rows)
        return len(rows)

    def load_climate_daily(self, src):
        return pd.Series(self.d, dtype="float64").sort_index()

    def upsert_climate_index(self, name, rows):
        self.ix = pd.DataFrame(rows, columns=["season", "year", "anom"])
        return len(rows)

    def load_climate_index(self, name):
        return self.ix

    def load_obs_hourly(self, key, start, end):
        return self.gauge if self.gauge is not None else pd.DataFrame(columns=["hour_end", "value", "complete"])


def fake_api(rec: pd.Series, calls: list):
    def handler(req: httpx.Request):
        if "oni" in req.url.path:
            return httpx.Response(200, text="SEAS YR TOTAL ANOM\n JJA 2026 29.09 1.80\n JAS 2026 29.12 2.16\n")
        calls.append(dict(req.url.params))
        a, b = date.fromisoformat(req.url.params["start_date"]), date.fromisoformat(req.url.params["end_date"])
        sel = rec[(rec.index >= a) & (rec.index <= b)]
        return httpx.Response(200, json={"daily": {"time": [str(d) for d in sel.index],
                                                   "precipitation_sum": [round(float(v), 1) for v in sel]}})
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_update_backfills_once_then_refreshes_recent_days():
    s = S.model_copy(deep=True)
    s.site.latitude, s.site.longitude = 17.1449, -62.5871
    rec = record(dry_from="2026-05-01", factor=0.4)
    db, calls = MemDB(), []
    now = datetime(2026, 11, 6, 12, tzinfo=UTC)
    out = job.update(s, db, fake_api(rec, calls), now)
    assert out["backfill"] and out["era5_days"] == len(rec) and out["oni_rows"] == 2
    assert calls[0]["start_date"] == "1991-01-01"
    assert calls[0]["latitude"] == "17.1" and calls[0]["longitude"] == "-62.6"     # cell, not the house
    out2 = job.update(s, db, fake_api(rec, calls), now + timedelta(days=1))
    assert not out2["backfill"] and calls[1]["start_date"] == str(rec.index[-1] - timedelta(days=21))


def test_summary_reads_a_drought_and_sets_the_gauge_beside_era5():
    s = S.model_copy(deep=True)
    rec = record(dry_from="2026-05-01", factor=0.4)
    hrs = pd.date_range("2026-11-02 04:00", "2026-11-06 04:00", freq="h", tz="UTC")[1:]
    gauge = pd.DataFrame({"hour_end": hrs, "value": 0.5, "complete": True})
    db = MemDB(gauge)
    db.upsert_climate_daily("era5", list(rec.items()))
    db.upsert_climate_index("oni", [("JAS", 2026, 2.16)])
    sm = job.summarize(s, db, datetime(2026, 11, 6, 12, tzinfo=UTC))
    assert sm["status"] == "ok" and sm["as_of"] == "2026-11-05"
    assert sm["spi"]["spi3"]["level"].startswith("dry")
    assert [w["days"] for w in sm["windows"]] == [30, 90, 182, 365]
    assert sm["season"]["name"].startswith("wet") and sm["season"]["pct_of_normal"] < 70
    assert sm["enso"]["label"] == "very strong El Niño"
    assert sm["gauge"]["days"] == 4 and sm["gauge"]["gauge_mm"] == pytest.approx(48.0)
    assert sm["annual"]["trend"] is not None and len(sm["spi"]["spi3"]["history"]) > 100


def test_summary_before_the_backfill_says_so():
    assert job.summarize(S, MemDB())["status"] == "no data yet"


def test_climate_endpoint_on_the_demo(tmp_path):
    c = TestClient(create_app(S, DemoDatabase(S.forecast_models(), days=10), status_path=tmp_path / "s.json",
                              reports_dir=tmp_path))
    r = c.get("/api/climate").json()
    assert r["status"] == "ok" and r["enso"]["oni"] == 2.46
    pub = c.get("/api/climate", headers={"Cf-Connecting-Ip": "203.0.113.9"}).json()
    assert pub["status"] == "ok"
