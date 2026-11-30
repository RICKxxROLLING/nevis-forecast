from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nevis_forecast.config import Window, load_settings
from nevis_forecast.verify.baselines import climatology_prob, model_window_forecast, persistence, window_totals
from nevis_forecast.verify.gaps import build_report, unavailable_fraction
from nevis_forecast.verify.report import markdown_to_html, render_markdown, score_window
from nevis_forecast.verify.scores import score

S = load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.yaml")
T0 = pd.Timestamp("2026-06-01", tz="UTC")


def hourly(values, complete=None):
    idx = pd.date_range(T0 + pd.Timedelta(hours=1), periods=len(values), freq="h", tz="UTC")
    return pd.DataFrame({"hour_end": idx, "value": values,
                         "complete": complete if complete is not None else [True] * len(values)})


def test_window_totals_and_persistence_alignment():
    hr = hourly([0, 1, 2, 3, 4, 5])
    tgt = window_totals(hr, 0, 2)
    # Issue at 01:00 (hour_end of first value): next 2 h are hour_ends 02:00, 03:00 → 1 + 2.
    assert tgt.loc[T0 + pd.Timedelta(hours=1), "observed"] == 3
    p = persistence(hr, 2)
    # Persistence at 03:00 = hours ending 02:00, 03:00 = 1 + 2.
    assert p.loc[T0 + pd.Timedelta(hours=3)] == 3


def test_incomplete_hours_excluded():
    hr = hourly([0, 1, 2, 3], complete=[True, False, True, True])
    tgt = window_totals(hr, 0, 1)
    assert not tgt.loc[T0 + pd.Timedelta(hours=1), "complete"]


def test_climatology_never_sees_the_future():
    # Rain every hour for 5 days, then the pattern flips. The probability
    # issued at any time must equal what a forecaster could know then.
    n = 24 * 10
    vals = [1.0] * (24 * 5) + [0.0] * (24 * 5)
    hr = hourly(vals)
    tgt = window_totals(hr, 0, 1)
    p = climatology_prob(tgt, 0, 1, 0.2, "UTC", prior_strength=0)
    # Day 3: all known history is rain → probability 1, regardless of the
    # dry future.
    assert p.loc[T0 + pd.Timedelta(days=3, hours=5)] == pytest.approx(1.0)
    # First issue time has no completed window yet.
    assert np.isnan(p.iloc[0])


def test_climatology_lag_for_day_ahead():
    hr = hourly([1.0] * (24 * 6))
    tgt = window_totals(hr, 24, 24)
    p = climatology_prob(tgt, 24, 24, 0.2, "UTC", prior_strength=5)
    # Nothing is known until the first 48 h window has fully ended.
    assert p.loc[: T0 + pd.Timedelta(hours=48)].isna().all()


def test_model_window_uses_latest_prior_run():
    t = T0 + pd.Timedelta(hours=10)
    vt = pd.date_range(t + pd.Timedelta(hours=1), periods=3, freq="h")
    fc = pd.concat([
        pd.DataFrame({"fetched_at": t - pd.Timedelta(hours=2), "valid_time": vt, "value": [9.0, 9.0, 9.0]}),
        pd.DataFrame({"fetched_at": t - pd.Timedelta(minutes=53), "valid_time": vt, "value": [1.0, 0.0, 0.5]}),
        pd.DataFrame({"fetched_at": t + pd.Timedelta(minutes=7), "valid_time": vt, "value": [7.0, 7.0, 7.0]}),
    ])
    out = model_window_forecast(fc, pd.DatetimeIndex([t]), 0, 3)
    assert out.iloc[0] == pytest.approx(1.5)


def test_scores_contingency():
    obs = pd.Series([0.0, 1.0, 1.0, 0.0])
    fc = pd.Series([1.0, 1.0, 0.0, 0.0])
    s = score(obs, fc, None, 0.2)
    assert (s.hits, s.misses, s.false_alarms, s.correct_negatives) == (1, 1, 1, 1)
    assert s.csi == pytest.approx(1 / 3)
    assert s.brier == pytest.approx(0.5)


def test_report_end_to_end_without_db():
    rng = np.random.default_rng(0)
    vals = (rng.random(24 * 30) < 0.15) * rng.exponential(2.0, 24 * 30)
    hr = hourly(vals.tolist())
    rows = score_window(hr, {}, Window(name="next_1h", start_h=0, length_h=1), S)
    names = [r.forecast for r in rows]
    assert names == ["persistence", "climatology"]
    assert all(r.s.n > 500 for r in rows)
    md = render_markdown({"next_1h": rows}, S, T0.to_pydatetime(), T0.to_pydatetime(), [])
    assert "| persistence |" in md and "BSS vs clim" in md
    assert "<table>" in markdown_to_html(md, "t")


def test_trial_model_is_scored_as_its_own_kind_only_when_it_has_runs():
    from nevis_forecast.verify.report import with_trial_models

    hr = hourly([0.0, 1.0] * 24 * 5)
    t0 = T0 - pd.Timedelta(hours=12)
    vt = pd.date_range(T0 + pd.Timedelta(hours=1), periods=24 * 10, freq="h", tz="UTC")
    wrf = pd.DataFrame({"fetched_at": t0, "valid_time": vt, "value": 0.5})

    class DB:
        def __init__(self, fc): self.fc = fc
        def load_forecast_values(self, m, *a): return self.fc if m == "wrf_1km" else pd.DataFrame()

    assert with_trial_models(DB(pd.DataFrame()), {}, "precipitation", T0, T0) == {}   # Beach: no row at all
    fc = with_trial_models(DB(wrf), {}, "precipitation", T0, T0)
    rows = {r.forecast: r for r in score_window(hr, fc, Window(name="next_1h", start_h=0, length_h=1), S)}
    assert rows["wrf-home wrf_1km"].kind == "trial model" and rows["wrf-home wrf_1km"].s.n > 100


def test_gap_report():
    t0 = datetime(2026, 11, 1, tzinfo=UTC)
    end = t0 + timedelta(days=1)
    cov = [(t0, t0 + timedelta(hours=12)), (t0 + timedelta(hours=12, minutes=6), end)]
    obs = pd.DataFrame({"ts": pd.to_datetime([t0 - timedelta(hours=1), t0 + timedelta(hours=6), t0 + timedelta(hours=6, minutes=30)], utc=True),
                        "value": [1.0, np.nan, 2.0]})
    rep = build_report(cov, {"rain_today": obs, "never_seen": obs.iloc[0:0]}, t0, end, 0.01)
    assert rep.ingest_missing_fraction == pytest.approx(6 / 1440)
    assert rep.entity_unavailable_fraction["rain_today"] == pytest.approx(30 / 1440)
    assert rep.entity_unavailable_fraction["never_seen"] == 1.0
    assert not rep.passed
    assert "FAIL" in rep.to_markdown()


def test_new_entity_is_measured_from_its_first_reading():
    """A sensor added mid-window (ISAINTTH45, 2026-11-11) must not fail the
    14-day gap check for two weeks; its outages after it appears still count."""
    t0 = datetime(2026, 11, 1, tzinfo=UTC)
    end = t0 + timedelta(days=1)
    obs = pd.DataFrame({"ts": pd.to_datetime([t0 + timedelta(hours=12), t0 + timedelta(hours=18)], utc=True),
                        "value": [1.0, np.nan]})
    assert unavailable_fraction(obs, t0, end) == pytest.approx(0.5)   # 6 h unavailable of 12 h known
    rep = build_report([(t0, end)], {"new": obs.iloc[:1]}, t0, end, 0.01)
    assert rep.entity_unavailable_fraction["new"] == 0 and rep.passed
    assert rep.entity_since["new"] == t0 + timedelta(hours=12)
    assert "new: since 2026-11-01 12:00" in rep.to_markdown()
