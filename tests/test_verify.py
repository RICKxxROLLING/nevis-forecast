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


def _peak_field(cycle, rain):
    from nevis_forecast.verify.spatial import FieldRun

    hours, n, m = rain.shape
    vt = [cycle + timedelta(hours=k + 1) for k in range(hours)]
    return FieldRun("nevis", "wrf_1km", cycle, cycle + timedelta(hours=11), vt, rain.astype("float32"),
                    np.zeros((n, m), "float32"), np.ones((n, m), bool),
                    {"lat_min": 17.0, "lat_max": 17.2, "lon_min": -62.7, "lon_max": -62.5}, 0.01)


def test_peak_point_rain_is_bilinear_and_none_off_the_map():
    from nevis_forecast.verify.spatial import point_rain

    # Rain rising west → east by 1 mm per column; rows identical.
    rain = np.tile(np.arange(21, dtype="float32"), (2, 21, 1))
    f = _peak_field(datetime(2026, 12, 1, tzinfo=UTC), rain)
    assert point_rain(f, 17.1, -62.6)[0] == pytest.approx(10.0)
    assert point_rain(f, 17.1, -62.655)[0] == pytest.approx(4.5)
    assert point_rain(f, 17.2, -62.5)[1] == pytest.approx(20.0)        # the far corner is on the map
    assert point_rain(f, 17.3, -62.6) is None


def test_peak_is_scored_over_each_station_not_the_house():
    from nevis_forecast.verify.report import at_station, peak_at_point

    cyc = datetime(2026, 12, 1, tzinfo=UTC)
    rain = np.zeros((30, 21, 21), "float32")
    rain[:, :, 15:] = 2.0                                               # wet east of -62.55
    fields = [_peak_field(cyc, rain), _peak_field(cyc + timedelta(days=1), rain)]
    house = pd.DataFrame({"fetched_at": pd.Timestamp(cyc), "valid_time": pd.Timestamp(cyc), "value": [9.0]})
    other = pd.DataFrame({"fetched_at": [], "valid_time": [], "value": []})
    fc = {"wrf_1km": house, "ecmwf_ifs025": other}

    east = at_station(fc, fields, 17.1, -62.52)
    west = at_station(fc, fields, 17.1, -62.65)
    assert east["ecmwf_ifs025"] is other                                # global models keep the house point
    assert list(east["wrf_1km"].columns) == ["fetched_at", "valid_time", "value"]
    assert len(east["wrf_1km"]) == 60 and (east["wrf_1km"]["value"] == 2.0).all()
    assert (west["wrf_1km"]["value"] == 0.0).all()
    # Issued when the house run was, so the same run is used at the same lead.
    assert east["wrf_1km"]["fetched_at"].iloc[0] == pd.Timestamp(cyc + timedelta(hours=11))
    # No maps: PEAK is left out at the station, never scored on the house point.
    assert "wrf_1km" not in at_station(fc, [], 17.1, -62.52)
    assert at_station({"ecmwf_ifs025": other}, fields, 17.1, -62.52) == {"ecmwf_ifs025": other}
    assert peak_at_point(fields, 18.0, -62.6).empty


def test_station_peak_series_scores_through_score_window():
    from nevis_forecast.verify.report import at_station

    cyc = T0.to_pydatetime() - timedelta(hours=12)
    rain = np.zeros((24 * 6, 21, 21), "float32")
    rain[1::2, :, 15:] = 1.0                                            # wet every other hour, east only
    fc = at_station({"wrf_1km": pd.DataFrame()}, [_peak_field(cyc, rain)], 17.1, -62.52)
    hr = hourly([0.0, 1.0] * 24 * 5)
    rows = {r.forecast: r for r in score_window(hr, fc, Window(name="next_1h", start_h=0, length_h=1), S)}
    r = rows["wrf-home wrf_1km"]
    assert r.kind == "trial model" and r.s.n > 100 and r.s.csi == pytest.approx(1.0)


def test_a_total_exactly_at_the_threshold_is_not_rain():
    """0.1 mm steps: a running sum turns 0.2 mm into 0.20000000000000018, and
    "more than 0.2 mm" then counted it as rain, depending on what came before."""
    rng = np.random.default_rng(0)
    tenths = rng.choice([0, 0, 0, 1, 1, 2, 3, 7, 14, 52], size=5000)
    hr = hourly(tenths / 10)
    exact = pd.Series(tenths, index=hr["hour_end"]).rolling(3).sum()
    t = window_totals(hr, 0, 3)["observed"].shift(3).dropna()
    past = persistence(hr, 3).dropna()
    fc = pd.DataFrame({"fetched_at": T0, "valid_time": hr["hour_end"], "value": tenths / 10})
    ends = hr["hour_end"].iloc[2:]
    for got in (t, past):
        assert ((got > 0.2) == (exact.reindex(got.index) > 2)).all()
    model = []
    for k in range(0, 200):                       # windows starting k h after one issue time
        model.append(model_window_forecast(fc, pd.DatetimeIndex([T0]), k, 3).iloc[0] > 0.2)
    assert model == list(exact.reindex(ends).to_numpy()[:200] > 2)
