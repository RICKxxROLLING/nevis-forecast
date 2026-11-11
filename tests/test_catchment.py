from pathlib import Path

import pandas as pd
import pytest

from nevis_forecast.config import load_settings
from nevis_forecast.obs.catchment import analyse_events, estimate, segment_events

S = load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.yaml").catchment
T0 = pd.Timestamp("2026-10-01", tz="UTC")


def at(hours):
    return T0 + pd.Timedelta(hours=hours)


def storm(start_h, inches, gal_per_in=1200, loss=40, n=4):
    rain = pd.Series([inches / n] * n, index=[at(start_h + i * 0.25) for i in range(n)])
    caught = pd.Series([max(0, inches * gal_per_in - loss)], index=[at(start_h + 1.5)])
    return rain, caught


def test_segmentation():
    r1, _ = storm(0, 0.5)
    r2, _ = storm(2, 0.5)     # within 3 h dry gap → same event
    r3, _ = storm(10, 0.5)    # new event
    assert len(segment_events(pd.concat([r1, r2, r3]), 3)) == 2


def test_ratio_recovers_truth_and_flags_overflow():
    rains, catches = [], []
    for i, inch in enumerate([0.3, 0.6, 1.0, 1.4, 0.8, 2.0]):
        r, c = storm(i * 24, inch)
        rains.append(r)
        catches.append(c)
    small, small_c = storm(200, 0.05)
    rains.append(small)
    catches.append(small_c)
    rain, caught = pd.concat(rains), pd.concat(catches)
    volume = pd.Series([5000.0, 12200.0], index=[at(0), at(5 * 24 + 1)])  # full during 6th storm
    ev = analyse_events(rain, caught, volume, S, now=at(1000))
    assert len(ev) == 7
    assert ev["exclude_reason"].str.contains("near full").sum() == 1
    assert ev["exclude_reason"].str.contains("below").sum() == 1
    est = estimate(ev, S)
    assert est.n_events == 5
    assert est.slope == pytest.approx(1200, rel=1e-6)
    assert est.intercept == pytest.approx(-40, rel=1e-6)


def test_open_window_excluded():
    r, c = storm(0, 1.0)
    ev = analyse_events(r, c, pd.Series(dtype=float), S, now=at(1))
    assert ev["excluded"].all()
    assert estimate(ev, S).rolling_median is None
