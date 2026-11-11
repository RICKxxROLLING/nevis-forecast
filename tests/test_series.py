from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from nevis_forecast.obs.series import (
    backfill_window, covered_seconds, hourly_rollup, increments, merge_intervals, parse_state, uncovered,
)

T0 = datetime(2026, 11, 1, tzinfo=UTC)


def h(n, m=0):
    return T0 + timedelta(hours=n, minutes=m)


def test_parse_state():
    assert parse_state("1.5") == (1.5, None)
    assert parse_state("unavailable") == (None, "unavailable")
    assert parse_state("nan") == (None, "nan")
    assert parse_state(None) == (None, "none")


def test_increments_reset_and_noise():
    v = pd.Series([0.0, 1.0, 3.0, 2.9, 3.0, 4.0, 0.5, 1.0, np.nan, 2.0])
    inc = increments(v, noise_tolerance=0.2)
    # 0→1 (+1), →3 (+2), 2.9 noise (0), back to 3 (0, not double-counted),
    # →4 (+1), reset to 0.5 (+0.5), →1 (+0.5), NaN (0), →2 (+1)
    assert inc.tolist() == [0, 1, 2, 0, 0, 1, 0.5, 0.5, 0, 1]
    assert inc.sum() == pytest.approx(6.0)


def test_coverage_helpers():
    iv = [(h(0), h(2)), (h(1), h(3)), (h(5), h(6))]
    assert merge_intervals(iv) == [(h(0), h(3)), (h(5), h(6))]
    assert covered_seconds(iv, h(0), h(6)) == 4 * 3600
    assert uncovered(iv, h(0), h(6)) == [(h(3), h(5))]


def test_backfill_window_after_outage():
    now = h(10)
    assert backfill_window(h(4), now, timedelta(minutes=10), timedelta(days=10)) == (h(3, 50), now)
    assert backfill_window(None, now, timedelta(minutes=10), timedelta(days=1)) == (now - timedelta(days=1), now)


def test_rollup_daily_total_and_completeness():
    obs = pd.DataFrame({
        "ts": pd.to_datetime([h(0, 0), h(0, 30), h(1, 10), h(1, 50), h(3, 5)], utc=True),
        "value": [0.0, 1.0, 1.5, 4.0, 0.2],   # reset before 03:05
    })
    ends = pd.date_range(h(1), h(4), freq="h", tz="UTC")
    cov = [(h(0), h(2, 30))]
    r = hourly_rollup(obs, "daily_total", ends, cov)
    assert r["value"].tolist()[:2] == [1.0, 3.0]
    assert r["complete"].tolist() == [True, True, False, False]
    # Hour 03-04: not covered at all and the reset increment is 0.2.
    assert r["value"].iloc[3] == pytest.approx(0.2)
    # Hour 02-03: no samples and not covered → unknown, not zero.
    assert r["value"].iloc[2] is None or np.isnan(r["value"].iloc[2])


def test_rollup_instant_time_weighted():
    obs = pd.DataFrame({"ts": pd.to_datetime([h(0, 0), h(0, 45)], utc=True), "value": [10.0, 20.0]})
    r = hourly_rollup(obs, "instant", pd.DatetimeIndex([pd.Timestamp(h(1))]), [(h(0), h(1))])
    assert r["value"].iloc[0] == pytest.approx(12.5)
