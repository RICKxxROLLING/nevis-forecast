from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from nevis_forecast.obs.series import (
    backfill_window, covered_seconds, dropouts, hourly_rollup, increments, merge_intervals, parse_state, uncovered,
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


def test_stale_intervals_find_a_frozen_station():
    from nevis_forecast.obs.series import stale_intervals
    # Temperature changes every 20 min, then holds 85.0 from 02:00 to 10:00
    # (station offline, HA keeps the last value), then moves again.
    ts = [h(0, 0), h(0, 20), h(0, 40), h(1, 0), h(1, 20), h(1, 40), h(2, 0), h(10, 0), h(10, 20)]
    temp = pd.DataFrame({"ts": pd.to_datetime(ts, utc=True),
                         "value": [80.0, 81, 82, 81, 82, 83, 85, 84, 83]})
    # A second sensor that only repeats its value adds no change times.
    hum = pd.DataFrame({"ts": pd.to_datetime([h(3), h(5)], utc=True), "value": [90.0, 90.0]})
    got = stale_intervals([temp, hum], h(0), h(11), timedelta(hours=2))
    # The humidity frame's first reading (03:00) counts as a sign of life.
    assert got == [(h(3), h(10))]
    # Nothing new since 10:20 and the window ends at 13:00 → still frozen.
    assert stale_intervals([temp], h(0), h(13), timedelta(hours=2))[-1] == (h(10, 20), h(13))
    # A lively station has no stale spells.
    assert stale_intervals([temp.iloc[:7]], h(0), h(2), timedelta(hours=2)) == []


def test_mask_stale_hides_frozen_hours_and_the_catch_up_hour():
    from nevis_forecast.obs.series import mask_stale
    ends = pd.date_range(h(1), h(6), freq="h", tz="UTC")
    hourly = pd.DataFrame({"hour_end": ends, "value": [0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
                           "n_samples": 0, "complete": True})
    out = mask_stale(hourly, [(h(1, 30), h(3, 10))])
    # Hours 01-02, 02-03 frozen; 03-04 holds the catch-up jump: all masked.
    assert out["complete"].tolist() == [True, False, False, False, True, True]
    assert out["value"].iloc[1] is None and out["value"].iloc[3] is None
    assert out["value"].iloc[0] == 0.0


@pytest.mark.parametrize("kind,quantity,unit", [("rate", "rain_rate", "mm/h"), ("daily_total", "rain", "mm"),
                                                ("instant", "temperature", "°C")])
def test_rollup_hours_before_a_sensors_first_reading_are_unobserved(kind, quantity, unit):
    """A sensor added while the service is already running: the source is
    covered throughout, but the new gauge saw nothing before its first reading."""
    from nevis_forecast.config import load_settings
    from nevis_forecast.obs.ingest import Ingestor

    settings = load_settings().model_copy(update={"stations": []})

    class FakeDB:
        def __init__(self, first):
            self.first, self.rows = first, {}

        def series_meta(self, source):
            return pd.DataFrame([{"series_id": 1, "key": "new", "kind": kind, "quantity": quantity, "unit": unit}])

        def coverage_intervals(self, source, start, end):
            return [(h(-5), h(10))]

        def first_observation(self, series_id):
            return self.first

        def load_observations(self, source, key, start, end):
            rows = [] if self.first is None else [(self.first, 0.0, None)]
            return pd.DataFrame(rows, columns=["ts", "value", "state"])

        def upsert_obs_hourly(self, rows):
            self.rows = {r[1]: (r[2], r[5]) for r in rows}
            return len(self.rows)

    db = FakeDB(h(3, 30))
    Ingestor(settings, db, None, "", "").rollup(h(0), h(6))
    for n in range(1, 5):                       # hour 4 holds the first reading, part-way through
        value, complete = db.rows[h(n)]
        assert pd.isna(value) and not complete
    assert db.rows[h(5)] == (0.0, True) and db.rows[h(6)] == (0.0, True)

    db = FakeDB(None)                           # never reported at all
    Ingestor(settings, db, None, "", "").rollup(h(0), h(6))
    assert all(pd.isna(v) and not c for v, c in db.rows.values())

    db = FakeDB(h(-3))                          # an established sensor is untouched
    Ingestor(settings, db, None, "", "").rollup(h(0), h(6))
    assert all(v == (0.0, True) for v in db.rows.values())


def test_a_sensor_without_a_unit_does_not_stop_the_rollup(monkeypatch):
    """The Tempest's lightning count has no unit. Read through pandas it came
    back as NaN and crashed the rollup for every sensor after it."""
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    from nevis_forecast.config import load_settings
    from nevis_forecast.db import Database
    from nevis_forecast.obs.ingest import Ingestor

    cur = MagicMock()
    cur.fetchall.return_value = [
        {"series_id": 1, "key": "lightning_count", "kind": "daily_total", "quantity": "count", "unit": None},
        {"series_id": 2, "key": "gauge", "kind": "daily_total", "quantity": "rain", "unit": "in"},
    ]
    conn = MagicMock()
    conn.cursor.return_value = nullcontext(cur)
    db = Database.__new__(Database)
    done = {}
    monkeypatch.setattr(db, "conn", lambda: nullcontext(conn), raising=False)
    monkeypatch.setattr(db, "coverage_intervals", lambda *a: [(h(-5), h(10))], raising=False)
    monkeypatch.setattr(db, "first_observation", lambda sid: h(-3), raising=False)
    monkeypatch.setattr(db, "load_observations", lambda *a: pd.DataFrame(
        [(h(-3), 0.0, None), (h(0, 30), 1.0, None)], columns=["ts", "value", "state"]), raising=False)
    monkeypatch.setattr(db, "upsert_obs_hourly", lambda rows: done.update({(r[0], r[1]): r[2] for r in rows}) or 1,
                        raising=False)

    assert db.series_meta("x")["unit"].tolist() == [None, "in"]
    Ingestor(load_settings().model_copy(update={"stations": []}), db, None, "", "").rollup(h(0), h(2))
    assert done[("lightning_count", h(1))] == 1.0
    assert done[("gauge", h(1))] == pytest.approx(25.4)


def _frame(rows):
    df = pd.DataFrame(rows, columns=["ts", "value"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df.astype({"value": "float64"})


def test_dropouts_are_the_long_spells_without_a_number():
    obs = _frame([(h(0), 1.0), (h(1), None), (h(1, 2), 1.0),                    # 2 min: a reconnect
                  (h(2), None), (h(2, 1), None), (h(4), 1.0), (h(5), None)])
    assert dropouts(obs, h(0), h(6)) == [(h(2), h(4)), (h(5), h(6))]
    assert dropouts(obs, h(4, 30), h(6)) == [(h(5), h(6))]


class _IngestDB:
    """The parts of the database live ingest writes to."""

    def __init__(self, covered_to):
        self.cov, self.rows, self.fail = [[covered_to - timedelta(days=1), covered_to]], [], False

    def upsert_series(self, *a):
        return 1

    def last_covered_end(self, src):
        return max(c[1] for c in self.cov)

    def add_coverage(self, src, method, start, end):
        self.cov.append([start, end])
        return len(self.cov) - 1

    def extend_coverage(self, i, end):
        self.cov[i][1] = max(self.cov[i][1], end)

    def insert_observations(self, rows):
        if self.fail:
            raise RuntimeError("database restarting")
        self.rows += rows
        return len(rows)


def _ingestor(db, client=None):
    from types import SimpleNamespace as NS

    from nevis_forecast.config import EntitySpec
    from nevis_forecast.obs.ingest import Ingestor

    ha = NS(entities=[EntitySpec(key="r", entity_id="sensor.r", kind="rate", quantity="rain_rate")], source_name="x",
            reset_noise_tolerance={}, backfill_chunk_hours=24, reconnect_backfill_margin_minutes=10)
    return Ingestor(NS(home_assistant=ha, stations=[], pairing={}), db, client, "", "")


def test_a_failed_backfill_is_tried_again_from_the_same_place(monkeypatch):
    import asyncio

    from nevis_forecast.obs import ingest
    from nevis_forecast.obs.ha_client import HATokenError

    last = datetime.now(UTC) - timedelta(hours=5)
    starts = []

    class Client:
        def unit_of(self, eid):
            return "mm/h"

        def history_chunked(self, ids, start, end, chunk):
            starts.append(start)
            if len(starts) == 1:
                raise RuntimeError("Home Assistant is still starting")
            yield start, end, {}

    async def live(url, token, ids, on_connected):
        await on_connected()
        raise HATokenError("end of test")
        yield

    async def no_wait(attempt):
        pass

    monkeypatch.setattr(ingest, "live_states", live)
    monkeypatch.setattr(ingest, "sleep_backoff", no_wait)
    with pytest.raises(HATokenError):
        asyncio.run(_ingestor(_IngestDB(last), Client()).run_live(asyncio.Event()))
    assert starts == [last - timedelta(minutes=10)] * 2


def test_live_rows_survive_a_database_restart():
    import asyncio

    from nevis_forecast.db import ObsRow

    db = _IngestDB(h(0))
    ing = _ingestor(db)
    cov = db.add_coverage("x", "live", h(1), h(1))
    buffer = [ObsRow(1, h(1), 2.0, None)]

    async def go():
        db.fail = True
        task = asyncio.create_task(ing._flush_loop(buffer, cov, 0.01))
        await asyncio.sleep(0.1)
        assert not task.done() and len(buffer) == 1 and db.cov[cov][1] == h(1)     # nothing claimed yet
        db.fail = False
        await asyncio.sleep(0.1)
        task.cancel()

    asyncio.run(go())
    assert len(db.rows) == 1 and not buffer and db.cov[cov][1] > h(1)
