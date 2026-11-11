"""Runs against a real TimescaleDB. Skipped unless NEVIS_TEST_DSN is set, e.g.

    docker run -d -p 5433:5432 -e POSTGRES_PASSWORD=t timescale/timescaledb:2.17.2-pg16
    NEVIS_TEST_DSN=postgresql://postgres:t@localhost:5433/postgres pytest tests/test_db_integration.py
"""

import os
from datetime import UTC, datetime, timedelta

import pytest

from nevis_forecast.config import EntitySpec
from nevis_forecast.db import Database, ObsRow

DSN = os.environ.get("NEVIS_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="NEVIS_TEST_DSN not set")
T0 = datetime(2026, 11, 1, tzinfo=UTC)


@pytest.fixture
def db():
    d = Database(DSN)
    with d.conn() as c:
        c.execute("DROP VIEW IF EXISTS forecast_obs_pairs")
        for t in ["catchment_estimate", "catchment_event", "variable_pairing", "forecast_value",
                  "forecast_run", "obs_hourly", "ingest_coverage", "observation", "obs_series"]:
            c.execute(f"DROP TABLE IF EXISTS {t} CASCADE")
        c.commit()
    d.init_schema()
    d.init_schema()  # idempotent
    return d


def test_backfill_insert_is_idempotent(db):
    sid = db.upsert_series("ha:test", EntitySpec(key="rain_today", entity_id="sensor.r", kind="daily_total", quantity="rain"), "mm")
    rows = [ObsRow(sid, T0 + timedelta(minutes=i), float(i), None) for i in range(100)]
    assert db.insert_observations(rows) == 100
    assert db.insert_observations(rows) == 0


def test_pairs_by_lead_in_one_query(db):
    db.sync_pairing({"precipitation": "rain_today"})
    run = dict(provider="open-meteo", model="m", latitude=17.15, longitude=-62.58, fetched_at=T0,
               model_init_time=None, grid_latitude=None, grid_longitude=None, grid_elevation=None,
               response_sha256="x", raw_gz=None)
    vals = [("precipitation", T0 + timedelta(hours=h), 0.5) for h in range(1, 49)]
    assert db.insert_forecast_run(run, vals) is not None
    assert db.insert_forecast_run(run, vals) is None
    db.upsert_obs_hourly([("rain_today", T0 + timedelta(hours=24), 0.7, "mm", 3, True)])
    with db.conn() as c:
        rows = c.execute(
            "SELECT lead_hours, forecast, observed FROM forecast_obs_pairs "
            "WHERE variable = 'precipitation' AND lead_hours BETWEEN 23.5 AND 24.5"
        ).fetchall()
    assert rows == [(24, 0.5, 0.7)]
