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
        for t in ["mos_model", "calibration_fit", "climate_daily", "climate_index", "nowcast_point", "nowcast_run", "goes_frame", "catchment_estimate", "catchment_event", "variable_pairing", "forecast_value",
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


def test_nowcast_roundtrip_keeps_the_whole_ensemble(db):
    issued = T0 + timedelta(hours=3)
    ve = [issued + timedelta(minutes=10 * (i + 1)) for i in range(21)]
    members = [[round(0.01 * (m + i), 3) for i in range(21)] for m in range(20)]
    run = {"issued_at": issued, "frame_time": issued - timedelta(minutes=9), "status": "ok", "method": "steps",
           "n_frames": 3, "step_minutes": 10, "wet_fraction": 0.1, "motion": {"speed_kmh": 20.0, "from_deg": 80},
           "detail": None, "proxy_version": "ae1998-v1", "engine_version": "nowcast-v1"}
    rid = db.insert_nowcast(run, {"house": (ve, members), "ISAINT9262": (ve, members)})
    assert rid is not None
    assert db.insert_nowcast(run, {"house": (ve, members)}) is None   # same issue time: ignored
    stale = dict(run, issued_at=issued + timedelta(minutes=10), status="stale", method=None)
    db.insert_nowcast(stale, {})
    got = db.nowcast_points("house", issued - timedelta(hours=1), issued + timedelta(hours=1))
    assert len(got) == 1   # the stale run has no ensemble and is not returned
    r = got.iloc[0]
    assert len(r["member_mm"]) == 20 and len(r["member_mm"][0]) == 21
    assert r["member_mm"][3][5] == pytest.approx(0.08)
    assert r["valid_end"][0] == ve[0]
    assert db.latest_nowcast()["status"] == "stale"
    assert len(db.nowcast_history(issued - timedelta(hours=1), issued + timedelta(hours=1))) == 2


def test_goes_frames_record_bandwidth(db):
    row = {"scan_start": T0, "frame_time": T0 + timedelta(minutes=3), "source": "s3:noaa-goes19",
           "object_key": "k.nc", "satellite": "G19", "band": 13, "bytes_read": 1_700_000, "read_seconds": 0.6,
           "valid_fraction": 1.0, "tb_house_k": 299.5, "tb_min_house_k": 297.0, "tb_obs_k": 299.0}
    db.insert_goes_frame(row)
    db.insert_goes_frame(row)   # idempotent
    assert db.known_scans(T0 - timedelta(minutes=1)) == {T0}
    st = db.goes_frame_stats(T0 - timedelta(minutes=1))
    assert st["frames"] == 1 and st["max_bytes"] == 1_700_000


def test_web_login_can_read_but_never_write(db):
    import psycopg
    from psycopg.conninfo import make_conninfo

    db.ensure_readonly_role("nevis_web_test", "pw-test")
    db.ensure_readonly_role("nevis_web_test", "pw-test")   # idempotent
    ro = Database(make_conninfo(DSN, user="nevis_web_test", password="pw-test"))
    assert ro.ping()
    assert ro.latest_nowcast() is None
    with pytest.raises(psycopg.Error):
        ro.insert_goes_frame({"scan_start": T0, "frame_time": T0, "source": "x", "object_key": "k", "satellite": "G19",
                              "band": 13, "bytes_read": 1, "read_seconds": 0.1, "valid_fraction": 1.0})


def test_run_window_totals_counts_only_the_window(db):
    hours = [T0 + timedelta(hours=h) for h in range(1, 49)]
    for k in range(3):
        fetched = T0 - timedelta(hours=6 * (2 - k))
        run = {"provider": "open-meteo", "model": "m1", "latitude": 17.15, "longitude": -62.58,
               "fetched_at": fetched, "model_init_time": None, "grid_latitude": 17.15, "grid_longitude": -62.58,
               "grid_elevation": 10.0, "response_sha256": f"sha{k}", "raw_gz": None}
        db.insert_forecast_run(run, [("precipitation", t, 0.1 * (k + 1)) for t in hours])
    df = db.run_window_totals(["m1"], "precipitation", T0, T0 + timedelta(hours=24), T0 - timedelta(days=1))
    assert len(df) == 3 and (df["hours"] == 24).all()
    assert df["total"].round(6).tolist() == [2.4, 4.8, 7.2]


def test_forecast_values_near_keeps_only_runs_before_the_issue_hour(db):
    def run(fetched, k):
        r = {"provider": "open-meteo", "model": "m2", "latitude": 17.15, "longitude": -62.58, "fetched_at": fetched,
             "model_init_time": None, "grid_latitude": 17.15, "grid_longitude": -62.58, "grid_elevation": 1.0,
             "response_sha256": f"n{k}", "raw_gz": None}
        db.insert_forecast_run(r, [("precipitation", fetched + timedelta(hours=h), 0.1) for h in range(1, 60)])
    for k, hour in enumerate((3, 6, 11, 12, 13, 20)):
        run(T0.replace(hour=hour), k)
    df = db.load_forecast_values_near("m2", "precipitation", T0, T0 + timedelta(days=1), hour_utc=12, lookback_h=7)
    hours = sorted({t.hour for t in df["fetched_at"]})
    assert hours == [6, 11, 12]          # 13 and 20 are after the issue hour; 3 is too early
    assert (df["valid_time"] <= df["fetched_at"] + timedelta(hours=32)).all()


def test_climate_tables_upsert_and_read_back(db):
    from datetime import date

    rows = [(date(1991, 1, 1) + timedelta(days=i), float(i % 7)) for i in range(400)]
    assert db.upsert_climate_daily("era5", rows) == 400
    assert db.upsert_climate_daily("era5", [(date(1991, 1, 1), 9.5)]) == 1      # revision replaces
    s = db.load_climate_daily("era5")
    assert len(s) == 400 and s.iloc[0] == 9.5 and db.climate_last_day("era5") == rows[-1][0]
    db.upsert_climate_index("oni", [("NDJ", 2025, -0.5), ("DJF", 2025, 0.1), ("JFM", 2025, 0.2)])
    o = db.load_climate_index("oni")
    assert list(o["season"]) == ["DJF", "JFM", "NDJ"]                           # in season order


def test_nowcast_keeps_the_satellite_part_and_layers(db):
    ve = [T0 + timedelta(minutes=10 * (k + 1)) for k in range(3)]
    rid = db.insert_nowcast({"issued_at": T0, "frame_time": T0, "status": "dry", "method": "none", "n_frames": 3,
                             "step_minutes": 10, "proxy_version": "p", "engine_version": "e",
                             "layers": {"background": {"status": "ok"}}},
                            {"house": (ve, [[0.0, 0.5, 0.0]], [[0.0, 0.0, 0.0]])})
    assert rid
    df = db.nowcast_points("house", T0, T0)
    assert df.iloc[0]["sat_member_mm"] == [[0.0, 0.0, 0.0]] and df.iloc[0]["member_mm"] == [[0.0, 0.5, 0.0]]
    assert db.latest_nowcast()["layers"]["background"]["status"] == "ok"


def test_calibration_fits_are_recorded_and_the_newest_per_window_wins(db):
    for day, adopted in ((1, True), (2, False)):
        for h in (1, 2):
            db.insert_calibration({"fitted_at": T0 + timedelta(days=day), "window_h": h, "method": "platt-v1",
                                   "adopted": adopted, "n": 600, "n_wet": 50,
                                   "params": {"a": -0.5, "b": 0.8} if adopted else None,
                                   "brier_raw": 0.1, "brier_calibrated": 0.09, "detail": {"reason": "x"}})
    rows = db.latest_calibrations()
    assert len(rows) == 2 and all(r["adopted"] is False for r in rows)


def test_a_second_site_database_is_created_on_first_start():
    import uuid

    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    name = f"site_{uuid.uuid4().hex[:8]}"
    dsn = make_conninfo(**{**conninfo_to_dict(DSN), "dbname": name})
    d = Database(dsn)
    assert d.ensure_database() is True and d.ensure_database() is False
    d.init_schema()
    assert d.ping()


def test_mos_attempts_are_recorded_and_only_promoted_ones_are_active(db):
    db.insert_mos_model({"version": "mos-v1-a", "trained_at": T0, "n_cases": 200, "promoted": True,
                         "path": "/data/mos/a.pkl", "reason": "beats", "metrics": {"holdout": {"n": 60}}})
    db.insert_mos_model({"version": "mos-v1-b", "trained_at": T0 + timedelta(days=7), "n_cases": 207,
                         "promoted": False, "path": None, "reason": "kept", "metrics": {}})
    assert db.active_mos_model()["version"] == "mos-v1-a"
    assert db.latest_mos_attempt()["version"] == "mos-v1-b"


def test_a_sensor_dropout_is_unobserved_not_dry_or_still_raining(db):
    """Home Assistant is up, the sensor is "unavailable" for five hours. A wet
    rate must not go on raining, a daily total must not read as dry, and it
    must not matter where in the outage the rolling window begins."""
    from types import SimpleNamespace as NS

    from nevis_forecast.obs.ingest import Ingestor

    rate = EntitySpec(key="rate", entity_id="sensor.rate", kind="rate", quantity="rain_rate")
    total = EntitySpec(key="total", entity_id="sensor.total", kind="daily_total", quantity="rain")
    a, b = db.upsert_series("ha:test", rate, "mm/h"), db.upsert_series("ha:test", total, "mm")
    db.add_coverage("ha:test", "live", T0 - timedelta(hours=5), T0 + timedelta(hours=50))
    at = lambda m: T0 + timedelta(minutes=m)  # noqa: E731
    db.insert_observations([
        ObsRow(a, at(-60), 0.0, None), ObsRow(a, at(10), 12.0, None), ObsRow(a, at(70), None, "unavailable"),
        ObsRow(a, at(310), 0.0, None),
        ObsRow(b, at(-60), 0.0, None), ObsRow(b, at(10), 2.0, None), ObsRow(b, at(70), None, "unavailable"),
        ObsRow(b, at(310), 9.0, None), ObsRow(b, at(400), 10.0, None)])
    ing = Ingestor(NS(home_assistant=NS(source_name="ha:test", reset_noise_tolerance={}), stations=[]), db, None, "", "")
    for start in (0, 4, 5):
        ing.rollup(T0 + timedelta(hours=start), T0 + timedelta(hours=8))
        for key, wet, after in (("rate", 10.0, 0.0), ("total", 2.0, 1.0)):
            got = {r.hour_end.hour: (r.value, r.complete) for r in db.load_obs_hourly(
                key, T0, T0 + timedelta(hours=8), raw=True).itertuples()}
            assert got[1] == (pytest.approx(wet), True)
            assert all(got[h][1] is False or not got[h][1] for h in range(2, 7)), (key, start, got)
            assert got[7] == (pytest.approx(after), True)

    # A blip across the window's edge: the total still has its baseline.
    db.insert_observations([ObsRow(b, at(539), None, "unavailable"), ObsRow(b, at(541), 13.0, None)])
    ing.rollup(T0 + timedelta(hours=10), T0 + timedelta(hours=11))
    h = db.load_obs_hourly("total", T0 + timedelta(hours=9), T0 + timedelta(hours=10), raw=True)
    assert h["value"].iloc[0] == pytest.approx(3.0) and bool(h["complete"].iloc[0])
