import json
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from nevis_forecast.config import load_settings
from nevis_forecast.timeutil import utcnow
from nevis_forecast.web.app import create_app
from nevis_forecast.web.demo import DemoDatabase

S = load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.yaml")


@pytest.fixture(scope="module")
def demo_db():
    return DemoDatabase(S.open_meteo.models, days=10)


@pytest.fixture
def client(demo_db, tmp_path):
    (tmp_path / "verify_20261109_0600.html").write_text("<p>r</p>")
    (tmp_path / "secret.txt").write_text("no")
    return TestClient(create_app(S, demo_db, status_path=tmp_path / "status.json", reports_dir=tmp_path))


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Nevis forecast" in r.text


def test_health_ok_with_fresh_data(client):
    r = client.get("/health")
    body = r.json()
    assert r.status_code == 200, body
    assert body["ok"] and set(body["checks"]) == {"database", "forecasts", "ha_ingest", "nowcast"}


def test_health_503_when_forecasts_stale(demo_db, tmp_path):
    class Stale(DemoDatabase):
        def __init__(self, inner):
            self.__dict__.update(inner.__dict__)

        def latest_runs(self, models):
            return [dict(r, fetched_at=r["fetched_at"] - pd.Timedelta(hours=5)) for r in super().latest_runs(models)]

    c = TestClient(create_app(S, Stale(demo_db), status_path=tmp_path / "s.json", reports_dir=tmp_path))
    r = c.get("/health")
    assert r.status_code == 503
    assert r.json()["checks"]["forecasts"]["ok"] is False


def test_health_503_and_reason_when_ha_down(demo_db, tmp_path):
    class Down(DemoDatabase):
        def __init__(self, inner):
            self.__dict__.update(inner.__dict__)

        def last_covered_end(self, source):
            return utcnow() - timedelta(hours=2)

    status = tmp_path / "status.json"
    status.write_text(json.dumps({"jobs": {"ha_live": {"ok": False, "detail": "HTTP 401"}}}))
    c = TestClient(create_app(S, Down(demo_db), status_path=status, reports_dir=tmp_path))
    r = c.get("/health")
    assert r.status_code == 503
    assert r.json()["checks"]["ha_ingest"]["last_error"] == "HTTP 401"


def test_summary_labels_interim_station(client):
    s = client.get("/api/summary").json()
    assert s["rain_source"]["interim_station"] is True
    assert s["catchment"]["available"] is False and "Tempest" in s["catchment"]["reason"]
    assert 0 <= s["coverage"]["14d"] <= 1


def test_forecast_shape(client):
    f = client.get("/api/forecast?hours=48").json()
    assert len(f["hours"]) == 48
    assert [m["model"] for m in f["models"]] == S.open_meteo.models  # config order, so colors stay fixed
    assert all(m["age_min"] is not None for m in f["models"])
    assert "uncorrected" in f["label"]
    h = next(x for x in f["hours"] if x["median"] is not None)
    assert h["min"] <= h["median"] <= h["max"]


def test_recent_never_shows_unobserved_as_dry(client):
    r = client.get("/api/recent?days=7").json()
    incomplete = [x for x in r["hours"] if x["observed"] is None]
    assert incomplete, "demo has an outage"
    assert all(x["observed"] is None for x in incomplete)


def test_scores_include_baselines_and_are_cached(client):
    s1 = client.get("/api/scores").json()
    names = [r["forecast"] for r in s1["windows"][0]["rows"]]
    assert names[:2] == ["persistence", "climatology"]
    assert any(n.startswith("open-meteo") for n in names)
    assert client.get("/api/scores").json()["generated_at"] == s1["generated_at"]


def test_reports_listing_is_restricted(client):
    assert [r["name"] for r in client.get("/api/reports").json()] == ["verify_20261109_0600.html"]
    assert client.get("/reports/verify_20261109_0600.html").status_code == 200
    assert client.get("/reports/secret.txt").status_code == 404
    assert client.get("/reports/..%2Fstatus.json").status_code == 404
