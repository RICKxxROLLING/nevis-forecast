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
    return DemoDatabase(S.forecast_models(), days=10)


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
    # The page names the scored gauge by its public ID, never an empty "()".
    st = s["rain_source"]["station"]
    assert st["name"] == S.scoring_point() and st["url"].endswith(st["name"])
    # The rain shown comes from the house Tempest while scoring stays at the station.
    assert s["observed_source"] == {"key": "rain_rate", "at_house": True}
    # The Tempest and cistern volume are configured, so it waits for storms, not sensors.
    assert s["catchment"]["available"] is False and "Tempest" not in s["catchment"]["reason"]
    assert 0 <= s["coverage"]["14d"] <= 1


def test_forecast_shape(client):
    f = client.get("/api/forecast?hours=48").json()
    assert len(f["hours"]) == 48
    ops = [m["model"] for m in f["models"] if not m["trial"]]
    assert ops == S.forecast_models()  # config order, so colors stay fixed
    # Our own 1 km model (Nevis) comes last, marked as a trial, outside the median.
    assert [m["model"] for m in f["models"] if m["trial"]] == ["wrf_1km"]
    assert all(m["age_min"] is not None for m in f["models"])
    assert "uncorrected" in f["label"]
    h = next(x for x in f["hours"] if x["median"] is not None)
    assert h["min"] <= h["median"] <= h["max"]
    for x in f["hours"]:
        ops_vals = [v for k, v in x["by_model"].items() if k != "wrf_1km" and v is not None]
        if ops_vals:
            assert x["max"] == max(ops_vals) and x["min"] == min(ops_vals)


def test_forecast_days_run_midnight_to_midnight(client):
    """Values are stamped with the end of their hour: the 00:00 value belongs to
    the day before. The page's parts of the day rely on the same split."""
    f = client.get("/api/forecast?hours=72").json()
    want = {}
    for x in f["hours"]:
        t0 = pd.Timestamp(x["t"]).tz_convert(S.site.timezone) - pd.Timedelta(hours=1)
        want.setdefault(str(t0.date()), []).append(x["by_model"])
    assert [d["date"] for d in f["days"]] == list(want)
    for d in f["days"]:
        hrs = want[d["date"]]
        assert d["complete_day"] == (len(hrs) == 24)
        for m, total in d["by_model"].items():
            if total is not None:
                assert total == pytest.approx(sum(h[m] for h in hrs), abs=0.2)


def test_recent_never_shows_unobserved_as_dry(client):
    r = client.get("/api/recent?days=7").json()
    incomplete = [x for x in r["hours"] if x["observed"] is None]
    assert incomplete, "demo has an outage"
    assert all(x["observed"] is None for x in incomplete)
    # Each model's own day-ahead value, so the chart can draw a line per model.
    withfc = [x for x in r["hours"] if x["forecast_median"] is not None]
    assert withfc and all(set(x["by_model"]) <= set(r["models_with_history"] + r["trial_models"]) for x in withfc)
    assert any(len(x["by_model"]) > 1 for x in withfc)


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


# -- public view (through Cloudflare) -------------------------------------------------

CF = {"Cf-Connecting-Ip": "203.0.113.9"}


def test_lan_view_is_unchanged(client):
    n = client.get("/api/nowcast").json()
    assert n["points"]["house"]["lat"] == S.site.latitude
    assert client.get("/api/docs").status_code == 200


def test_public_view_rounds_the_house_and_hides_internals(demo_db, tmp_path):
    s = S.model_copy(deep=True)
    s.site.latitude, s.site.longitude = 17.1234567, -62.5876543   # stand-in for the .env position
    status = tmp_path / "status.json"
    status.write_text(json.dumps({"jobs": {"ha_live": {"ok": False, "at": "x",
                                                        "detail": "cannot reach http://10.3.1.134:8123"}}}))
    c = TestClient(create_app(s, demo_db, status_path=status, reports_dir=tmp_path))
    for path in ("/api/nowcast", "/api/satellite"):
        h = c.get(path, headers=CF).json()["points"]["house"]
        assert (h["lat"], h["lon"]) == (17.12, -62.59) and h["approximate"]
    for path in ("/api/summary", "/health", "/api/nowcast", "/api/satellite"):
        body = c.get(path, headers=CF).text
        assert "10.3.1.134" not in body and "1234567" not in body and "isaint9262_precipitation" not in body
    # The gauge's public WU ID stays, so the banner can still name it.
    assert c.get("/api/summary", headers=CF).json()["rain_source"]["station"]["name"] == s.scoring_point()
    assert c.get("/api/docs", headers=CF).status_code == 404
    assert c.get("/openapi.json", headers=CF).status_code == 404
    r = c.get("/", headers=CF)
    assert r.status_code == 200 and r.headers["x-robots-tag"].startswith("noindex")
    # The LAN still sees the error, for diagnosis.
    assert "10.3.1.134" in c.get("/api/summary").text


def test_public_health_keeps_the_status_code(demo_db, tmp_path):
    c = TestClient(create_app(S, demo_db, status_path=tmp_path / "s.json", reports_dir=tmp_path))
    lan, pub = c.get("/health"), c.get("/health", headers=CF)
    assert lan.status_code == pub.status_code
    assert set(pub.json()["checks"]) == set(lan.json()["checks"])


def test_always_public_mode(demo_db, tmp_path):
    s = S.model_copy(deep=True)
    s.web.public = "always"
    c = TestClient(create_app(s, demo_db, status_path=tmp_path / "s.json", reports_dir=tmp_path))
    assert c.get("/api/docs").status_code == 404


# -- run-to-run convergence ------------------------------------------------------------

def test_convergence_shape(client):
    cv = client.get("/api/convergence").json()
    assert [d["date"] for d in cv["days"]] == sorted(d["date"] for d in cv["days"]) and len(cv["days"]) == 3
    d = cv["days"][1]
    assert set(d["models"]) == set(S.forecast_models())
    m = d["models"][S.forecast_models()[0]]
    assert m["runs"] > 24 and m["latest_mm"] is not None and m["change_24h_mm"] is not None
    times = [p["t"] for p in m["points"]]
    assert times == sorted(times)
    # Nothing issued after the target day ended is a forecast for it.
    assert all(t <= d["end"] for t in times)
    assert d["verdict"]["state"] in ("settled", "shifting", "unsettled")


def test_convergence_verdicts():
    from nevis_forecast.web.api import convergence_verdict

    assert convergence_verdict([], [1.0])["state"] == "unknown"
    assert convergence_verdict([0.4, 0.2], [2.0, 2.5])["state"] == "settled"          # within 1 mm
    assert convergence_verdict([2.0], [20.0, 21.0])["state"] == "settled"             # within 25 % of a wet day
    assert convergence_verdict([2.5], [2.0, 3.0])["state"] == "shifting"
    assert convergence_verdict([8.0], [2.0, 3.0])["state"] == "unsettled"


def test_gate_tracker_endpoint(client):
    gt = client.get("/api/gate").json()
    assert {it["name"] for it in gt["progress"]["items"]} >= {"complete days"}
    assert gt["verdict"]["state"] in ("too_early", "leaning_away", "leaning_toward", "closed")   # never "open" without Phase 2
    assert gt["phase2_built"] is False
    assert any(m["model"] == "arome_antilles" for m in gt["models"])


def test_ranking_carries_the_long_record_only_at_nevis(client):
    """The Lab's ranking sets the scored gauge beside years at another; that record is Nevis's alone."""
    from nevis_forecast.verify.gate import long_term

    gt = client.get("/api/gate").json()
    lt = gt["long_term"]
    assert gt["station"] and lt["n"] > 600 and "bounds" not in lt
    assert {m["model"] for m in lt["models"]} == set(S.open_meteo.models)     # same keys as the recent side
    assert lt["models"][0]["level_with_best"]
    assert long_term(33.7, -78.9) is None


def test_day_total_is_blank_for_a_model_missing_hours(demo_db, tmp_path):
    """AROME stops at 48 h: a day it only partly covers must show no total,
    never a partial sum that reads as a drier forecast."""
    class Short(DemoDatabase):
        def run_values(self, run_ids, variables):
            v = super().run_values(run_ids, variables)
            arome = {r["run_id"] for r in self.latest_runs(["arome_antilles"])}
            cut = pd.Timestamp(utcnow()) + pd.Timedelta(hours=30)
            return v[~(v["run_id"].isin(arome) & (pd.to_datetime(v["valid_time"], utc=True) > cut))]

    db = Short(S.forecast_models(), days=10)
    c = TestClient(create_app(S, db, status_path=tmp_path / "status.json", reports_dir=tmp_path))
    f = c.get("/api/forecast?hours=96").json()
    # The last full local day GFS covers (late in the local evening the
    # demo's own horizon blanks the 4th day for every model).
    last = [d for d in f["days"] if d["complete_day"] and d["by_model"]["gfs_seamless"] is not None][-1]
    assert last["by_model"]["arome_antilles"] is None


def test_onekm_page_and_its_endpoints(demo_db, tmp_path):
    s = S.model_copy(deep=True)
    s.storage.data_path = str(tmp_path)
    c = TestClient(create_app(s, demo_db, status_path=tmp_path / "status.json", reports_dir=tmp_path))
    r = c.get("/1km")
    assert r.status_code == 200 and "1 km model check" in r.text and 'href="/"' in r.text
    assert c.get("/api/onekm").json() == {"status": "none"}            # before the first scoring run
    import json as _json
    (tmp_path / "onekm").mkdir()
    (tmp_path / "onekm" / "summary.json").write_text(_json.dumps({"generated_at": "2026-12-01T00:25:00+00:00", "areas": {}}))
    assert c.get("/api/onekm").json()["generated_at"].startswith("2026-12-01")
    assert c.get("/api/onekm/hour", params={"area": "mars", "model": "x", "cycle": "2026-12-01T00:00:00+00:00", "i": 0}
                 ).json() == {"error": "unknown area or model"}
    assert 'href="/1km"' in c.get("/").text


def test_the_page_shows_the_nowcast_home_assistant_gets(demo_db, tmp_path):
    """nowcast.publish = radar: the top tiles use the radar-only run when it ran
    this cycle (stored as "house|radar"), else the satellite one."""
    plain = TestClient(create_app(S, demo_db, status_path=tmp_path / "a.json", reports_dir=tmp_path))
    L = plain.get("/api/nowcast").json()["latest"]
    assert S.nowcast.publish == "radar" and L["published"] == "satellite"

    class WithRadar(DemoDatabase):
        def __init__(self, inner):
            self.__dict__.update(inner.__dict__)
            last = self.nc_runs[-1]["run_id"]
            self.nc_points = list(inner.nc_points) + [
                dict(p, point="house|radar", member_mm=[[0.0] * len(p["valid_end"])] * len(p["member_mm"]))
                for p in inner.nc_points if p["run_id"] == last and p["point"] == "house"]

    c = TestClient(create_app(S, WithRadar(demo_db), status_path=tmp_path / "b.json", reports_dir=tmp_path))
    L = c.get("/api/nowcast").json()["latest"]
    assert L["published"] == "radar"
    assert all(w["prob"] == 0 and w["calibrated"] is False for w in L["windows"]["house"])


def test_forecast_and_lab_are_one_page_file(client):
    """/ is the forecast and /lab the scores and workings: the same file, told apart by data-page."""
    f, lab = client.get("/"), client.get("/lab")
    assert f.status_code == lab.status_code == 200
    assert '<body data-page="forecast"' in f.text and '<body data-page="lab"' in lab.text
    assert 'href="/lab"' in f.text and 'id="rank-card"' in lab.text
