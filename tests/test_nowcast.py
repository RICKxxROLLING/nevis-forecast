"""Nowcast engine, the 10-minute job and its failure modes, the MQTT payloads
and scoring. All offline, on the recorded GOES frames."""

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter

from nevis_forecast.config import NowcastParams, ProxyParams, Window, load_settings
from nevis_forecast.goes.geo import Grid
from nevis_forecast.goes.source import LocalDirSource
from nevis_forecast.nowcast.engine import compute, motion_summary, window_stats
from nevis_forecast.nowcast.job import NowcastJob, points_from
from nevis_forecast.nowcast.proxy import rain_rate
from nevis_forecast.publish.mqtt import build_state, discovery_payloads
from nevis_forecast.verify.baselines import nowcast_window_forecast
from nevis_forecast.verify.report import score_window

FIX = Path(__file__).parent / "fixtures" / "goes"
GRID = Grid(16.3, 18.0, -64.0, -59.5, 0.02)
ALL = (datetime(2026, 1, 1, tzinfo=UTC), datetime(2027, 1, 1, tzinfo=UTC))
S = load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.yaml")
PTS = {"house": (17.15, -62.58), "ISAINT9262": (17.141, -62.566)}


def frames(sub):
    src = LocalDirSource(FIX / sub)
    return [(f.time, f.tb) for f in (src.read(r, GRID) for r in src.list_frames(*ALL))]


@pytest.fixture(scope="module")
def convective():
    return frames("convective")


@pytest.fixture(scope="module")
def clear():
    return frames("clear")


# -- proxy --------------------------------------------------------------------------

def test_proxy_is_zero_when_warm_and_rises_as_tops_cool():
    p = ProxyParams()
    tb = np.array([300, 260, 253.5, 253, 240, 220, 210, 170, np.nan])
    r = rain_rate(tb, p)
    assert (r[:3] == 0).all()
    assert np.all(np.diff(r[3:7]) > 0)       # colder tops, more rain
    assert r[5] == pytest.approx(1.1183e11 * np.exp(-3.6382e-2 * 220 ** 1.2), rel=1e-9)
    assert r[7] == p.cap_mm_h and np.isnan(r[8])


# -- motion -----------------------------------------------------------------------

def test_motion_direction_convention():
    """Cloud moving west and a little north: from the east-southeast."""
    from pysteps import motion

    base = gaussian_filter(np.random.default_rng(0).normal(size=(96, 240)), 4) * 50 + 280
    fr = np.stack([np.roll(np.roll(base, -2 * k, axis=1), -1 * k, axis=0) for k in range(3)])[:, 5:-5, 5:-5]
    V = motion.get_method("vet")(-fr)
    m = motion_summary(V, GRID, 10)
    assert m["east_kmh"] < 0 < m["north_kmh"]
    assert 100 < m["from_deg"] < 125


# -- engine -----------------------------------------------------------------------

def test_convective_frames_give_a_steps_ensemble(convective):
    now = convective[-1][0] + timedelta(minutes=12)
    p = NowcastParams()
    r = compute(convective, GRID, PTS, p, now, seed=1)
    assert r.status == "ok" and r.method == "steps" and r.current
    assert r.points["house"].shape == (p.members, p.horizon_minutes // p.step_minutes)
    assert (r.points["house"] >= 0).all()
    for h in (1, 2, 3):
        w = r.window("house", now, h, 0.2)
        assert 0 <= w["prob"] <= 1
        assert w["p10_mm"] <= w["p90_mm"] and w["mean_mm"] >= 0
    again = compute(convective, GRID, PTS, p, now, seed=1)
    assert np.array_equal(r.points["house"], again.points["house"])  # reproducible


def test_clear_frames_are_dry_and_say_why(clear):
    now = clear[-1][0] + timedelta(minutes=12)
    r = compute(clear, GRID, PTS, NowcastParams(), now)
    assert r.status == "dry" and r.current
    assert "cold enough" in r.detail
    assert r.window("house", now, 3, 0.2)["prob"] == 0


def test_old_frames_are_stale_never_a_current_forecast(convective):
    r = compute(convective, GRID, PTS, NowcastParams(), convective[-1][0] + timedelta(hours=1))
    assert r.status == "stale" and not r.current and r.points == {}


def test_a_gap_in_the_frames_is_insufficient(convective):
    gappy = [convective[0], convective[-1]]
    r = compute(gappy, GRID, PTS, NowcastParams(), convective[-1][0] + timedelta(minutes=12))
    assert r.status == "insufficient" and "consecutive" in r.detail


def test_point_outside_domain_is_an_error(convective):
    with pytest.raises(ValueError, match="outside"):
        compute(convective, GRID, {"far": (25.0, -62.0)}, NowcastParams(), convective[-1][0] + timedelta(minutes=12))


def test_window_stats_sums_steps_and_refuses_uncovered_windows():
    t0 = datetime(2026, 11, 8, 6, 0, tzinfo=UTC)
    ve = [t0 + timedelta(minutes=10 * (i + 1)) for i in range(21)]
    m = np.zeros((4, 21))
    m[:2, :6] = 0.1           # members 0, 1: 0.6 mm in the first hour
    w = window_stats(ve, m, 10, t0, 1, 0.2)
    assert w["prob"] == 0.5 and w["mean_mm"] == pytest.approx(0.3)
    assert window_stats(ve, m, 10, t0 + timedelta(hours=1), 1, 0.2)["prob"] == 0
    assert window_stats(ve, m, 10, t0 + timedelta(hours=3), 1, 0.2) is None   # past the horizon
    assert window_stats(ve, m, 10, t0 - timedelta(hours=1), 1, 0.2) is None   # before the run


# -- verification -----------------------------------------------------------------

def _runs(issues, mm_first_hour):
    rows = []
    for it in issues:
        ve = [it + timedelta(minutes=10 * (i + 1)) for i in range(21)]
        m = np.zeros((5, 21))
        m[:, :6] = mm_first_hour / 6
        rows.append({"issued_at": pd.Timestamp(it), "step_minutes": 10, "valid_end": ve, "member_mm": m.tolist()})
    return pd.DataFrame(rows)


def test_nowcast_scoring_uses_only_runs_issued_before_the_hour():
    t = pd.date_range("2026-11-08 06:00", periods=3, freq="h", tz="UTC")
    runs = _runs([t[0] - pd.Timedelta(minutes=8), t[1] + pd.Timedelta(minutes=2)], 1.0)
    amt, prob = nowcast_window_forecast(runs, t, 0, 1, 0.2)
    assert prob[t[0]] == 1.0
    # Only a run issued after 07:00 exists for the 07:00 issue time: not used.
    assert np.isnan(prob[t[1]])
    # 08:00 would need a run within 30 min before it; the 07:02 run is too old.
    assert np.isnan(prob[t[2]])


def test_nowcast_row_appears_only_in_short_windows():
    hrs = pd.date_range("2026-11-01 01:00", periods=24 * 6, freq="h", tz="UTC")
    rng = np.random.default_rng(2)
    hourly = pd.DataFrame({"hour_end": hrs, "value": np.where(rng.random(len(hrs)) < 0.2, 1.0, 0.0), "complete": True})
    runs = _runs([t - pd.Timedelta(minutes=5) for t in hrs], 0.5)
    short = score_window(hourly, {}, Window(name="next_1h", start_h=0, length_h=1), S, runs)
    long_ = score_window(hourly, {}, Window(name="day1_24h", start_h=0, length_h=24), S, runs)
    assert any(r.kind == "nowcast" for r in short)
    assert not any(r.kind == "nowcast" for r in long_)
    nc = next(r for r in short if r.kind == "nowcast")
    assert nc.s.n > 50 and nc.persistence_csi is not None


# -- the job and its failure modes -----------------------------------------------------

class FakeDB:
    def __init__(self):
        self.frames, self.runs = {}, []

    def known_scans(self, since, band=None):
        return {k for k, r in self.frames.items() if k >= since and (band is None or r["band"] == band)}

    def insert_goes_frame(self, row):
        self.frames.setdefault(row["scan_start"], row)

    def insert_nowcast(self, run, points):
        self.runs.append((run, points))
        return len(self.runs)


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def _job(tmp_path, sub, clock, publisher=None, source=None):
    s = S.model_copy(deep=True)
    s.goes.tiles_dir = str(tmp_path / "goes")
    s.goes.catchup_minutes = 120
    return NowcastJob(s, FakeDB(), source=source or LocalDirSource(FIX / sub), publisher=publisher, clock=clock)


def test_job_ingests_once_and_records_bandwidth(tmp_path, convective):
    clock = Clock(convective[-1][0] + timedelta(minutes=12))
    job = _job(tmp_path, "convective", clock)
    out = job.run_once()
    assert out["status"] == "ok" and out["ingest"]["stored"] == 7
    row = next(iter(job.db.frames.values()))
    assert row["bytes_read"] > 0 and row["tb_house_k"] > 150 and row["tb_obs_k"] is None  # scored at the house
    run, pts = job.db.runs[-1]
    assert run["status"] == "ok" and set(pts) == set(points_from(S))
    assert (tmp_path / "goes" / "motion_latest.npz").exists()
    assert job.run_once()["ingest"]["new"] == 0   # idempotent


def test_s3_outage_ends_in_a_stored_stale_run_not_a_crash(tmp_path, convective):
    class Down:
        name = "s3:down"

        def list_frames(self, a, b):
            raise OSError("connection refused")

    clock = Clock(convective[-1][0] + timedelta(minutes=12))
    job = _job(tmp_path, "convective", clock)
    job.run_once()                      # frames on disk
    job.source = Down()
    clock.t += timedelta(hours=2)       # outage drags on
    out = job.run_once()
    assert "connection refused" in out["ingest"]["error"]
    assert out["status"] == "stale"
    assert job.db.runs[-1][0]["status"] == "stale"


def test_publish_failure_does_not_stop_the_cycle(tmp_path, clear):
    class Broken:
        def publish_nowcast(self, res):
            raise ConnectionError("broker gone")

    job = _job(tmp_path, "clear", Clock(clear[-1][0] + timedelta(minutes=12)), publisher=Broken())
    assert job.run_once()["status"] == "dry"


# -- MQTT payloads --------------------------------------------------------------------

def test_stale_nowcast_takes_entities_unavailable(convective):
    res = compute(convective, GRID, PTS, NowcastParams(), convective[-1][0] + timedelta(hours=1))
    p = build_state(res, S, None, None, now=convective[-1][0] + timedelta(hours=1))
    assert p["layers"] == {"nowcast": False, "catch": False, "models": False, "skill": False, "days": False}
    assert p["state"]["rain_prob_1h"] is None
    assert p["state"]["nowcast_age"] >= 60


def test_current_nowcast_publishes_probabilities_and_labels_the_proxy(convective):
    now = convective[-1][0] + timedelta(minutes=12)
    res = compute(convective, GRID, PTS, NowcastParams(), now, seed=1)
    p = build_state(res, S, 1373.0, {"median_mm": 3.2, "models": 5}, now=now)
    assert p["layers"]["nowcast"] and p["layers"]["catch"]
    assert 0 <= p["state"]["rain_prob_1h"] <= 100
    assert p["state"]["rain_imminent"] in ("ON", "OFF")
    assert "expected_catch_3h" in p["state"]
    assert "PROXY" in p["attributes"]["source"] and "NOT corrected" in p["attributes"]["forecast_rain_24h"]


def test_state_always_carries_every_field_the_templates_read():
    """A key missing from the JSON makes HA log a warning per message."""
    import re

    from nevis_forecast.publish.mqtt import soon_state

    sent = {"nevis/state": build_state(None, S, None, None)["state"], "nevis/soon/state": soon_state(None)["state"]}
    for cfg in discovery_payloads(S).values():
        field = re.search(r"value_json\.(\w+)", cfg["value_template"])[1]
        assert field in sent[cfg["state_topic"]], field


def test_discovery_layers_availability():
    d = discovery_payloads(S)
    catch = d["homeassistant/sensor/nevis/expected_catch_3h/config"]
    topics = [a["topic"] for a in catch["availability"]]
    assert topics == ["nevis/status", "nevis/nowcast/availability", "nevis/catch/availability"]
    assert catch["availability_mode"] == "all"
    assert catch["default_entity_id"] == "sensor.nevis_expected_catch_3h"
    age = d["homeassistant/sensor/nevis/nowcast_age/config"]
    assert [a["topic"] for a in age["availability"]] == ["nevis/status"]
    assert d["homeassistant/binary_sensor/nevis/rain_imminent/config"]["payload_on"] == "ON"


@pytest.mark.skipif(not os.environ.get("NEVIS_TEST_MQTT"), reason="NEVIS_TEST_MQTT (host:port of a broker) not set")
def test_mqtt_against_a_real_broker(clear):
    """CI runs this against eclipse-mosquitto. Retained state and the
    last-will must both reach a subscriber."""
    import threading

    import paho.mqtt.client as mqtt

    from nevis_forecast.config import Secrets
    from nevis_forecast.publish.mqtt import MqttPublisher

    host, port = os.environ["NEVIS_TEST_MQTT"].split(":")
    s = S.model_copy(deep=True)
    s.mqtt.base_topic = f"nevis_test_{os.getpid()}"
    sec = Secrets(mqtt_host=host, mqtt_port=int(port))
    pub = MqttPublisher(s, sec)
    # The publisher measures age against the real clock, so move the recorded
    # frames to the present; an old run would (rightly) be withheld.
    from nevis_forecast.timeutil import utcnow

    now = utcnow()
    shift = now - timedelta(minutes=12) - clear[-1][0]
    res = compute([(t + shift, tb) for t, tb in clear], GRID, PTS, NowcastParams(), now)
    assert res.status == "dry"
    import time

    for _ in range(50):
        if pub.c.is_connected():
            break
        time.sleep(0.1)
    pub.publish_nowcast(res)
    time.sleep(0.5)

    got, done = {}, threading.Event()
    sub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    want = {f"{s.mqtt.base_topic}/{t}" for t in ("status", "state", "attributes", "nowcast/availability")}
    sub.on_message = lambda c, u, m: (got.__setitem__(m.topic, m.payload.decode()),
                                     done.set() if want <= set(got) else None)
    sub.connect(host, int(port))
    sub.subscribe(f"{s.mqtt.base_topic}/#")
    sub.loop_start()
    assert done.wait(10), f"missing retained topics: {want - set(got)}"
    assert got[f"{s.mqtt.base_topic}/status"] == "online"
    assert json.loads(got[f"{s.mqtt.base_topic}/state"])["rain_prob_1h"] == 0   # clear sky: dry
    assert got[f"{s.mqtt.base_topic}/nowcast/availability"] == "online"
    pub.close()
    time.sleep(0.5)
    assert got[f"{s.mqtt.base_topic}/status"] == "offline"
    sub.loop_stop()


def test_ha_shows_sensible_decimals():
    d = discovery_payloads(S)
    assert d["homeassistant/sensor/nevis/forecast_rain_24h/config"]["suggested_display_precision"] == 1
    assert d["homeassistant/sensor/nevis/rain_prob_1h/config"]["suggested_display_precision"] == 0
    assert "suggested_display_precision" not in d["homeassistant/binary_sensor/nevis/rain_imminent/config"]
