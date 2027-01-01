"""Auto-calibration: the fit, the gate that keeps it off until there is
verification data at the house gauge, and that its output reaches HA."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from nevis_forecast.config import load_settings
from nevis_forecast.verify import calibrate as cal
from nevis_forecast.web.app import create_app
from nevis_forecast.web.demo import DemoDatabase

S = load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.yaml")


def tempest_settings():
    return S.model_copy(deep=True)          # the shipped config scores the Tempest


def nearby_settings():
    s = S.model_copy(deep=True)
    s.pairing["precipitation"] = "pws4_rain_today"
    return s


def overconfident(n, seed=0):
    """Forecasts say p, but it rains only half as often."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, 0.9, n)
    y = (rng.random(n) < p / 2).astype(float)
    return pd.DataFrame({"t": pd.date_range("2027-02-01", periods=n, freq="h", tz="UTC"), "p": p, "y": y})


def test_platt_fit_recovers_a_known_map():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.98, 20000)
    true = 1 / (1 + np.exp(-(-0.7 + 0.6 * np.log(p / (1 - p)))))
    y = (rng.random(len(p)) < true).astype(float)
    f = cal.fit_platt(p, y)
    assert f["a"] == pytest.approx(-0.7, abs=0.08) and f["b"] == pytest.approx(0.6, abs=0.05)
    assert cal.apply(0.3, None) == 0.3 and cal.apply(None, f) is None


def test_gate_keeps_it_off_at_a_nearby_station_however_much_data():
    df = overconfident(3000)
    r = cal.fit_window(nearby_settings(), df, 1)        # scored gauge is a nearby station
    assert not r["adopted"] and r["params"] is None and r["reason"] == "waiting for verification data"
    assert r["gate"]["items"][0]["have"] == 0


def test_gate_waits_for_enough_cases_and_rain():
    s = tempest_settings()
    r = cal.fit_window(s, overconfident(300), 1)
    assert not r["adopted"] and not r["gate"]["open"]
    assert [i["have"] >= i["need"] for i in r["gate"]["items"]] == [True, False, True]


def test_adopts_only_when_it_beats_the_raw_chances_on_the_newest_cases():
    s = tempest_settings()
    r = cal.fit_window(s, overconfident(1500), 1)
    assert r["adopted"] and r["brier_calibrated"] < r["brier_raw"]
    assert cal.apply(0.6, r["params"]) < 0.45            # pulls the overconfident 60% down
    # Already-reliable chances: the fit cannot help, so it isn't used.
    rng = np.random.default_rng(5)
    p = rng.uniform(0, 0.9, 1500)
    good = pd.DataFrame({"t": range(1500), "p": p, "y": (rng.random(1500) < p).astype(float)})
    r2 = cal.fit_window(s, good, 1)
    assert r2["gate"]["open"] and (not r2["adopted"] or abs(r2["brier_calibrated"] - r2["brier_raw"]) < 0.002)


class CalDB:
    def __init__(self):
        self.rows = []

    def insert_calibration(self, row):
        self.rows.append(row)

    def latest_calibrations(self):
        latest = {}
        for r in self.rows:
            latest[r["window_h"]] = r
        return list(latest.values())


def test_run_records_every_window_and_active_returns_adopted_fits(monkeypatch):
    s = tempest_settings()
    monkeypatch.setattr(cal, "cases", lambda settings, db, h, end: overconfident(1500, seed=h))
    db = CalDB()
    out = cal.run(s, db, datetime(2027, 3, 1, tzinfo=UTC))
    assert set(out) == {"1h", "2h", "3h"} and len(db.rows) == 3
    act = cal.active(db)
    assert set(act) == {1, 2, 3} and all("a" in v and "b" in v for v in act.values())
    # A later fit that fails its check switches that window off again.
    monkeypatch.setattr(cal, "cases", lambda settings, db, h, end: overconfident(100, seed=h))
    cal.run(s, db, datetime(2027, 3, 2, tzinfo=UTC))
    assert cal.active(db) == {}


def test_calibrated_chances_reach_home_assistant():
    from nevis_forecast.nowcast.engine import NowcastResult
    from nevis_forecast.publish.mqtt import build_state

    now = datetime(2027, 3, 1, 12, tzinfo=UTC)
    ve = [now + timedelta(minutes=10 * (k + 1)) for k in range(21)]
    m = np.zeros((20, 21), dtype="float32")
    m[:12, :3] = 1.0                                       # 60% raw chance in the first hour
    res = NowcastResult(issued_at=now, frame_time=now - timedelta(minutes=5), status="ok", method="steps",
                        n_frames=3, step_minutes=10, valid_end=ve, points={"house": m})
    raw = build_state(res, S, None, None, now)["state"]["rain_prob_1h"]
    res.calibration = {1: {"a": -1.0, "b": 1.0}}
    st = build_state(res, S, None, None, now)
    assert raw == 60 and st["state"]["rain_prob_1h"] < raw and "adopted" in st["attributes"]["calibration"]


def test_calibration_endpoint_shows_the_gate_on_the_demo(tmp_path):
    c = TestClient(create_app(S, DemoDatabase(S.forecast_models(), days=10), status_path=tmp_path / "s.json",
                              reports_dir=tmp_path))
    r = c.get("/api/calibration").json()
    assert r["status"] == "waiting" and len(r["gate"]["items"]) == 3 and r["require_key"] == "rain_rate"
