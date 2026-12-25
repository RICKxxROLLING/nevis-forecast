"""The cistern page's contract (HANDOVER-cistern-page.md, 2026-11-13): entity
IDs, availability, the 60 s age timer, catchment rules and the two new
entities."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import pandas as pd

from nevis_forecast.config import load_settings
from nevis_forecast.nowcast.engine import NowcastResult
from nevis_forecast.obs.catchment import analyse_events, estimate, on_intervals
from nevis_forecast.publish.mqtt import MqttPublisher, build_state, discovery_payloads

S = load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.yaml")
NOW = datetime(2027, 3, 1, 12, tzinfo=UTC)

CONTRACT = ["sensor.nevis_rain_prob_1h", "sensor.nevis_rain_prob_2h", "sensor.nevis_rain_prob_3h",
            "sensor.nevis_expected_rain_3h", "sensor.nevis_expected_catch_3h", "sensor.nevis_forecast_rain_24h",
            "sensor.nevis_nowcast_age", "sensor.nevis_catchment_ratio",
            "sensor.nevis_forecast_24h_mode", "sensor.nevis_nowcast_skill"]


def result(frame_age_min=5):
    ve = [NOW + timedelta(minutes=10 * (k + 1)) for k in range(21)]
    m = np.zeros((20, 21), dtype="float32")
    m[:6, :3] = 1.0
    return NowcastResult(issued_at=NOW, frame_time=NOW - timedelta(minutes=frame_age_min), status="ok",
                         method="steps", n_frames=3, step_minutes=10, valid_end=ve, points={"house": m})


def test_every_contract_entity_is_discovered_with_its_id_on_one_device_and_the_lwt():
    d = discovery_payloads(S)
    ids = {c["default_entity_id"]: c for c in d.values()}
    assert set(CONTRACT) <= set(ids)
    assert len({str(c["device"]) for c in d.values()}) == 1
    assert all({"topic": "nevis/status"} in c["availability"] for c in d.values())
    units = {k: ids[k].get("unit_of_measurement") for k in CONTRACT}
    assert units["sensor.nevis_rain_prob_1h"] == "%" and units["sensor.nevis_expected_rain_3h"] == "mm"
    assert units["sensor.nevis_expected_catch_3h"] == "gal" and units["sensor.nevis_catchment_ratio"] == "gal/in"
    assert units["sensor.nevis_nowcast_age"] == "min" and units["sensor.nevis_nowcast_skill"] == "%"


def test_catch_ratio_and_expected_catch_agree_and_stay_in_range():
    p = build_state(result(), S, 1400.0, None, NOW)
    assert p["state"]["catchment_ratio"] == 1400 and p["layers"]["catch"]
    mm = p["state"]["expected_rain_3h"]
    assert p["state"]["expected_catch_3h"] == round(result().window("house", NOW, 3, 0.2)["mean_mm"] / 25.4 * 1400)
    assert mm is not None
    for bad in (150.0, 7000.0):           # a fault: never published, both go unavailable
        q = build_state(result(), S, bad, None, NOW)
        assert q["state"]["catchment_ratio"] is None and q["state"]["expected_catch_3h"] is None and not q["layers"]["catch"]
    none = build_state(result(), S, None, None, NOW)
    assert none["state"]["expected_catch_3h"] is None      # no fallback constant


def test_24h_mode_and_skill():
    p = build_state(result(), S, None, {"median_mm": 3.0, "models": 6}, NOW,
                    skill={"bss": 0.123, "n": 400, "n_wet": 30, "gauge": "rain_today", "days": 30})
    assert p["state"]["forecast_24h_mode"] == "pass_through" and p["state"]["nowcast_skill"] == 12
    assert p["layers"]["skill"]
    q = build_state(result(), S, None, None, NOW)
    assert q["state"]["nowcast_skill"] is None and not q["layers"]["skill"] and not q["layers"]["models"]


class FakeClient:
    def __init__(self):
        self.sent = []

    def publish(self, topic, payload, qos=0, retain=False):
        self.sent.append((topic, payload, retain))


def test_age_ticks_every_minute_from_the_frame_time_and_goes_stale():
    import json

    c = FakeClient()
    pub = MqttPublisher(S, None, extras=lambda: (None, None, None), client=c)
    pub.publish_nowcast(result(frame_age_min=5))
    assert all(r for _, _, r in c.sent)                  # retained
    pub.tick(NOW + timedelta(minutes=10))                # the nowcast loop is stuck
    st = json.loads([p for t, p, _ in c.sent if t == "nevis/state"][-1])
    assert st["nowcast_age"] == 15
    pub.tick(NOW + timedelta(minutes=40))
    st = json.loads([p for t, p, _ in c.sent if t == "nevis/state"][-1])
    avail = [p for t, p, _ in c.sent if t == "nevis/nowcast/availability"][-1]
    assert st["nowcast_age"] == 45 and avail == "offline"


def test_catchment_excludes_small_overflow_and_held_events_and_waits_for_three():
    cfg = S.catchment
    t0 = pd.Timestamp("2027-01-05T10:00Z")
    rain, caught = {}, {}
    # Five storms a day apart: 0.5 in each except one of 0.2 in (too small).
    sizes = [0.5, 0.2, 0.5, 0.5, 0.5]
    for k, inches in enumerate(sizes):
        t = t0 + pd.Timedelta(days=k)
        rain[t] = inches
        caught[t + pd.Timedelta(minutes=30)] = inches * 1500
    r, c = pd.Series(rain), pd.Series(caught)
    flags = {"cistern_overflowing": [(t0 + pd.Timedelta(days=2), t0 + pd.Timedelta(days=2, hours=1))],
             "cistern_level_held": [(t0 + pd.Timedelta(days=3), t0 + pd.Timedelta(days=3, hours=1))]}
    ev = analyse_events(r, c, pd.Series(dtype="float64"), cfg, now=t0 + pd.Timedelta(days=10), flags=flags)
    reasons = [None if pd.isna(x) else x for x in ev["exclude_reason"]]
    assert reasons[0] is None and "below 0.25" in reasons[1]
    assert "cistern_overflowing" in reasons[2] and "cistern_level_held" in reasons[3] and reasons[4] is None
    est = estimate(ev, cfg)
    assert est.rolling_median is None and "needs 3" in est.method      # only 2 valid
    ev2 = analyse_events(r, c, pd.Series(dtype="float64"), cfg, now=t0 + pd.Timedelta(days=10))
    assert estimate(ev2, cfg).rolling_median == 1500                    # 4 valid without the flags


def test_on_intervals_from_ha_states():
    ts = pd.to_datetime(["2027-01-01T00:00Z", "2027-01-01T01:00Z", "2027-01-01T03:00Z", "2027-01-01T05:00Z"])
    iv = on_intervals(pd.DataFrame({"ts": ts, "state": ["off", "on", "off", "on"]}))
    assert iv[0] == (ts[1], ts[2]) and iv[1][0] == ts[3]


def test_rain_entities_have_no_device_class_so_ha_keeps_them_in_mm():
    """With device_class precipitation, HA converts to the unit system
    (inches at Figtree): seen live 2026-11-13. The contract is mm."""
    ids = {c["default_entity_id"]: c for c in discovery_payloads(S).values()}
    for e in ("sensor.nevis_expected_rain_3h", "sensor.nevis_forecast_rain_24h"):
        assert "device_class" not in ids[e] and ids[e]["unit_of_measurement"] == "mm"
        assert ids[e]["suggested_display_precision"] == 1


def test_nowcast_status_entity():
    ids = {c["default_entity_id"]: c for c in discovery_payloads(S).values()}
    assert ids["sensor.nevis_nowcast_status"]["availability"] == [{"topic": "nevis/status"}]
    assert build_state(result(), S, None, None, NOW)["state"]["nowcast_status"] == "running"
    assert build_state(None, S, None, None, NOW)["state"]["nowcast_status"] == "starting"
    stale = result()
    stale.status = "stale"
    assert build_state(stale, S, None, None, NOW)["state"]["nowcast_status"] == "stale"
    import json

    c = FakeClient()
    pub = MqttPublisher(S, None, extras=lambda: (None, None, None), client=c)
    pub.publish_nowcast(result(frame_age_min=5))
    pub.tick(NOW + timedelta(minutes=40))
    assert json.loads([p for t, p, _ in c.sent if t == "nevis/state"][-1])["nowcast_status"] == "stale"


def test_readings_in_inches_are_converted_on_the_way_in():
    from nevis_forecast.units import to_canonical

    assert to_canonical("rain", "in", 0.031496062992126) == pytest.approx(0.8)
    with pytest.raises(Exception):
        to_canonical("rain", None, 1.0)          # an unknown unit is refused, never assumed mm


def hourly(runs: dict[str, float], start, hours: int, missing: dict | None = None) -> pd.DataFrame:
    """mm per hour by run, hour-ending valid times from `start`."""
    rows = []
    for rid, mm in runs.items():
        for k in range(1, hours + 1):
            t = pd.Timestamp(start) + pd.Timedelta(hours=k)
            if missing and rid in missing and k in missing[rid]:
                continue
            rows.append({"run_id": rid, "valid_time": t, "value": mm})
    return pd.DataFrame(rows)


def test_rain_by_local_day_matches_the_day_cards():
    from nevis_forecast.publish.mqtt import daily_rain

    # 12:00 UTC is 08:00 in Nevis (UTC-4): 15 hours of today still to come.
    vals = hourly({"a": 0.1, "b": 0.3, "c": 0.2}, NOW, 72, missing={"c": {30}})
    days = daily_rain(vals, NOW, "America/St_Kitts")
    today, tomorrow = days[0], days[1]
    assert today["date"] == "2027-03-01" and today["rest_of_day"] and today["models"] == 3
    assert today["median_mm"] == pytest.approx(0.2 * 15, abs=0.05)
    # Run c misses an hour of tomorrow: no total for it, not a drier one.
    assert tomorrow["models"] == 2 and tomorrow["min_mm"] == pytest.approx(2.4) and tomorrow["max_mm"] == pytest.approx(7.2)
    assert all(d["models"] for d in days) and len(days) <= 5


def test_today_and_tomorrow_reach_home_assistant():
    days = [{"date": "2027-03-01", "median_mm": 3.0}, {"date": "2027-03-02", "median_mm": 4.4}]
    p = build_state(result(), S, None, None, NOW, days=days)
    assert p["state"]["rain_today"] == 3.0 and p["state"]["rain_tomorrow"] == 4.4 and p["layers"]["days"]
    assert p["attributes"]["daily_rain"] == days
    q = build_state(result(), S, None, None, NOW)
    assert q["state"]["rain_tomorrow"] is None and not q["layers"]["days"]
    ids = {c["default_entity_id"]: c for c in discovery_payloads(S).values()}
    assert ids["sensor.nevis_rain_tomorrow"]["unit_of_measurement"] == "mm"
    assert {"topic": "nevis/days/availability"} in ids["sensor.nevis_rain_tomorrow"]["availability"]
