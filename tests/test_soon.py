"""Rain in the next few minutes: the radar carry, the layers, the alert's
hysteresis, the MQTT entities and the alert record."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from nevis_forecast.config import load_settings
from nevis_forecast.goes.geo import EARTH_KM_PER_DEG, Grid
from nevis_forecast.nowcast import imminent as im
from nevis_forecast.publish.mqtt import discovery_payloads, soon_state

ROOT = Path(__file__).resolve().parents[1]
BEACH = load_settings(ROOT / "config" / "beach" / "settings.yaml")
NEVIS = load_settings(ROOT / "config" / "settings.yaml")
NOW = datetime(2026, 11, 18, 18, 1, tzinfo=UTC)
GRID = Grid(35.5, 37.0, -76.8, -74.8, 0.01)
HOUSE = (36.2, -75.8)


def blob(km_east: float, radius_km: float = 3.0, rate: float = 8.0) -> np.ndarray:
    la, lo = np.meshgrid(GRID.lats, GRID.lons, indexing="ij")
    lon_c = HOUSE[1] + km_east / (EARTH_KM_PER_DEG * np.cos(np.radians(HOUSE[0])))
    dx = (lo - lon_c) * EARTH_KM_PER_DEG * np.cos(np.radians(HOUSE[0]))
    dy = (la - HOUSE[0]) * EARTH_KM_PER_DEG
    return np.where(dx * dx + dy * dy <= radius_km ** 2, rate, 0.0)


def westward(kmh: float) -> tuple[float, float]:
    """Motion toward the west in px/min (east, south)."""
    return (-kmh / 60 / im.pixel_km(GRID, HOUSE[0])[0], 0.0)


def test_radar_rain_close_upwind_is_likely_within_10_min():
    p = BEACH.nowcast.imminent
    a = im.radar_arrivals(blob(5), GRID, NOW, NOW, HOUSE, westward(30), p, np.random.default_rng(1))
    prob, mins = im.summarise(a, 10, 30)
    assert prob >= 0.6 and mins is not None and 2 <= mins <= 10


def test_radar_rain_far_upwind_comes_later_not_within_10_min():
    p = BEACH.nowcast.imminent
    a = im.radar_arrivals(blob(15, radius_km=6), GRID, NOW, NOW, HOUSE, westward(40), p, np.random.default_rng(2))
    prob, mins = im.summarise(a, 10, 30)
    assert prob < 0.3 and mins is not None and 8 <= mins <= 22


def test_radar_rain_downwind_or_dry_never_arrives():
    p = BEACH.nowcast.imminent
    a = im.radar_arrivals(blob(-10), GRID, NOW, NOW, HOUSE, westward(30), p, np.random.default_rng(3))
    assert im.summarise(a, 10, 30) == (0.0, None)
    a = im.radar_arrivals(np.zeros(GRID.shape), GRID, NOW, NOW, HOUSE, westward(30), p, np.random.default_rng(3))
    assert np.isinf(a).all()


def test_frame_age_is_carried_forward():
    """A 6-minute-old frame showing rain 5 km upwind at 30 km/h: it is
    already over the house now (6 min × 30 km/h = 3 km, plus its size)."""
    p = BEACH.nowcast.imminent
    a = im.radar_arrivals(blob(5), GRID, NOW - timedelta(minutes=6), NOW, HOUSE, westward(30), p,
                          np.random.default_rng(4))
    assert np.median(a) <= 2


def test_member_arrivals_from_stepped_forecast():
    ve = [NOW + timedelta(minutes=10 * (i + 1)) for i in range(3)]
    mm = np.array([[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]])
    a = im.member_arrivals(ve, mm, 10, NOW, 0.08, np.random.default_rng(0))
    assert 10 <= a[0] <= 20 and 0 <= a[1] <= 10 and np.isinf(a[2])


class FakeDB:
    def __init__(self, rate_rows=()):
        self.rate = pd.DataFrame(list(rate_rows), columns=["ts", "value", "state"])
        self.rows = []

    def load_observations(self, src, key, start, end):
        if key != "rain_rate" or self.rate.empty:
            return pd.DataFrame(columns=["ts", "value", "state"])
        d = self.rate.copy()
        d["ts"] = pd.to_datetime(d["ts"], utc=True)
        return d[d["ts"] < pd.Timestamp(end)]

    def load_obs_hourly(self, key, start, end):
        return pd.DataFrame(columns=["hour_end", "value", "complete"])

    def series_meta(self, src):
        return pd.DataFrame({"key": ["rain_rate"], "unit": ["mm/h"]})

    def insert_soon(self, row):
        self.rows.append(row)

    def load_soon(self, start, end):
        return pd.DataFrame(self.rows)


class FakeSource:
    name = "fake"

    def __init__(self, field_, t):
        self.f, self.t, self.reads = field_, t, 0

    def list_frames(self, start, end):
        return [SimpleNamespace(scan_start=self.t)] if start <= self.t <= end else []

    def read(self, ref, grid):
        self.reads += 1
        return SimpleNamespace(time=self.t, tb=self.f)


def beach_job(tmp_path, field_, frame_t, db=None):
    s = BEACH.model_copy(deep=True)
    s.site.latitude, s.site.longitude = HOUSE
    s.goes.tiles_dir = str(tmp_path)
    db = db or FakeDB()
    nj = SimpleNamespace(s=s, db=db, grid=GRID, source=FakeSource(field_, frame_t), radar_frames=True, last=None,
                         _station_wind=lambda now: [], _model_values=lambda now: (None, {}),
                         _station_rain=lambda now: [],
                         _units=lambda: (s.home_assistant.source_name, {}, {"rain_rate": "mm/h"}))
    # Tracked motion: 30 km/h toward the west, in px per 10-minute step.
    V = np.zeros((2,) + GRID.shape, dtype="float32")
    V[0] = westward(30)[0] * 10
    np.savez_compressed(tmp_path / "motion_latest.npz", velocity=V, frame_time=np.array(frame_t.isoformat()),
                        step_minutes=np.array(10), reliable=np.array(True))
    return im.SoonJob(nj, clock=lambda: NOW), nj


def test_job_uses_radar_and_reads_each_frame_once(tmp_path):
    job, nj = beach_job(tmp_path, blob(5), NOW - timedelta(minutes=2))
    r1 = job.assess(NOW)
    r2 = job.assess(NOW)
    assert nj.source.reads == 1
    assert r1.status == "ok" and r1.layers["radar"]["motion"] == "tracked radar motion"
    assert r1.prob >= 0.6 and r1.minutes_until is not None and r2.prob >= 0.6


def test_stale_radar_is_left_out(tmp_path):
    job, _ = beach_job(tmp_path, blob(5), NOW - timedelta(minutes=11))
    r = job.assess(NOW)
    # Nothing else to go on at Beach (no stations, no house reading): unavailable, not "no rain".
    assert r.layers["radar"]["status"] == "stale" and r.status == "unavailable" and r.prob is None


def test_house_sensor_raining_now(tmp_path):
    db = FakeDB([(NOW - timedelta(minutes=3), 2.0, "2.0")])
    job, _ = beach_job(tmp_path, np.zeros(GRID.shape), NOW - timedelta(minutes=2), db)
    r = job.assess(NOW)
    assert r.raining_now and r.prob == 1.0 and r.minutes_until == 0
    # An old wet reading means the sensor went quiet, not that it is raining.
    db2 = FakeDB([(NOW - timedelta(minutes=40), 2.0, "2.0")])
    job2, _ = beach_job(tmp_path, np.zeros(GRID.shape), NOW - timedelta(minutes=2), db2)
    assert not job2.assess(NOW).raining_now


def test_alert_hysteresis_and_minimum_on_time(tmp_path):
    job, _ = beach_job(tmp_path, np.zeros(GRID.shape), NOW, FakeDB())
    seq = [(0, 0.3), (2, 0.65), (4, 0.5), (6, 0.3), (18, 0.3), (20, 0.45)]
    states = []
    for m, prob in seq:
        r = im.Soon(NOW + timedelta(minutes=m), "ok", prob=prob)
        job._update_alert(r)
        states.append(r.alert)
    # on at 0.65; stays on at 0.5 (above 0.4); 0.3 before 15 min → still on;
    # 0.3 after 16 min → off; 0.45 is not enough to come back on.
    assert states == [False, True, True, True, False, False]
    r = im.Soon(NOW + timedelta(minutes=22), "unavailable")
    job._update_alert(r)
    assert not r.alert and not job.alert_on


def test_run_once_stores_and_publishes(tmp_path):
    job, nj = beach_job(tmp_path, blob(4), NOW - timedelta(minutes=2))
    sent = []
    job.publisher = SimpleNamespace(publish_soon=lambda r: sent.append(r))
    out = job.run_once()
    assert out["alert"] and sent and nj.db.rows[-1]["alert"] and nj.db.rows[-1]["status"] == "ok"


def test_mqtt_entities_and_state():
    d = discovery_payloads(BEACH)
    cfg = d["homeassistant/binary_sensor/beach/rain_soon/config"] if "homeassistant/binary_sensor/beach/rain_soon/config" in d \
        else next(v for k, v in d.items() if k.endswith("/rain_soon/config"))
    assert cfg["state_topic"].endswith("/soon/state") and cfg["expire_after"] >= 600
    assert any(a["topic"].endswith("/soon/availability") for a in cfg["availability"])
    assert any(k.endswith("/minutes_until_rain/config") for k in d)
    assert any(k.endswith("/rain_soon/config") for k in discovery_payloads(NEVIS))
    r = im.Soon(NOW, "ok", prob=0.2, minutes_until=None, alert=False)
    st = soon_state(r, NOW)
    assert st["state"]["rain_soon"] == "OFF" and st["state"]["minutes_until_rain"] is None
    assert st["state"]["rain_prob_10min"] == 20 and st["layers"] == {"soon": True}
    off = soon_state(im.Soon(NOW, "unavailable"), NOW)
    assert off["layers"] == {"soon": False} and off["state"]["rain_soon"] is None


def test_verify_counts_hits_and_lead_time():
    s = BEACH.model_copy(deep=True)
    rows = []
    for m in range(0, 120, 2):
        t = NOW - timedelta(minutes=120 - m)
        alert = 30 <= m < 50 or 80 <= m < 96               # two alerts
        rows.append({"issued_at": t, "status": "ok", "prob": 0.7 if alert else 0.1, "minutes_until": None,
                     "raining_now": False, "alert": alert})
    rain = [(NOW - timedelta(minutes=120 - 38), 3.0, "3"), (NOW - timedelta(minutes=120 - 45), 0.0, "0"),
            # Before the check existed: not scored.
            (NOW - timedelta(hours=5), 3.0, "3")]

    class DB(FakeDB):
        def load_soon(self, start, end):
            return pd.DataFrame(rows)

    v = im.verify(s, DB(rain), NOW, days=1)
    assert v["alerts"] == 2 and v["alerts_followed_by_rain"] == 1
    assert v["rain_starts"] == 1 and v["rain_starts_warned"] == 1 and v["median_lead_min"] == 8


def test_alerts_the_gauge_could_not_judge_are_not_false_alarms():
    """An alert before the gauge was added, one while it was not reporting,
    and one whose window is still open: none of them is a miss."""
    alerts = (-600, -180, -60, -4)                          # minutes from now
    rows = [{"issued_at": NOW + timedelta(minutes=m + k), "status": "ok", "prob": 0.7, "minutes_until": None,
             "raining_now": False, "alert": k == 0} for m in alerts for k in (0, 2)]
    gone = pd.Timestamp(NOW - timedelta(minutes=180)).ceil("h")

    class DB(FakeDB):
        def load_soon(self, start, end):
            return pd.DataFrame(rows)

        def load_obs_hourly(self, key, start, end):
            return pd.DataFrame({"hour_end": [gone], "value": [None], "complete": [False]})

    v = im.verify(BEACH, DB([(NOW - timedelta(minutes=400), 0.0, "0")]), NOW, days=1)
    assert v["alerts"] == 1 and v["alerts_followed_by_rain"] == 0
    assert im.verify(BEACH, DB(), NOW, days=1)["alerts"] == 0        # no gauge at all


def nevis_job(tmp_path, full_mm, sat_mm, raining_stations=()):
    s = NEVIS.model_copy(deep=True)
    s.site.latitude, s.site.longitude = 17.15, -62.6
    s.goes.tiles_dir = str(tmp_path)
    ve = [NOW + timedelta(minutes=10 * (i + 1) - 5) for i in range(3)]
    last = SimpleNamespace(current=True, issued_at=NOW - timedelta(minutes=5), frame_time=NOW - timedelta(minutes=15),
                           step_minutes=10, valid_end=ve, layers={},
                           points={"house": np.array(full_mm, dtype=float)},
                           sat_points={"house": np.array(sat_mm, dtype=float)})
    nj = SimpleNamespace(s=s, db=FakeDB(), grid=GRID, source=None, radar_frames=False, last=last,
                         _station_wind=lambda now: [], _model_values=lambda now: (None, {}),
                         _station_rain=lambda now: list(raining_stations),
                         _units=lambda: (s.home_assistant.source_name, {}, {}))
    return im.SoonJob(nj, clock=lambda: NOW)


def test_model_background_alone_does_not_ring_at_nevis(tmp_path):
    """A showery-hour background with dry cloud tops and dry stations: no
    alert (this rang 31 times in 5 days for 2 rains)."""
    wet = [[0.3, 0.3, 0.3]] * 7 + [[0, 0, 0]] * 3
    dry = [[0, 0, 0]] * 10
    r = nevis_job(tmp_path, wet, dry).assess(NOW)
    sat = r.layers["satellite"]
    assert sat["with_model"] >= 0.6 and sat["model_counted"] is False and r.prob < 0.6


def test_model_background_counts_with_cloud_top_evidence(tmp_path):
    wet = [[0.3, 0.3, 0.3]] * 7 + [[0, 0, 0]] * 3
    some = [[0.3, 0, 0]] * 2 + [[0, 0, 0]] * 8
    r = nevis_job(tmp_path, wet, some).assess(NOW)
    assert r.layers["satellite"]["model_counted"] is True and r.prob >= 0.6


def test_model_gate_can_be_turned_off(tmp_path):
    wet = [[0.3, 0.3, 0.3]] * 7 + [[0, 0, 0]] * 3
    job = nevis_job(tmp_path, wet, [[0, 0, 0]] * 10)
    job.p = job.p.model_copy(update={"model_needs_evidence": False})
    assert job.assess(NOW).prob >= 0.6


def test_the_alert_record_reaches_home_assistant():
    from nevis_forecast.publish.mqtt import soon_skill

    assert soon_skill(None).startswith("unverified")
    rec = {"days": 30, "alerts": 86, "alerts_followed_by_rain": 17, "rain_starts": 45,
           "rain_starts_warned": 20, "median_lead_min": 6.5}
    assert soon_skill(rec) == ("last 30 days: 17 of 86 alerts followed by rain; "
                               "20 of 45 rain starts warned, typically 6 min ahead")
    r = im.Soon(NOW, "ok", prob=0.1, alert=False, record=rec)
    assert soon_state(r, NOW)["attributes"]["skill"].startswith("last 30 days: 17 of 86")


def test_rain_shift_finds_how_far_the_rain_moved():
    km = im.pixel_km(GRID, HOUSE[0])[0]
    dx, dy = im.rain_shift(blob(10), blob(4))
    assert abs(dx - (-6 / km)) <= 1 and dy == 0


class FakeMfArchive:
    def __init__(self, frames):
        self.frames, self.reads = frames, 0

    def available(self, start, end):
        return {t: str(t) for t in self.frames if start <= t <= end}

    def _read(self, path):
        self.reads += 1
        return next(f for t, f in self.frames.items() if str(t) == path)


def test_nevis_gets_a_meteo_france_radar_layer(tmp_path):
    """A shower whose edge is 3 km upwind, moved 9 km west in 20 min (27 km/h):
    likely within 10 min. (Big enough to track: 0.3 % of the grid wet.)"""
    t = NOW - timedelta(minutes=3)
    job = nevis_job(tmp_path, [[0, 0, 0]] * 10, [[0, 0, 0]] * 10)
    job.s.site.latitude, job.s.site.longitude = HOUSE
    job.house = HOUSE
    job.nj.mf_archive = FakeMfArchive({t - timedelta(minutes=20): blob(18, 6), t: blob(9, 6)})
    r = job.assess(NOW)
    rad = r.layers["radar"]
    assert rad["status"] == "ok" and rad["motion"] == "tracked radar motion" and rad["prob"] >= 0.6
    assert r.prob >= 0.6 and r.minutes_until is not None
    job.p = job.p.model_copy(update={"mf_radar_layer": False})
    assert "radar" not in job.assess(NOW).layers


def test_current_radar_decides_and_the_other_layers_are_only_shown(tmp_path):
    """Dry radar while the satellite layer says rain: no alert. Without the
    radar the satellite layer counts again."""
    t = NOW - timedelta(minutes=3)
    wet = [[0.3, 0.3, 0.3]] * 9 + [[0, 0, 0]]
    job = nevis_job(tmp_path, wet, wet)
    job.house = HOUSE
    job.nj.mf_archive = FakeMfArchive({t - timedelta(minutes=20): np.zeros(GRID.shape), t: np.zeros(GRID.shape)})
    r = job.assess(NOW)
    job._update_alert(r)
    assert r.layers["satellite"]["prob"] >= 0.6 and r.layers["satellite"]["counted"] is False
    assert r.layers["radar"]["decides"] and r.prob == 0 and not r.alert
    # The radar's own threshold: on at 0.5, off below 0.3.
    r.prob = 0.5
    job._update_alert(r)
    assert r.alert
    # Rain at the house still rings, whatever the radar says.
    job.alert_on = False
    job._raining_now = lambda now: (True, "rain_rate")
    r = job.assess(NOW)
    job._update_alert(r)
    assert r.raining_now and r.alert and r.reason == "raining now"
    job._raining_now = lambda now: (None, None)
    job.nj.mf_archive = FakeMfArchive({})
    r = job.assess(NOW)
    assert "counted" not in r.layers["satellite"] and r.prob >= 0.6 and r.alert_at == 0.6


def test_stale_meteo_france_frame_is_left_out(tmp_path):
    job = nevis_job(tmp_path, [[0, 0, 0]] * 10, [[0, 0, 0]] * 10)
    job.nj.mf_archive = FakeMfArchive({NOW - timedelta(minutes=11): blob(4)})
    assert job.assess(NOW).layers["radar"]["status"] == "stale"


def test_dry_radar_at_nevis_moves_with_the_wind_not_the_cloud_tops(tmp_path):
    """Too little rain to track: the saved motion field is how the satellite's
    high clouds move (here to the east), not the showers in the trades."""
    t = NOW - timedelta(minutes=3)
    job = nevis_job(tmp_path, [[0, 0, 0]] * 10, [[0, 0, 0]] * 10)
    job.house = HOUSE
    v = np.zeros((2, *GRID.shape))
    v[0] = 5.0
    np.savez_compressed(tmp_path / "motion_latest.npz", velocity=v, frame_time=np.array(t.isoformat()),
                        step_minutes=np.array(10), reliable=np.array(True))
    job.nj._station_wind = lambda now: [(20.0, 90.0)]
    job.nj.mf_archive = FakeMfArchive({})
    (east, _), how = job._mf_motion(t, np.zeros(GRID.shape), NOW)
    assert how == "station wind" and east < 0
    job.nj.radar_frames = True                       # Beach: the field is tracked from the radar itself
    (east, _), how = job._motion(NOW)
    assert how == "tracked radar motion" and east > 0
