"""Warm-shower layers: visible low cloud, the model background and the
station nearcast. Offline, on recorded frames (IR + visible from the same
clear afternoon, 2026-11-11) and synthetic inputs."""

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nevis_forecast.config import Background, Nearcast, Window, load_settings
from nevis_forecast.goes.geo import Grid
from nevis_forecast.goes.landmask import land_mask
from nevis_forecast.goes.source import LocalDirSource
from nevis_forecast.goes.sun import solar_elevation
from nevis_forecast.nowcast import background as bgm
from nevis_forecast.nowcast import lowcloud
from nevis_forecast.nowcast import nearcast as ncm
from nevis_forecast.nowcast.job import NowcastJob, vis_grid_from
from nevis_forecast.publish.mqtt import build_state
from nevis_forecast.verify.report import score_window

FIX = Path(__file__).parent / "fixtures" / "goes"
GRID = Grid(16.3, 18.0, -64.0, -59.5, 0.02)
ALL = (datetime(2026, 1, 1, tzinfo=UTC), datetime(2027, 1, 1, tzinfo=UTC))
S = load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.yaml")
BG, NC = Background(), Nearcast()
HOUSE = (17.15, -62.58)


@pytest.fixture(scope="module")
def ir():
    src = LocalDirSource(FIX / "clear")
    return [(f.time, f.tb) for f in (src.read(r, GRID) for r in src.list_frames(*ALL))]


@pytest.fixture(scope="module")
def vis():
    src = LocalDirSource(FIX / "visible", band=2)
    g = vis_grid_from(S)
    return [(f.time, f.tb) for f in (src.read(r, g) for r in src.list_frames(*ALL))], g


# -- geography and sun --------------------------------------------------------------

def test_land_mask_knows_nevis_from_the_sea():
    g = Grid(17.0, 17.3, -62.8, -62.0, 0.01)
    m = land_mask(g)
    r, c = g.fractional_index(*HOUSE)
    assert m[int(round(r)), int(round(c))]                      # Nevis
    r, c = g.fractional_index(17.1, -62.2)
    assert not m[int(round(r)), int(round(c))]                  # open water to the east
    assert 0.01 < m.mean() < 0.3


def test_solar_elevation():
    noon = solar_elevation(datetime(2026, 11, 11, 16, 15, tzinfo=UTC), *HOUSE)   # ~12:15 AST
    night = solar_elevation(datetime(2026, 11, 12, 4, 0, tzinfo=UTC), *HOUSE)
    assert 50 < noon < 62 and night < -30


# -- low cloud ------------------------------------------------------------------------

def test_visible_frames_read_and_find_little_cloud_on_a_clear_afternoon(ir, vis):
    frames, vg = vis
    assert len(frames) == 3 and all(np.isfinite(r).mean() > 0.99 for _, r in frames)
    t, tb = ir[-1]
    vt, refl = min(frames, key=lambda x: abs((x[0] - t).total_seconds()))
    lc = lowcloud.low_cloud(tb, GRID, t, BG, 253, (vt, refl, vg))
    assert lc.source == "visible" and 0 <= lc.cover < 0.2
    assert np.isnan(lc.field[land_mask(GRID)]).all()            # islands never count as cloud
    assert lowcloud.low_cloud(tb, GRID, t, BG, 253).source == "infrared"


def test_cold_tops_are_not_low_cloud():
    tb = np.full(GRID.shape, 298.0, dtype="float32")
    tb[:, 150:160] = 290.0      # low cumulus band, east of Nevis
    tb[:, 170:175] = 220.0      # a cold top
    f = lowcloud.ir_low_cloud(tb, GRID, BG, 253)
    assert np.nanmax(f[:, 150:160]) == 1 and np.isnan(f[:, 170:175]).all()
    assert np.nanmax(f[:, :100]) == 0


def test_coverage_looks_upwind_along_the_steering():
    f = np.zeros(GRID.shape, dtype="float32")
    r, c = GRID.fractional_index(*HOUSE)
    f[:, int(c) + 20:int(c) + 30] = 1.0        # cloud 40–60 km east
    taus = np.array([0.5, 1.0, 2.0, 3.0])
    east = lowcloud.coverage_along(f, GRID, *HOUSE, -25.0, 0.0, taus, 6)   # trades from the east
    west = lowcloud.coverage_along(f, GRID, *HOUSE, 25.0, 0.0, taus, 6)
    assert east[2] > 0.5 and east[0] < 0.2      # arrives after ~2 h
    assert np.nan_to_num(west).max() < 0.1      # wind from the west: never arrives


# -- model background ---------------------------------------------------------------

def _model_values(t0, chances, amounts, wind=(7.0, 90.0)):
    rows = []
    for rid, (pr, am) in enumerate(zip(chances, amounts), start=1):
        for h in range(5):
            t = t0 + timedelta(hours=h)
            rows.append((rid, t, "precipitation", am))
            if pr is not None:
                rows.append((rid, t, "precipitation_probability", pr))
            rows.append((rid, t, "wind_speed_10m", wind[0]))
            rows.append((rid, t, "wind_direction_10m", wind[1]))
    return pd.DataFrame(rows, columns=["run_id", "valid_time", "variable", "value"])


def test_model_hours_mix_probabilities_and_yes_no_with_a_prior():
    t0 = datetime(2026, 11, 12, 13, tzinfo=UTC)
    v = _model_values(t0, [20, None, None], [0.0, 0.4, 0.0])
    hrs = bgm.model_hours(v, {1: "gfs", 2: "icon", 3: "ukmo"}, BG)
    h = hrs[0]
    assert h.n_models == 3
    assert h.chance == pytest.approx((0.2 + 1 + 0 + BG.prior_hourly) / 4)
    assert h.shower_mm == pytest.approx(0.5)        # floor; the one wet model had 0.4
    dry = bgm.model_hours(_model_values(t0, [0, None], [0.0, 0.0]), {1: "a", 2: "b"}, BG)[0]
    assert 0 < dry.chance < 0.05                     # a dry consensus is still not certainty


def test_model_wind_is_steering_toward_the_west_for_easterly_trades():
    t0 = datetime(2026, 11, 12, 13, tzinfo=UTC)
    e, n = bgm.model_wind(_model_values(t0, [0], [0.0]), t0 - timedelta(minutes=30), 1.4)
    assert e == pytest.approx(-7 * 3.6 * 1.4, rel=1e-3) and abs(n) < 1e-6


def test_multiplier_and_shower_frequency():
    m = bgm.multiplier(np.array([0.0, 0.25, 1.0, np.nan]), BG)
    assert list(m) == [BG.multiplier_min, 1.0, BG.multiplier_max, 1.0]
    now = datetime(2026, 11, 12, 13, 0, tzinfo=UTC)
    ve = [now + timedelta(minutes=10 * (i + 1)) for i in range(18)]   # three whole hours
    hours = [bgm.ModelHour(now + timedelta(hours=h + 1), 0.2, 1.0, 6) for h in range(3)]
    out, diag = bgm.showers(ve, 10, hours, np.ones(18), BG, 4000, np.random.default_rng(1))
    wet1 = (out[:, :6].sum(axis=1) > 0.2).mean()
    assert wet1 == pytest.approx(0.2, abs=0.03) and diag[0]["chance"] == pytest.approx(0.2)
    clear, _ = bgm.showers(ve, 10, hours, np.full(18, BG.multiplier_min), BG, 4000, np.random.default_rng(1))
    assert (clear[:, :6].sum(axis=1) > 0.2).mean() == pytest.approx(0.2 * BG.multiplier_min, abs=0.02)


# -- station nearcast ---------------------------------------------------------------

def test_shower_upwind_reaches_the_house_on_time():
    now = datetime(2026, 11, 12, 15, 0, tzinfo=UTC)
    # 5 km due east of the house, trades from the east at 30 km/h: ~10 min.
    east = (HOUSE[0], HOUSE[1] + 5 / (111.32 * math.cos(math.radians(HOUSE[0]))))
    st = ncm.StationRain("UP", *east, 1.0, now - timedelta(minutes=8), now - timedelta(minutes=1))
    ve = [now + timedelta(minutes=10 * (i + 1)) for i in range(21)]
    out, diag = ncm.showers({"house": HOUSE, "UP": east}, [st], (-30.0, 0.0), ve, 10, now, NC, 400,
                            np.random.default_rng(2))
    h = [d for d in diag if d["point"] == "house"][0]
    assert 8 <= h["minutes_from_now"] <= 10 and h["chance"] == pytest.approx(NC.hit_probability)
    wet = out["house"][:, :3].sum(axis=1) > 0.2
    assert wet.mean() == pytest.approx(NC.hit_probability, abs=0.08)
    assert out["house"][:, 8:].sum() == 0               # long gone after 90 min
    # Same shower, wind from the west: the house is upwind and stays dry.
    out2, _ = ncm.showers({"house": HOUSE}, [st], (30.0, 0.0), ve, 10, now, NC, 400, np.random.default_rng(2))
    assert out2["house"].sum() == 0


def test_shower_off_track_misses():
    now = datetime(2026, 11, 12, 15, 0, tzinfo=UTC)
    north = (HOUSE[0] + 6 / 111.32, HOUSE[1] + 0.03)     # 6 km north: beyond the 3 km track width
    st = ncm.StationRain("N", *north, 1.0, now - timedelta(minutes=5), now)
    ve = [now + timedelta(minutes=10 * (i + 1)) for i in range(21)]
    out, diag = ncm.showers({"house": HOUSE}, [st], (-30.0, 0.0), ve, 10, now, NC, 100, np.random.default_rng(3))
    assert out["house"].sum() == 0 and diag == []


def test_wind_vector_and_angles():
    e, n = ncm.wind_vector([(20.0, 90.0), (20.0, 90.0)], 1.0)
    assert e == pytest.approx(-20) and abs(n) < 1e-9
    assert ncm.wind_vector([(20.0, 90.0), (20.0, 270.0)], 1.0) is None   # cancels: no steering
    assert ncm.angle_between((1, 0), (0, 1)) == pytest.approx(90)


# -- the job ----------------------------------------------------------------------------

class LayerDB:
    """Stands in for the database: frames, nowcasts, model runs, station obs."""

    def __init__(self, now, station_rain=None):
        self.frames, self.runs = {}, []
        self.now = now
        self.station_rain = station_rain or {}

    def known_scans(self, since, band=None):
        return {k for k, r in self.frames.items() if k >= since and (band is None or r["band"] == band)}

    def insert_goes_frame(self, row):
        self.frames.setdefault(row["scan_start"], row)

    def insert_nowcast(self, run, points):
        self.runs.append((run, points))
        return len(self.runs)

    def latest_runs(self, models):
        return [{"run_id": i + 1, "model": m, "fetched_at": self.now - timedelta(minutes=30)}
                for i, m in enumerate(models)]

    def run_values(self, ids, variables):
        t0 = self.now.replace(minute=0, second=0, microsecond=0)
        return _model_values(t0, [30] * len(ids), [0.3] * len(ids))

    def series_meta(self, source):
        return pd.DataFrame({"key": ["pws_rain_today", "pws_wind_speed"], "unit": ["in", "km/h"]})

    def load_observations(self, source, key, start, end):
        if key in self.station_rain:
            return self.station_rain[key]
        return pd.DataFrame(columns=["ts", "value", "state"])


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def _job(tmp_path, db, clock):
    s = S.model_copy(deep=True)
    s.goes.tiles_dir = str(tmp_path / "goes")
    s.goes.catchup_minutes = 120
    s.goes.visible.max_bytes_per_frame = 10_000_000
    return NowcastJob(s, db, source=LocalDirSource(FIX / "clear"), clock=clock,
                      vis_source=LocalDirSource(FIX / "visible", band=2))


def test_job_adds_layers_to_a_dry_satellite_nowcast(tmp_path, ir):
    now = ir[-1][0] + timedelta(minutes=8)                        # ~14:10 AST, sun up
    # ISAINT9262 (NE of the house) gauge rising 0.02 in over the last 8 min.
    ts = pd.to_datetime([now - timedelta(minutes=30), now - timedelta(minutes=8), now - timedelta(minutes=2)], utc=True)
    rain = pd.DataFrame({"ts": ts, "value": [0.10, 0.11, 0.12], "state": [None] * 3})
    db = LayerDB(now, {"pws_rain_today": rain})
    job = _job(tmp_path, db, Clock(now))
    out = job.run_once()
    assert out["status"] == "dry"                                  # no cold tops: satellite says dry
    assert out["ingest"]["visible"]["stored"] >= 2                 # daytime: visible fetched (40 min catch-up)
    assert {r["band"] for r in db.frames.values()} == {2, 13}
    run, pts = db.runs[-1]
    ly = run["layers"]
    assert ly["low_cloud"]["source"] == "visible"
    assert ly["background"]["status"] == "ok" and ly["background"]["n_models"] == len(S.forecast_models())
    assert [r["station"] for r in ly["nearcast"]["raining"]] == ["ISAINT9262"]
    assert ly["steering"]["source"]                                 # model wind (stations have no wind rows)
    ve, member, sat = pts["house"]
    assert np.asarray(sat).sum() == 0 and np.asarray(member).sum() > 0
    res = job.last
    full = res.window("house", now, 3, 0.2)
    alone = res.window("house", now, 3, 0.2, satellite_only=True)
    assert alone["prob"] == 0 and full["prob"] > 0
    state = build_state(res, S, None, None, now)
    assert state["layers"]["nowcast"] and state["attributes"]["rain_prob_1h_satellite_only"] == 0
    assert state["attributes"]["warm_shower_chance_this_hour"] is not None


def test_layers_failing_never_stops_the_satellite_nowcast(tmp_path, ir):
    class Broken(LayerDB):
        def latest_runs(self, models):
            raise ConnectionError("db gone")

        def series_meta(self, source):
            raise ConnectionError("db gone")

    now = ir[-1][0] + timedelta(minutes=8)
    db = Broken(now)
    job = _job(tmp_path, db, Clock(now))
    assert job.run_once()["status"] == "dry"
    ly = db.runs[-1][0]["layers"]
    assert ly["background"]["status"] == "unavailable" and ly["nearcast"]["status"] == "unavailable"


def test_no_visible_at_night(tmp_path, ir):
    db = LayerDB(ir[-1][0])
    job = _job(tmp_path, db, Clock(ir[-1][0]))
    assert job.sun_up(datetime(2026, 11, 12, 6, 0, tzinfo=UTC)) is False
    assert job.ingest_visible(datetime(2026, 11, 12, 6, 0, tzinfo=UTC)) is None


# -- scoring --------------------------------------------------------------------------

def test_report_scores_the_satellite_part_separately():
    t0 = pd.Timestamp("2026-11-10T00:00Z")
    hours = pd.date_range(t0, periods=48, freq="h", tz="UTC")
    hourly = pd.DataFrame({"hour_end": hours, "value": np.where(np.arange(48) % 5 == 0, 1.0, 0.0),
                           "complete": True})
    runs = []
    for t in hours[:-4]:
        ve = [(t + pd.Timedelta(minutes=10 * (k + 1))).to_pydatetime() for k in range(21)]
        runs.append({"issued_at": t, "step_minutes": 10, "valid_end": ve,
                     "member_mm": np.full((4, 21), 0.1).tolist(), "sat_member_mm": np.zeros((4, 21)).tolist()})
    nc = pd.DataFrame(runs)
    w = Window(name="next_1h", start_h=0, length_h=1)
    rows = {r.forecast: r for r in score_window(hourly, {}, w, S, nc)}
    assert "nowcast" in rows and "nowcast, satellite only" in rows
    assert rows["nowcast, satellite only"].kind == "nowcast part"


# -- synthetic radar -------------------------------------------------------------

def test_radar_grid_carries_the_layers_and_is_saved(tmp_path, ir):
    from nevis_forecast.goes.tiles import load_radar

    now = ir[-1][0] + timedelta(minutes=8)
    ts = pd.to_datetime([now - timedelta(minutes=30), now - timedelta(minutes=8), now - timedelta(minutes=2)], utc=True)
    db = LayerDB(now, {"pws_rain_today": pd.DataFrame({"ts": ts, "value": [0.10, 0.11, 0.12], "state": [None] * 3})})
    job = _job(tmp_path, db, Clock(now))
    job.run_once()
    res = job.last
    assert res.radar.shape == (S.nowcast.members, 21) + res.radar_grid.shape == (20, 21, 16, 16)
    assert res.radar.sum() > 0                      # dry satellite, but showers from the layers
    r = load_radar(tmp_path / "goes")
    assert r["status"] == "dry" and r["layered"] and r["prob"].shape == (21, 16, 16)
    assert 0 <= r["prob"].min() and r["prob"].max() <= 1 and len(r["valid_end"]) == 21
    # The radar cell at the house agrees with the house's own ensemble in spirit:
    # both see the shower carried from ISAINT9262.
    assert r["prob"][:3].max() > 0


def test_radar_samples_the_satellite_field():
    from nevis_forecast.nowcast.engine import sample_grid

    f = np.zeros((2, 3) + GRID.shape, dtype="float32")
    r, c = GRID.fractional_index(17.15, -62.58)
    f[:, :, int(r) - 1:int(r) + 3, int(c) - 1:int(c) + 3] = 5.0
    rg = Grid(17.08, 17.23, -62.67, -62.52, 0.01)
    out = sample_grid(f, GRID, rg)
    assert out.shape == (2, 3, 16, 16)
    i, j = rg.fractional_index(17.15, -62.58)
    assert out[0, 0, int(round(i)), int(round(j))] == pytest.approx(5.0) and out[0, 0, 0, 0] == 0


def test_radar_endpoint_on_the_demo_hides_the_house_publicly(tmp_path):
    from fastapi.testclient import TestClient

    from nevis_forecast.web.app import create_app
    from nevis_forecast.web.demo import DemoDatabase

    c = TestClient(create_app(S, DemoDatabase(S.forecast_models(), days=10), status_path=tmp_path / "s.json",
                              reports_dir=tmp_path))
    r = c.get("/api/radar").json()
    assert r["status"] == "ok" and r["shape"] == [16, 16] and len(r["steps"]) == 21
    pub = c.get("/api/radar", headers={"Cf-Connecting-Ip": "203.0.113.9"}).json()
    h = pub["points"]["house"]
    assert round(h["lat"], 2) == h["lat"] and round(h["lon"], 2) == h["lon"]


def test_geo_is_the_real_island(tmp_path):
    from fastapi.testclient import TestClient

    from nevis_forecast.web.app import create_app
    from nevis_forecast.web.demo import DemoDatabase

    c = TestClient(create_app(S, DemoDatabase(S.forecast_models(), days=10), status_path=tmp_path / "s.json",
                              reports_dir=tmp_path))
    g = c.get("/api/geo").json()
    nevis = np.array(g["land"]["Nevis"])
    assert len(nevis) > 100 and np.allclose(nevis[0], nevis[-1])                 # a closed ring
    assert 17.09 < nevis[:, 0].min() < 17.11 and 17.20 < nevis[:, 0].max() < 17.22
    e = np.array(g["terrain"]["elevation_m"])
    assert 900 < e.max() < 1000                                                   # Nevis Peak, 985 m
    assert "OpenStreetMap" in g["source"]["coast"]


# -- terrain ------------------------------------------------------------------------

def test_terrain_lifts_windward_slopes_and_shadows_the_lee():
    from nevis_forecast.config import Terrain
    from nevis_forecast.nowcast import terrain as tr

    t = Terrain()
    east = (-25.0, 0.0)                                   # trades from the east
    windward = tr.factor(17.135, -62.585, east, t)        # Pond Hill, east of the summit
    lee = tr.factor(17.137, -62.622, east, t)             # Charlestown, west coast
    sea = tr.factor(17.10, -62.50, east, t)
    assert windward["factor"] > 1.3 and windward["uplift_ms"] > 0
    assert lee["factor"] < 0.8 and lee["uplift_ms"] < 0
    assert sea["factor"] == 1.0
    # Wind from the west: Charlestown's lee shadow goes away.
    assert tr.factor(17.137, -62.622, (25.0, 0.0), t)["factor"] > lee["factor"] + 0.3
    assert t.factor_min <= tr.factor(17.15, -62.58, east, t)["factor"] <= t.factor_max


def test_terrain_shows_in_the_stored_layers(tmp_path, ir):
    now = ir[-1][0] + timedelta(minutes=8)
    db = LayerDB(now)
    job = _job(tmp_path, db, Clock(now))
    job.run_once()
    t = db.runs[-1][0]["layers"]["terrain"]
    assert set(t["points"]) == set(job.points) and t["version"] == S.nowcast.terrain.version
    assert t["wrf"]["status"] == "off"                             # this database has no 1 km runs


def test_terrain_uses_the_1km_model_when_a_run_covers_the_hours(tmp_path, ir):
    import gzip

    from nevis_forecast.wrf import post

    now = ir[-1][0] + timedelta(minutes=8)
    cycle = now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    lats, lons = np.arange(45), np.arange(53)
    rain = np.full((54, 45, 53), 0.2, "float32")
    land = np.zeros((45, 53), bool)
    land[20:35, 20:40] = True                                       # Nevis and around, roughly
    rain[:, land] = 0.5                                             # the 1 km model: 2.8× over land

    class WrfDB(LayerDB):
        def wrf_fields(self, n):
            return [{"cycle": cycle, "model": "wrf_1km", "shape": [45, 53], "step_deg": 0.01,
                     "bounds": {"lat_min": 16.98, "lat_max": 17.42, "lon_min": -62.90, "lon_max": -62.38},
                     "valid_end": [cycle + timedelta(hours=h) for h in range(1, 55)],
                     "rain_u8": gzip.compress(post.encode_rain(rain).tobytes()),
                     "land_gz": gzip.compress(np.packbits(land).tobytes())}]

    db = WrfDB(now)
    job = _job(tmp_path, db, Clock(now))
    job.run_once()
    layers = db.runs[-1][0]["layers"]
    t = layers["terrain"]
    assert t["wrf"]["status"] == "ok" and t["version"].endswith("+wrf") and layers["version"].endswith("+wrf")
    h = t["points"]["house"]
    assert h["wrf"] is not None and 1.5 < h["wrf"] <= S.nowcast.terrain.factor_max
    # Half and half with the slope formula (geometric mean).
    assert h["factor"] == pytest.approx((h["wrf"] * h["formula"]) ** 0.5, abs=0.01)
