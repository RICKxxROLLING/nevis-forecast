"""Météo-France Antilles radar frames → rain rate on the nowcast grid, and
the radar-only nowcast variant stored and scored beside the main one."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyproj

from nevis_forecast.config import Window, load_settings
from nevis_forecast.goes.antilles import AntillesArchive, frame_time, read
from nevis_forecast.goes.geo import Grid
from nevis_forecast.nowcast.engine import NowcastResult
from nevis_forecast.nowcast.job import NowcastJob, warm_layers
from nevis_forecast.verify.report import RADAR_ROW, SAME_CASES, score_window

S = load_settings(Path(__file__).resolve().parents[1] / "config" / "settings.yaml")
PROJ = ("+proj=merc +lat_0=0 +lon_0=0 +lat_ts=15.501 +ellps=WGS84 +datum=WGS84 "
        "+x_0=7081535.14 +y_0=-1135674.47 ")


def odim(path: Path, t: datetime, ul=(18.2, -64.2), lr=(16.1, -59.3), rain=None, quality=80):
    """A small ODIM file like Météo-France's: `rain(lat, lon)` → mm in 5 min,
    None = out of range."""
    P = pyproj.Proj(PROJ)
    x0, y0 = P(ul[1], ul[0])
    x1, y1 = P(lr[1], lr[0])
    nx, ny = int((x1 - x0) // 500), int((y0 - y1) // 500)
    xs = x0 + (np.arange(nx) + 0.5) * 500
    ys = y0 - (np.arange(ny) + 0.5) * 500
    lon = np.array([P(x, y0, inverse=True)[0] for x in xs])
    lat = np.array([P(x0, y, inverse=True)[1] for y in ys])
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    mm = rain(LA, LO) if rain else np.zeros_like(LA)
    raw = np.where(np.isnan(mm), 65535, np.where(mm <= 0, 65534, np.round(mm / 0.01))).astype("uint16")
    q = np.where(np.isnan(mm), 255, quality if np.isscalar(quality) else quality(LA, LO)).astype("uint8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["Conventions"] = "ODIM_H5/V2_3"
        w = f.create_group("where")
        for k, v in {"UL_lat": ul[0], "UL_lon": ul[1], "xscale": 500.0, "yscale": 500.0, "xsize": nx, "ysize": ny}.items():
            w.attrs[k] = v
        w.attrs["projdef"] = np.bytes_(PROJ)
        d = f.create_group("dataset1/data1")
        d.create_dataset("data", data=raw)
        d.create_group("what").attrs["gain"] = 0.01
        d.create_dataset("quality1/data", data=q)
    return path


def fname(root: Path, t: datetime) -> Path:
    return root / f"{t:%Y/%m/%d}" / f"LAME_D_EAU_500_{t:%Y%m%d%H%M}.h5"


T = datetime(2026, 11, 30, 17, 0, tzinfo=UTC)
SMALL = Grid(16.9, 17.3, -62.8, -62.4, 0.02)


def test_reads_rate_leaves_out_no_data_and_low_quality(tmp_path):
    def rain(la, lo):
        mm = np.where(lo > -62.6, 1.0, 0.0)                 # east half: 1 mm in 5 min = 12 mm/h
        return np.where(lo < -62.75, np.nan, mm)           # far west: out of range
    p = odim(tmp_path / "x.h5", T, rain=rain, quality=lambda la, lo: np.where(la > 17.25, 10, 80))
    r = read(p, SMALL, min_quality=20)
    lats, lons = SMALL.lats, SMALL.lons
    east = r[np.ix_((lats < 17.2), (lons > -62.55))]
    mid = r[np.ix_((lats < 17.2), (lons > -62.7) & (lons < -62.65))]
    assert np.allclose(east, 12.0, atol=0.01)
    assert np.allclose(mid, 0.0)
    assert np.isnan(r[np.ix_(lats < 17.2, lons < -62.78)]).all()           # out of range
    assert np.isnan(r[np.ix_(lats > 17.27, lons > -62.55)]).all()          # quality below 20


def test_frames_chain_back_from_the_newest_at_the_step(tmp_path):
    h = T - timedelta(hours=1)
    for m in (25, 35, 45, 50, 55):
        odim(fname(tmp_path, h.replace(minute=m)), T)
    assert frame_time(fname(tmp_path, h.replace(minute=55))) == h.replace(minute=55)
    fr = AntillesArchive(tmp_path, SMALL).frames(T - timedelta(hours=1), T, 10)
    assert [t.minute for t, _ in fr] == [25, 35, 45, 55]          # 50 is skipped: wrong phase
    assert fr[-1][1].shape == SMALL.shape


class FakeDB:
    def __init__(self):
        self.runs = []

    def insert_nowcast(self, run, points):
        self.runs.append((run, points))


def test_radar_variant_is_stored_beside_the_run_and_is_not_a_layer(tmp_path):
    s = S.model_copy(deep=True)
    s.goes.tiles_dir = str(tmp_path / "goes")
    s.mf_radar.archive_dir = str(tmp_path / "mf")
    job = NowcastJob(s, FakeDB(), source=object(), clock=lambda: T)
    assert job.mf_archive is not None
    # A shower moving west toward Nevis, 10 min apart.
    for k, m in enumerate((30, 40, 50)):
        lo_c = -62.2 - 0.03 * k
        odim(fname(Path(s.mf_radar.archive_dir), T.replace(minute=0) - timedelta(minutes=60 - m)), T,
             rain=lambda la, lo, c=lo_c: np.where((abs(la - 17.15) < 0.05) & (abs(lo - c) < 0.05), 0.5, 0.0))
    res = NowcastResult(issued_at=T, frame_time=T, status="ok", method="steps", n_frames=3, step_minutes=10,
                        valid_end=[T + timedelta(minutes=10)], points={"house": np.zeros((2, 1))})
    job._radar_variant(res, T)
    info = res.layers["mf_radar"]
    assert info["status"] == "ok" and info["n_frames"] == 3 and 0.5 < info["coverage"] <= 1
    assert warm_layers(res.layers) == {}                      # not counted as a warm-shower layer
    job._store(res)
    _, pts = job.db.runs[-1]
    assert "house|radar" in pts and pts["house|radar"][2] is None
    assert np.asarray(pts["house|radar"][1]).shape[0] == s.nowcast.members
    # Hybrid: the warm-shower layers on top of the radar, never below it.
    assert info.get("hybrid") and "house|hybrid" in pts
    assert (np.asarray(pts["house|hybrid"][1]) >= np.asarray(pts["house|radar"][1]) - 1e-6).all()
    from nevis_forecast.goes.tiles import load_radar
    # The map draws the nowcast that is published: radar alone, without the layers...
    job.hybrid.radar = job.radar_base + 1.0                   # as if the layers made it rain everywhere
    job.s.nowcast.publish = "radar"
    job._save_radar(res)
    m = load_radar(s.goes.tiles_dir)
    assert m["source"] == "measured" and len(m["observed"]) == 3 and not m["layered"]
    assert m["prob"].min() == 0
    # ... else the hybrid. Measured frames come first in both.
    job.s.nowcast.publish = "satellite"
    job._save_radar(res)
    m = load_radar(s.goes.tiles_dir)
    assert m["prob"].min() == 1
    assert m["source"] == "hybrid" and len(m["observed"]) == 3
    assert m["observed"][-1]["t"] == m["valid_end"][0] - timedelta(minutes=10)
    assert m["observed"][0]["rate"].shape == m["prob"].shape[1:]


def test_radar_row_is_scored_only_in_short_windows():
    hrs = pd.date_range("2026-11-01 01:00", periods=24 * 6, freq="h", tz="UTC")
    hourly = pd.DataFrame({"hour_end": hrs, "value": np.where(np.arange(len(hrs)) % 5 == 0, 1.0, 0.0),
                           "complete": True})
    rows = []
    for it in hrs - pd.Timedelta(minutes=5):
        ve = [it + timedelta(minutes=10 * (i + 1)) for i in range(21)]
        rows.append({"issued_at": it, "step_minutes": 10, "valid_end": ve, "member_mm": np.full((4, 21), 0.05).tolist()})
    radar = pd.DataFrame(rows)
    short = score_window(hourly, {}, Window(name="next_1h", start_h=0, length_h=1), S, None, radar)
    long_ = score_window(hourly, {}, Window(name="day1_24h", start_h=0, length_h=24), S, None, radar)
    assert any(r.forecast == RADAR_ROW and r.kind == "nowcast variant" and r.s.n > 50 for r in short)
    assert not any(r.forecast == RADAR_ROW for r in long_)


def test_report_scores_the_nowcasts_again_on_the_cases_they_share():
    hrs = pd.date_range("2026-11-01 01:00", periods=24 * 6, freq="h", tz="UTC")
    hourly = pd.DataFrame({"hour_end": hrs, "value": np.where(np.arange(len(hrs)) % 5 == 0, 1.0, 0.0),
                           "complete": True})

    def runs(issued, mm):
        return pd.DataFrame([{"issued_at": it, "step_minutes": 10,
                              "valid_end": [it + timedelta(minutes=10 * (i + 1)) for i in range(21)],
                              "member_mm": np.full((4, 21), mm).tolist()} for it in issued])
    issued = hrs - pd.Timedelta(minutes=5)
    main = runs(issued, 0.05)
    radar = runs(issued[len(issued) // 2:], 0.0)          # the radar starts halfway through
    w = Window(name="next_1h", start_h=0, length_h=1)
    rows = {r.forecast: r for r in score_window(hourly, {}, w, S, main, radar, same_cases=True)}
    same = {n: r for n, r in rows.items() if r.kind == "same cases"}
    assert set(same) == {"nowcast" + SAME_CASES, RADAR_ROW + SAME_CASES}
    assert same["nowcast" + SAME_CASES].s.n == same[RADAR_ROW + SAME_CASES].s.n == rows[RADAR_ROW].s.n
    assert rows["nowcast"].s.n > rows[RADAR_ROW].s.n
    # The page's scores table does not ask for them.
    assert not any(r.kind == "same cases" for r in score_window(hourly, {}, w, S, main, radar))


def _job_with_variants(tmp_path, publish, current=True):
    s = S.model_copy(deep=True)
    s.goes.tiles_dir = str(tmp_path / "goes")
    s.mf_radar.archive_dir = str(tmp_path / "mf")
    s.nowcast.publish = publish
    job = NowcastJob(s, FakeDB(), source=object(), clock=lambda: T)
    ve = [T + timedelta(minutes=10 * (k + 1)) for k in range(21)]
    res = NowcastResult(issued_at=T, frame_time=T, status="ok", method="steps", n_frames=3, step_minutes=10,
                        valid_end=ve, points={"house": np.full((2, 21), 9.0 / 10)},
                        sat_points={"house": np.full((2, 21), 8.0 / 10)}, calibration={1: {"a": 1, "b": 0}},
                        layers={"background": {"points": {}}})
    rr = NowcastResult(issued_at=T, frame_time=T - timedelta(minutes=5), status="ok" if current else "stale",
                       method="steps", n_frames=3, step_minutes=10, valid_end=ve,
                       points={"house": np.full((2, 21), 2.0 / 10)}, sat_points={"house": np.full((2, 21), 1.0 / 10)},
                       layers={"background": {"points": {}}})
    if current:
        res.variants = {"radar": (ve, {"house": np.full((2, 21), 1.0 / 10)}),
                        "hybrid": (ve, {"house": np.full((2, 21), 2.0 / 10)})}
        job.hybrid = rr
    return job, res


def test_home_assistant_gets_the_radar_only_nowcast_when_chosen(tmp_path):
    from nevis_forecast.publish.mqtt import build_state

    job, res = _job_with_variants(tmp_path, "radar")
    pub = job.published(res)
    assert pub.points["house"][0, 0] == 0.1 and pub.sat_points == {} and pub.calibration == {}
    assert pub.layers == {"published": "radar"} and pub.frame_time == T - timedelta(minutes=5)
    attrs = build_state(pub, job.s, None, None, now=T)["attributes"]
    assert attrs["source"].startswith("Météo-France Antilles radar") and "PROXY" not in attrs["source"]
    assert attrs["rain_prob_1h_satellite_only"] is None
    # hybrid: the radar with its layers
    job.s.nowcast.publish = "hybrid"
    pub = job.published(res)
    assert pub.points["house"][0, 0] == 0.2 and pub.layers["published"] == "hybrid" and "background" in pub.layers
    # satellite: the run as it was
    job.s.nowcast.publish = "satellite"
    assert job.published(res) is res


def test_a_missing_radar_nowcast_falls_back_to_the_satellite_one(tmp_path):
    from nevis_forecast.publish.mqtt import build_state

    job, res = _job_with_variants(tmp_path, "radar", current=False)
    pub = job.published(res)
    assert pub is res and pub.points["house"][0, 0] == 0.9 and pub.calibration
    assert pub.layers["published"] == "satellite"
    assert "PROXY" in build_state(pub, job.s, None, None, now=T)["attributes"]["source"]
