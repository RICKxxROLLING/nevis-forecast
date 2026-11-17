"""Radar nowcast (MRMS) for Beach: decoding, frame choice, and the whole
cycle offline on three small MRMS-format files with a shower band crossing
the area east-north-east at ~37 km/h."""

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from nevis_forecast.config import load_settings
from nevis_forecast.goes.geo import Grid
from nevis_forecast.goes.mrms import LocalMrmsSource, RadarRef
from nevis_forecast.goes.tiles import load_radar
from nevis_forecast.nowcast.job import NowcastJob

sys.path.insert(0, str(Path(__file__).parent))
from test_nowcast import FakeDB  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "mrms"
ROOT = Path(__file__).resolve().parents[1]
ALL = (datetime(2026, 1, 1, tzinfo=UTC), datetime(2027, 1, 1, tzinfo=UTC))


def beach(tmp_path):
    s = load_settings(ROOT / "config" / "beach" / "settings.yaml")
    s.site.latitude, s.site.longitude = 36.4, -75.8          # an area point, not the house
    s.goes.tiles_dir = str(tmp_path / "radar")
    s.goes.catchup_minutes = 60
    return s


def test_key_parsing_and_decode_onto_the_domain_grid():
    ref = RadarRef.from_key("CONUS/PrecipRate_00.00/20261114/MRMS_PrecipRate_00.00_20261114-160800.grib2.gz")
    assert ref.scan_start == datetime(2026, 11, 14, 16, 8, tzinfo=UTC)
    src = LocalMrmsSource(FIX)
    refs = src.list_frames(*ALL)
    assert len(refs) == 3
    g = Grid(35.0, 37.8, -77.0, -74.5, 0.02)
    f = src.read(refs[-1], g)
    r, c = g.fractional_index(36.29, -76.46)                     # the cell's centre in the last frame
    assert f.tb[int(round(r)), int(round(c))] > 8
    r, c = g.fractional_index(37.7, -74.6)                       # no radar coverage: missing, not dry
    assert np.isnan(f.tb[int(round(r)), int(round(c))])
    r, c = g.fractional_index(35.2, -74.6)                       # covered and dry
    assert f.tb[int(round(r)), int(round(c))] == 0


def test_one_frame_per_ten_minutes_two_minutes_before_the_mark(tmp_path):
    job = NowcastJob(beach(tmp_path), FakeDB(), source=LocalMrmsSource(FIX))
    t = datetime(2026, 11, 14, 16, 0, tzinfo=UTC)
    took = [m for m in range(0, 60, 2) if job._take(t.replace(minute=m))]
    assert took == [8, 18, 28, 38, 48, 58]
    assert job.vis_source is None                               # no satellite visible at a radar site


def test_radar_nowcast_moves_the_shower_toward_the_house(tmp_path):
    s = beach(tmp_path)
    # The fixture domain is smaller than Beach's: use it, and keep the house inside.
    s.goes.domain.lat_min, s.goes.domain.lat_max, s.goes.domain.lon_min, s.goes.domain.lon_max = 35.0, 37.8, -77.0, -74.5
    assert not s.nowcast.radar.enabled              # Beach shows the real radar loop, no card
    s.nowcast.radar.enabled = True                  # but the card's grid path is tested here
    now = datetime(2026, 11, 14, 16, 12, tzinfo=UTC)
    db = FakeDB()
    job = NowcastJob(s, db, source=LocalMrmsSource(FIX), clock=lambda: now)
    out = job.run_once()
    assert out["status"] == "ok" and out["ingest"]["stored"] == 3
    assert {r["band"] for r in db.frames.values()} == {0} and {r["satellite"] for r in db.frames.values()} == {"MRMS"}
    res = job.last
    m = res.motion
    assert m["east_kmh"] > 15 and 30 <= m["from_deg"] <= 330    # coming from the west side, eastward
    soon = res.window("house", now, 1, 0.2)
    later = res.window("house", now + timedelta(hours=1), 2, 0.2)
    assert later["prob"] > soon["prob"]                         # the band arrives later, not now
    r = load_radar(s.goes.tiles_dir)
    assert r is not None and r["prob"].shape[1:] == res.radar_grid.shape and r["prob"].max() > 0.3
    assert res.layers == {}                                     # no Caribbean layers at a radar site


def test_motion_is_unreliable_on_a_nearly_dry_radar_picture():
    from nevis_forecast.config import NowcastParams
    from nevis_forecast.nowcast.engine import compute

    g = Grid(35.0, 37.8, -77.0, -74.5, 0.02)
    t0 = datetime(2026, 11, 14, 16, 0, tzinfo=UTC)
    speck = np.zeros(g.shape, dtype="float32")
    speck[10, 10] = 1.0                                         # one wet pixel in 17,000
    frames = [(t0 + timedelta(minutes=10 * k), speck) for k in range(3)]
    res = compute(frames, g, {"house": (36.4, -75.8)}, NowcastParams(), t0 + timedelta(minutes=24),
                  seed=1, frames_are_rain=True)
    assert res.motion["reliable"] is False


def test_radar_loop_is_cropped_to_the_window_around_the_house(tmp_path, monkeypatch):
    from nevis_forecast.web.api import WebData

    s = beach(tmp_path)
    s.goes.domain.lat_min, s.goes.domain.lat_max, s.goes.domain.lon_min, s.goes.domain.lon_max = 35.0, 37.8, -77.0, -74.5
    now = datetime(2026, 11, 14, 16, 12, tzinfo=UTC)
    NowcastJob(s, FakeDB(), source=LocalMrmsSource(FIX), clock=lambda: now).run_once()
    import nevis_forecast.web.api as api_mod

    monkeypatch.setattr(api_mod, "utcnow", lambda: now)
    sat = WebData(s, FakeDB(), tmp_path / "status.json").satellite()
    lv = s.web.loop_view
    b = sat["bounds"]
    assert sat["kind"] == "rain_rate" and len(sat["frames"]) == 3
    assert lv.lat_min - 0.02 <= b["lat_min"] and b["lat_max"] <= lv.lat_max + 0.02
    assert lv.lon_min - 0.02 <= b["lon_min"] and b["lon_max"] <= lv.lon_max + 0.02
    rows, cols = sat["shape"]
    assert rows == round((b["lat_max"] - b["lat_min"]) / 0.02) + 1 and cols == round((b["lon_max"] - b["lon_min"]) / 0.02) + 1
    assert all(lv.lat_min <= a[0] <= lv.lat_max and lv.lon_min <= a[1] <= lv.lon_max for a in sat["motion"]["arrows_kmh"])
