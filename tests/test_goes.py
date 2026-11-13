"""GOES ingest: geolocation, reading recorded frames, tiles. Offline: the
fixtures in tests/fixtures/goes are real GOES-19 frames cut down to the
domain by `nevis goes-record`, readable by exactly the full-disk code path."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from nevis_forecast.goes.geo import AxisScale, GeosProjection, Grid, plan_subset
from nevis_forecast.goes.source import FrameRef, LocalDirSource
from nevis_forecast.goes.tiles import TileStore

FIX = Path(__file__).parent / "fixtures" / "goes"
GRID = Grid(16.3, 18.0, -64.0, -59.5, 0.02)
ALL = (datetime(2026, 1, 1, tzinfo=UTC), datetime(2027, 1, 1, tzinfo=UTC))
HOUSE = (17.15, -62.58)


def test_scan_angles_match_the_goes_r_pug_worked_example():
    # GOES-R Product User Guide vol. 4 §4.2.8: GRS80, lon_0 = -75°.
    p = GeosProjection(35786023.0, 6378137.0, 6356752.31414, -75.0, "x")
    x, y = p.to_scan_angles(-84.690932, 33.846162)
    assert x == pytest.approx(-0.024052, abs=2e-6)
    assert y == pytest.approx(0.095340, abs=2e-6)


def test_off_disk_domain_is_refused():
    p = GeosProjection(35786023.0, 6378137.0, 6356752.31414, -75.0, "x")
    xs = ys = AxisScale(5.6e-5, -0.151844, 5424)
    with pytest.raises(ValueError, match="visible disk"):
        plan_subset(p, xs, ys, Grid(10, 12, 100, 102, 0.02))  # the far side of the Earth


def test_filename_parsing():
    r = FrameRef.from_name("ABI-L2-CMIPF/2026/312/06/OR_ABI-L2-CMIPF-M6C13_G19_s20263120600217_e20263120609538_c20263120610011.nc")
    assert r.band == 13 and r.satellite == "G19"
    assert r.scan_start == datetime(2026, 11, 8, 6, 0, 21, 700000, tzinfo=UTC)
    assert FrameRef.from_name("OR_ABI-L2-ACMF-M6_G19_s20263120600217_e20263120609538_c20263120610011.nc") is None


def test_recorded_frames_read_through_the_full_disk_path():
    src = LocalDirSource(FIX / "convective")
    refs = src.list_frames(*ALL)
    assert len(refs) == 7
    fr = src.read(refs[0], GRID)
    assert fr.tb.shape == GRID.shape == (86, 226)
    assert fr.valid_fraction == 1.0
    assert 180 < np.nanmin(fr.tb) < 230 < 290 < np.nanmax(fr.tb) < 310   # deep convection over warm sea
    # The scan crosses 17 °N ~3.5 min after it starts.
    assert timedelta(minutes=3) < fr.time - refs[0].scan_start < timedelta(minutes=4)
    assert fr.projection.lon_0 == pytest.approx(-75.0)


def test_clear_frames_are_warm_at_the_house():
    src = LocalDirSource(FIX / "clear")
    fr = src.read(src.list_frames(*ALL)[-1], GRID)
    r, c = GRID.fractional_index(*HOUSE)
    assert fr.tb[int(round(r)), int(round(c))] > 285


def test_grid_geometry():
    assert GRID.contains(*HOUSE)
    r, c = GRID.fractional_index(17.0, -63.0)
    assert GRID.lats[int(round(r))] == pytest.approx(17.0) and GRID.lons[int(round(c))] == pytest.approx(-63.0)
    assert 2.0 < GRID.km_per_pixel < 2.3
    m = GRID.disk_mask(*HOUSE, 5)
    assert 10 < m.sum() < 30  # ~π·5²/2.2² ≈ 16 pixels


def test_tiles_roundtrip_and_prune(tmp_path):
    src = LocalDirSource(FIX / "clear")
    ref = src.list_frames(*ALL)[0]
    fr = src.read(ref, GRID)
    fr.tb[0, 0] = np.nan
    store = TileStore(tmp_path)
    store.save(fr.time, fr.tb, GRID, ref)
    got = store.recent(fr.time - timedelta(minutes=1), fr.time + timedelta(minutes=1))
    assert len(got) == 1
    t, tb = got[0]
    assert t == fr.time and np.isnan(tb[0, 0])
    assert np.nanmax(np.abs(tb - fr.tb)) < 0.006
    assert store.latest_time() is not None
    assert store.prune(14, now=fr.time + timedelta(days=13)) == 0
    assert store.prune(14, now=fr.time + timedelta(days=16)) == 1
    assert store.recent(fr.time - timedelta(days=1), fr.time + timedelta(days=1)) == []


def test_pixels_beyond_a_sector_edge_are_missing_not_smeared():
    from nevis_forecast.goes.geo import Subset, resample

    block = np.arange(20, dtype="float64").reshape(4, 5)
    rows = np.array([[1.0, 1.0, 1.0]])
    cols = np.array([[1.0, 4.0, 7.0]])       # last target is 3 columns past the block's edge
    out = resample(block, Subset(0, 4, 0, 5, rows, cols))
    assert out[0, 0] == 6 and out[0, 1] == 9 and np.isnan(out[0, 2])
