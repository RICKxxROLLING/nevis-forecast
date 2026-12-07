"""Finer 1 km terrain for WRF (packages/wrf/terrain.py)."""

import struct
import zlib
from pathlib import Path

import numpy as np

from nevis_forecast.wrf import config as wcfg, experiments as wx, namelist, terrain
from nevis_forecast.wrf.domain import place

ROOT = Path(__file__).resolve().parents[1]

# The HGT_M entry as WPS 4.6.0 ships it (geogrid/GEOGRID.TBL.ARW), with its neighbours.
TBL = """===============================
name = HGT_M
        priority = 1
        dest_type = continuous
        smooth_option = smth-desmth_special; smooth_passes=1
        fill_missing=0.
        interp_option = gmted2010_30s:average_gcell(4.0)+four_pt+average_4pt
        interp_option =       default:average_gcell(4.0)+four_pt+average_4pt
        rel_path = gmted2010_30s:topo_gmted2010_30s/
        rel_path =       default:topo_gmted2010_30s/
===============================
name = SOILTEMP
        priority = 1
        dest_type = continuous
        smooth_option = smth-desmth_special; smooth_passes=1
        rel_path = default:soiltemp_1deg/
===============================
"""


def cop_tiff(a: np.ndarray, top: float, left: float, step: float, tile: int = 16) -> bytes:
    """A GeoTIFF laid out like Copernicus DEM tiles: tiled float32, deflate,
    floating-point predictor."""
    h, w = a.shape
    across, down = -(-w // tile), -(-h // tile)
    full = np.zeros((down * tile, across * tile), dtype="float32")
    full[:h, :w] = a
    chunks = []
    for r in range(down):
        for c in range(across):
            t = full[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile]
            b = t.astype(">f4").view("uint8").reshape(tile, tile, 4).transpose(0, 2, 1).reshape(tile, tile * 4)
            d = np.diff(b.astype("int16"), axis=1, prepend=0).astype("uint8")
            chunks.append(zlib.compress(d.tobytes()))

    def layout(offs):
        tags = [(256, 3, [w], "H"), (257, 3, [h], "H"), (258, 3, [32], "H"), (259, 3, [8], "H"),
                (262, 3, [1], "H"), (277, 3, [1], "H"), (317, 3, [3], "H"), (322, 3, [tile], "H"),
                (323, 3, [tile], "H"), (324, 4, offs, "I"), (325, 4, [len(ch) for ch in chunks], "I"),
                (339, 3, [3], "H"), (33550, 12, [step, step, 0.0], "d"),
                (33922, 12, [0.0, 0.0, 0.0, left, top, 0.0], "d")]
        base = 8 + 2 + 12 * len(tags) + 4
        ifd, extra = b"", b""
        for tag, typ, vals, fmt in tags:
            raw = struct.pack("<" + fmt * len(vals), *vals)
            if len(raw) <= 4:
                ifd += struct.pack("<HHI", tag, typ, len(vals)) + raw.ljust(4, b"\0")
            else:
                ifd += struct.pack("<HHII", tag, typ, len(vals), base + len(extra))
                extra += raw
        return b"II" + struct.pack("<HI", 42, 8) + struct.pack("<H", len(tags)) + ifd + b"\0" * 4 + extra

    start = len(layout([0] * len(chunks)))
    offs = list(np.cumsum([start] + [len(ch) for ch in chunks[:-1]]).tolist())
    return layout(offs) + b"".join(chunks)


def test_reads_a_copernicus_style_tile():
    rng = np.random.default_rng(1)
    a = (rng.random((40, 37)) * 1500).astype("float32")
    h, top, left, step = terrain.read_geotiff(cop_tiff(a, 18.0, -63.0, 1 / 1200))
    assert np.array_equal(h, a) and (top, left, step) == (18.0, -63.0, 1 / 1200)


def test_mosaic_places_tiles_and_sea_is_zero(tmp_path):
    step = 1 / 1200
    # Two 1° tiles would be large; use 0.05° "tiles" at the same 3″ pixels.
    p = tmp_path / "a.tif"
    a = np.full((60, 60), 500, dtype="float32")
    a[0, 0] = 985
    a[10, 10] = -32767                                        # no data
    p.write_bytes(cop_tiff(a, 17.20, -62.60, step))
    box = {"south": 17.16, "north": 17.21, "west": -62.61, "east": -62.55}
    g = terrain.mosaic({(17, -63): p}, box, step)
    assert g.lat_top == 17.21 and abs(g.lon_left + 62.61) < 1e-9
    r, c = round((17.21 - 17.20) * 1200), round((-62.60 + 62.61) * 1200)
    assert g.h[r, c] == 985 and g.h[r + 10, c + 10] == 0
    assert g.h[0, 0] == 0                                    # outside the tile: sea
    assert g.h.shape == (60, 72)


def test_wps_dataset_index_and_tile(tmp_path):
    h = np.array([[30, 40, 50], [0, 10, 20]], dtype="float32")   # north row first
    g = terrain.Grid(h, 17.0, -63.0, 0.5)
    tile = terrain.write_wps_dataset(g, tmp_path / "topo")
    assert tile.name == "00001-00003.00001-00002"
    idx = (tmp_path / "topo" / "index").read_text()
    assert "known_lat = 16.2500000000" in idx and "known_lon = -62.7500000000" in idx
    assert "tile_x = 3" in idx and "tile_y = 2" in idx and "signed = yes" in idx and "endian = little" in idx
    # geogrid reads rows south to north.
    assert np.frombuffer(tile.read_bytes(), "<i2").tolist() == [0, 10, 20, 30, 40, 50]


def test_geogrid_table_gets_the_dataset_and_loses_only_the_height_smoothing():
    out = terrain.patch_geogrid_tbl(TBL)
    hgt = out.split("name = SOILTEMP")[0]
    assert "interp_option = cop90:average_gcell(4.0)+four_pt+average_4pt" in hgt
    assert "rel_path = cop90:topo_cop90/" in hgt and "smooth_option" not in hgt
    assert "smooth_option" in out.split("name = SOILTEMP")[1]           # other fields keep theirs
    assert terrain.patch_geogrid_tbl(out) == out                         # idempotent
    kept = terrain.patch_geogrid_tbl(TBL, smooth=True)
    assert "smth-desmth_special" in kept.split("name = SOILTEMP")[0]


def test_peaks_near_the_real_summits():
    lat, lon = np.meshgrid(np.arange(17.10, 17.45, 0.01), np.arange(-62.90, -62.50, 0.01), indexing="ij")
    h = np.zeros_like(lat)
    h[np.argmin(abs(lat[:, 0] - 17.15)), np.argmin(abs(lon[0] + 62.58))] = 597
    rows = {r["peak"]: r for r in terrain.peaks(h, lat, lon)}
    assert rows["Nevis Peak"]["grid_m"] == 597 and rows["Nevis Peak"]["share"] == 0.61
    assert "La Soufrière, Guadeloupe" not in rows                        # not on this grid


def test_fine_terrain_experiment_waits_for_its_data_then_changes_only_the_1km_heights(tmp_path):
    base = wcfg.load(ROOT / "config" / "wrf.yaml")
    base = base.model_copy(update={"work_dir": str(tmp_path / "work"), "geog_dir": str(tmp_path / "geog")})
    spec = {**wx.load(), "work_dir": str(tmp_path / "experiments")}
    spec = {**spec, "experiments": {"E_fine_terrain": spec["experiments"]["E_fine_terrain"]}}
    assert wx.next_pending(base, spec) is None
    assert wx.table(base, spec)[0]["status"].startswith("needs topo_cop90/index")
    for f in ("topo_cop90/index", "tbl_cop90/GEOGRID.TBL"):
        (tmp_path / "geog" / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "geog" / f).write_text("x")
    assert wx.next_pending(base, spec) == ("E_fine_terrain", spec["cycles"][0])
    c = wx.configure(base, spec, "E_fine_terrain")
    for cfg in (c, c.downscale_layout_config(c.downscale[0])):           # Nevis and Guadeloupe grids
        w = namelist.wps(cfg, place(cfg), datetime_cycle(), "/work/static/x")
        assert "geog_data_res                = 'default', 'default', 'cop90+default'," in w
        assert "opt_geogrid_tbl_path         = '/geog/tbl_cop90/'," in w
    assert "cop90" not in namelist.wps(base, place(base), datetime_cycle(), "/work/static/x")
    # The dataset covers both 1 km grids (outside it geogrid would fill 0 m).
    b = terrain.BOX
    for cfg in (c, c.downscale_layout_config(c.downscale[0])):
        lay = place(cfg)
        d = lay.domains[-1].bounds(lay.projection)
        assert b["south"] < d["south"] and d["north"] < b["north"] and b["west"] < d["west"] and d["east"] < b["east"]


def datetime_cycle():
    from datetime import UTC, datetime
    return datetime(2026, 12, 1, tzinfo=UTC)
