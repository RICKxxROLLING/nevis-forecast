"""Finer terrain for the 1 km grids: Copernicus GLO-90 in place of GMTED 30″.

WPS's default height source is GMTED2010 at 30″ (~0.9 km). On a 1 km grid
geogrid can only interpolate it (average_gcell needs a source at least 4×
finer than the grid), and Nevis Peak is a narrow cone, so the 1 km grid
tops Nevis out at 597 m (real 985 m) and St Kitts at 781 m (real 1156 m).
With a 3″ (~90 m) source geogrid averages ~120 source points into each
1 km cell: the cell's true mean height, which is what a 1 km grid should
carry.

This module builds that source as a WPS geogrid dataset (index + one raw
tile) from Copernicus GLO-90 tiles on the public AWS bucket (no key), plus
a GEOGRID.TBL with the extra rel_path for HGT_M, both inside the WPS
geography folder. An experiment then selects it per domain with
geog_data_res, so only the 1 km grids change (config/wrf_experiments.yaml).

GLO-90 is a surface model (forest canopy included, ~10–25 m on the wooded
peaks); next to a 400 m shortfall that is noise.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATASET = "cop90"
DATA_DIR = "topo_cop90"            # under the WPS geography folder
TBL_DIR = "tbl_cop90"              # the patched GEOGRID.TBL, same folder
STEP_DEG = 1 / 1200                # 3″
TILE_URL = ("https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_{name}_DEM/"
            "Copernicus_DSM_COG_30_{name}_DEM.tif")

# The 1 km grids (Nevis and Guadeloupe) with ~20 km to spare. A domain using
# the dataset must lie inside it: outside, geogrid fills height with 0.
BOX = {"south": 15.6, "north": 17.9, "west": -63.4, "east": -60.6}

# Real summits, for the check after geogrid (name, lat, lon, height m).
PEAKS = [
    ("Nevis Peak", 17.1531, -62.5797, 985),
    ("Mt Liamuiga, St Kitts", 17.3700, -62.8000, 1156),
    ("Soufrière Hills, Montserrat", 16.7114, -62.1772, 1050),
    ("La Soufrière, Guadeloupe", 16.0446, -61.6636, 1467),
]


# --- Copernicus tiles -----------------------------------------------------

def tile_name(lat: int, lon: int) -> str:
    """The 1°×1° tile whose south-west corner is (lat, lon)."""
    ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
    return f"{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00"


def read_geotiff(data: bytes) -> tuple[np.ndarray, float, float, float]:
    """A Copernicus DEM tile: (heights north→south, top latitude, left
    longitude, pixel size in degrees). Just enough TIFF for these files:
    little-endian, tiled or striped, float32, deflate or none, predictor
    1/2/3. No GDAL needed."""
    if data[:2] != b"II" or struct.unpack_from("<H", data, 2)[0] != 42:
        raise ValueError("not a little-endian classic TIFF")
    off = struct.unpack_from("<I", data, 4)[0]
    n = struct.unpack_from("<H", data, off)[0]
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 11: 4, 12: 8, 16: 8}
    fmts = {1: "B", 2: "c", 3: "H", 4: "I", 5: "II", 7: "B", 11: "f", 12: "d", 16: "Q"}
    tags: dict[int, tuple] = {}
    for i in range(n):
        tag, typ, cnt, val = struct.unpack_from("<HHI4s", data, off + 2 + 12 * i)
        size = sizes[typ] * cnt
        raw = val[:size] if size <= 4 else data[struct.unpack("<I", val)[0]:][:size]
        f = fmts[typ]
        tags[tag] = struct.unpack("<" + f * cnt, raw)
    w, h = tags[256][0], tags[257][0]
    comp, pred = tags.get(259, (1,))[0], tags.get(317, (1,))[0]
    if tags.get(258, (32,))[0] != 32 or tags.get(339, (3,))[0] != 3:
        raise ValueError("expected float32 samples")
    if comp not in (1, 8, 32946):
        raise ValueError(f"TIFF compression {comp} not supported")
    if 322 in tags:
        tw, th, offs, cnts = tags[322][0], tags[323][0], tags[324], tags[325]
    else:
        tw, th, offs, cnts = w, tags.get(278, (h,))[0], tags[273], tags[279]
    across = math.ceil(w / tw)
    out = np.zeros((math.ceil(h / th) * th, across * tw), dtype="float32")
    for k, (o, c) in enumerate(zip(offs, cnts)):
        buf = data[o:o + c]
        if comp != 1:
            buf = zlib.decompress(buf)
        b = np.frombuffer(buf, dtype="uint8").reshape(th, tw * 4)
        if pred == 3:       # floating-point predictor: byte deltas, then byte planes
            b = np.cumsum(b, axis=1, dtype="uint8")
            tile = b.reshape(th, 4, tw).transpose(0, 2, 1).copy().view(">f4").reshape(th, tw)
        else:
            tile = b.copy().view("<f4").reshape(th, tw)
            if pred == 2:
                tile = np.cumsum(tile, axis=1, dtype="float32")
        r, cc = divmod(k, across)
        out[r * th:(r + 1) * th, cc * tw:(cc + 1) * tw] = tile
    sx, sy = tags[33550][0], tags[33550][1]
    tie = tags[33922]
    if abs(sx - sy) > 1e-12:
        raise ValueError("expected square pixels (true below 50° latitude)")
    return out[:h, :w], tie[4], tie[3], sx


def fetch_tiles(box: dict, cache: Path, get=None) -> dict[tuple[int, int], Path | None]:
    """Download (once) every tile touching `box` into `cache`. A tile that
    does not exist (open sea) maps to None."""
    if get is None:
        import httpx

        def get(url):
            r = httpx.get(url, timeout=120, follow_redirects=True)
            if r.status_code in (403, 404):
                return None
            r.raise_for_status()
            return r.content
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for lat in range(math.floor(box["south"]), math.ceil(box["north"])):
        for lon in range(math.floor(box["west"]), math.ceil(box["east"])):
            name = tile_name(lat, lon)
            p, sea = cache / f"{name}.tif", cache / f"{name}.sea"
            if not p.is_file() and not sea.is_file():
                data = get(TILE_URL.format(name=name))
                if data is None:
                    sea.touch()
                else:
                    p.write_bytes(data)
            out[(lat, lon)] = p if p.is_file() else None
    return out


@dataclass(frozen=True)
class Grid:
    """Heights on a regular lat/lon grid, rows north→south. (lat_top,
    lon_left) is the outer corner of the first pixel."""

    h: np.ndarray
    lat_top: float
    lon_left: float
    step: float

    def centre(self, r: float, c: float) -> tuple[float, float]:
        return self.lat_top - (r + 0.5) * self.step, self.lon_left + (c + 0.5) * self.step


def mosaic(tiles: dict[tuple[int, int], Path | None], box: dict, step: float = STEP_DEG) -> Grid:
    """The tiles cut to `box` (snapped outward to whole pixels); sea and
    no-data are 0 m."""
    per = round(1 / step)
    eps = 1e-6                        # 0.79 × 1200 is 947.9999…, not 948
    r0 = math.floor((math.ceil(box["north"]) - box["north"]) * per + eps)
    top = math.ceil(box["north"]) - r0 / per
    c0 = math.floor((box["west"] - math.floor(box["west"])) * per + eps)
    left = math.floor(box["west"]) + c0 / per
    nr = math.ceil((top - box["south"]) * per - eps)
    nc = math.ceil((box["east"] - left) * per - eps)
    out = np.zeros((nr, nc), dtype="float32")
    for p in tiles.values():
        if p is None:
            continue
        a, ttop, tleft, tstep = read_geotiff(p.read_bytes())
        if round(1 / tstep) != per:
            raise ValueError(f"{p.name}: {tstep}° pixels, expected {step}°")
        # Where this tile's pixels fall in the mosaic.
        rr = round((top - ttop) * per)
        cc = round((tleft - left) * per)
        sr, sc = max(0, -rr), max(0, -cc)
        dr, dc = max(0, rr), max(0, cc)
        hh = min(a.shape[0] - sr, nr - dr)
        ww = min(a.shape[1] - sc, nc - dc)
        if hh > 0 and ww > 0:
            out[dr:dr + hh, dc:dc + ww] = a[sr:sr + hh, sc:sc + ww]
    out[~np.isfinite(out) | (out < -100)] = 0
    return Grid(out, top, left, 1 / per)


# --- WPS geogrid dataset ---------------------------------------------------

def write_wps_dataset(g: Grid, dest: Path, description: str = "Copernicus GLO-90 DSM (3 arc-second)") -> Path:
    """`dest`/index plus one tile, as geogrid reads them: 2-byte signed
    little-endian integers, rows south→north."""
    dest.mkdir(parents=True, exist_ok=True)
    ny, nx = g.h.shape
    lat_sw, lon_sw = g.centre(ny - 1, 0)
    (dest / "index").write_text("\n".join([
        "type = continuous",
        "signed = yes",
        "projection = regular_ll",
        f"dx = {g.step:.10f}",
        f"dy = {g.step:.10f}",
        "known_x = 1.0",
        "known_y = 1.0",
        f"known_lat = {lat_sw:.10f}",
        f"known_lon = {lon_sw:.10f}",
        "wordsize = 2",
        f"tile_x = {nx}",
        f"tile_y = {ny}",
        "tile_z = 1",
        "endian = little",
        'units = "meters MSL"',
        f'description = "{description}"',
        "",
    ]), encoding="utf-8")
    data = np.clip(np.rint(g.h[::-1]), -32768, 32767).astype("<i2")
    tile = dest / f"{1:05d}-{nx:05d}.{1:05d}-{ny:05d}"
    tile.write_bytes(data.tobytes())
    return tile


def patch_geogrid_tbl(text: str, dataset: str = DATASET, rel_dir: str = DATA_DIR, smooth: bool = False) -> str:
    """WPS's GEOGRID.TBL with `dataset` added as a source for HGT_M (cell
    average when it is ≥4× finer than the grid, as for GMTED). With
    smooth=False the HGT_M smoothing pass is dropped too: it takes another
    ~75 m off Nevis at 1 km. Smoothing is per field, not per domain, so this
    applies to every grid geogrid makes with this table. Everything else
    stays as shipped."""
    lines = text.splitlines()
    starts = [k for k, ln in enumerate(lines) if ln.strip().replace(" ", "").startswith("name=")]
    try:
        i = next(k for k in starts if lines[k].strip().replace(" ", "") == "name=HGT_M")
    except StopIteration:
        raise ValueError("GEOGRID.TBL has no HGT_M entry") from None
    end = next((k for k in starts if k > i), len(lines))
    block = lines[i + 1:end]
    if not any(f"{dataset}:" in ln for ln in block):
        indent = "        "
        block = [f"{indent}interp_option = {dataset}:average_gcell(4.0)+four_pt+average_4pt",
                 f"{indent}rel_path = {dataset}:{rel_dir}/", *block]
    if not smooth:
        block = [ln for ln in block if not ln.strip().startswith("smooth_option")]
    lines[i + 1:end] = block
    return "\n".join(lines) + "\n"


def build(geog_dir: Path, tbl_text: str, cache: Path, box: dict = BOX, get=None) -> dict:
    """Everything an experiment needs, inside the WPS geography folder."""
    tiles = fetch_tiles(box, cache, get)
    g = mosaic(tiles, box)
    write_wps_dataset(g, geog_dir / DATA_DIR)
    tbl = geog_dir / TBL_DIR
    tbl.mkdir(parents=True, exist_ok=True)
    (tbl / "GEOGRID.TBL").write_text(patch_geogrid_tbl(tbl_text), encoding="utf-8")
    return {"tiles": sum(p is not None for p in tiles.values()), "shape": g.h.shape,
            "max_m": float(g.h.max()), "dir": str(geog_dir / DATA_DIR)}


# --- checking geogrid's output -------------------------------------------

def peaks(hgt: np.ndarray, lat: np.ndarray, lon: np.ndarray, radius_km: float = 6.0) -> list[dict]:
    """The highest grid cell within `radius_km` of each real summit that the
    grid covers."""
    out = []
    for name, plat, plon, real in PEAKS:
        dy = (lat - plat) * 111.2
        dx = (lon - plon) * 111.2 * math.cos(math.radians(plat))
        near = dx * dx + dy * dy <= radius_km ** 2
        if not near.any():
            continue
        out.append({"peak": name, "real_m": real, "grid_m": round(float(hgt[near].max())),
                    "share": round(float(hgt[near].max()) / real, 2)})
    return out


def geo_em_peaks(path: Path) -> list[dict]:
    from .ncio import NcFile

    with NcFile(path) as f:
        return peaks(np.asarray(f["HGT_M"])[0], np.asarray(f["XLAT_M"])[0], np.asarray(f["XLONG_M"])[0])
