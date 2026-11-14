"""NOAA MRMS radar rain rate, for sites with weather-radar coverage (Beach).

MRMS (Multi-Radar Multi-Sensor) merges every NEXRAD radar into one 1 km
rain-rate mosaic of the US every 2 minutes, published on the public AWS
bucket `noaa-mrms-pds` about 2.5 minutes after its valid time:

    CONUS/PrecipRate_00.00/YYYYMMDD/MRMS_PrecipRate_00.00_YYYYMMDD-HHMMSS.grib2.gz

Each file is the whole country (~0.5 MB gzipped, GRIB2 with PNG packing,
regular 0.01° grid from 54.995 N / 129.995 W, north to south). It is read
whole, cut to the domain and averaged onto the domain grid. −3 means no
radar coverage there and becomes missing; values are mm/h.

This is a measurement, unlike the GOES infrared proxy: the nowcast built on
it extrapolates observed rain, the way pysteps was designed to work.
"""

from __future__ import annotations

import gzip
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np

from .geo import Grid

_NAME = re.compile(r"MRMS_(?P<product>[A-Za-z]+)_(?P<level>\d\d\.\d\d)_(?P<d>\d{8})-(?P<t>\d{6})\.grib2\.gz$")


@dataclass(frozen=True)
class RadarRef:
    key: str
    scan_start: datetime          # the mosaic's valid time
    size: int | None = None
    satellite: str = "MRMS"       # stored in goes_frame.satellite
    band: int = 0                 # radar has no band; 0 keeps it apart from GOES rows

    @classmethod
    def from_key(cls, key: str, size: int | None = None) -> "RadarRef | None":
        m = _NAME.search(key)
        if not m:
            return None
        t = datetime.strptime(m["d"] + m["t"], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        return cls(key, t, size)


@dataclass
class RadarFrame:
    ref: RadarRef
    time: datetime
    tb: np.ndarray                # rain rate, mm/h, on the domain grid (named like a GOES Frame's)
    bytes_read: int
    read_seconds: float
    meta: dict

    @property
    def valid_fraction(self) -> float:
        return float(np.isfinite(self.tb).mean())


def decode(raw: bytes) -> tuple[np.ndarray, float, float, float]:
    """(values north→south × west→east, lat of row 0, lon of col 0, step)."""
    import eccodes

    g = eccodes.codes_new_from_message(raw)
    try:
        ni, nj = eccodes.codes_get(g, "Ni"), eccodes.codes_get(g, "Nj")
        lat0 = eccodes.codes_get(g, "latitudeOfFirstGridPointInDegrees")
        lon0 = eccodes.codes_get(g, "longitudeOfFirstGridPointInDegrees")
        step = eccodes.codes_get(g, "iDirectionIncrementInDegrees")
        north_first = not eccodes.codes_get(g, "jScansPositively")
        v = eccodes.codes_get_values(g).reshape(nj, ni)
    finally:
        eccodes.codes_release(g)
    if lon0 > 180:
        lon0 -= 360
    if not north_first:
        v, lat0 = v[::-1], lat0 + step * (nj - 1)
    return v, float(lat0), float(lon0), float(step)


def to_grid(v: np.ndarray, lat0: float, lon0: float, step: float, grid: Grid) -> np.ndarray:
    """Average the native cells falling in each target cell; missing (< 0)
    cells are left out, and a target cell with none is missing."""
    k = max(1, int(round(grid.step_deg / step)))
    out = np.full(grid.shape, np.nan, dtype="float32")
    for i, la in enumerate(grid.lats):
        r = int(round((lat0 - (la + grid.step_deg / 2)) / step))
        if r < 0 or r + k > v.shape[0]:
            continue
        rows = v[r:r + k]
        c0 = np.round((grid.lons - grid.step_deg / 2 - lon0) / step).astype(int)
        ok = (c0 >= 0) & (c0 + k <= v.shape[1])
        for j in np.flatnonzero(ok):
            block = rows[:, c0[j]:c0[j] + k]
            good = block[block >= 0]
            if good.size:
                out[i, j] = float(good.mean())
    return out


class MrmsSource:
    """Same interface as the GOES sources (list_frames, read, name)."""

    def __init__(self, bucket_url: str = "https://noaa-mrms-pds.s3.amazonaws.com",
                 product: str = "CONUS/PrecipRate_00.00", client: httpx.Client | None = None):
        self.bucket_url = bucket_url.rstrip("/")
        self.product = product.strip("/")
        self.c = client or httpx.Client(timeout=60, headers={"User-Agent": "nevis-forecast/0.3"})
        self.name = "s3:noaa-mrms-pds"

    def list_frames(self, start: datetime, end: datetime) -> list[RadarRef]:
        out = []
        day = start.date()
        while day <= end.date():
            token = None
            while True:
                params = {"list-type": "2", "prefix": f"{self.product}/{day:%Y%m%d}/",
                          # Skip straight to `start` within the day (keys sort by time).
                          "start-after": (f"{self.product}/{day:%Y%m%d}/MRMS_{self.product.split('/')[-1]}_"
                                          f"{start - timedelta(seconds=1):%Y%m%d-%H%M%S}.grib2.gz")
                          if day == start.date() else ""}
                if token:
                    params["continuation-token"] = token
                r = self.c.get(self.bucket_url + "/", params={k: v for k, v in params.items() if v})
                r.raise_for_status()
                root = ET.fromstring(r.content)
                ns = {"s": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
                q = (lambda t: f"s:{t}") if ns else (lambda t: t)
                for c in root.findall(q("Contents"), ns):
                    ref = RadarRef.from_key(c.findtext(q("Key"), "", ns), int(c.findtext(q("Size"), "0", ns)))
                    if ref and start <= ref.scan_start <= end:
                        out.append(ref)
                if root.findtext(q("IsTruncated"), "false", ns) != "true":
                    break
                token = root.findtext(q("NextContinuationToken"), None, ns)
            day += timedelta(days=1)
        return sorted(out, key=lambda r: r.scan_start)

    def read(self, ref: RadarRef, grid: Grid) -> RadarFrame:
        t0 = time.monotonic()
        r = self.c.get(f"{self.bucket_url}/{ref.key}")
        r.raise_for_status()
        return frame_from_bytes(ref, r.content, grid, time.monotonic() - t0)


def frame_from_bytes(ref: RadarRef, gz: bytes, grid: Grid, fetch_s: float = 0.0) -> RadarFrame:
    t0 = time.monotonic()
    v, lat0, lon0, step = decode(gzip.decompress(gz))
    rate = to_grid(v, lat0, lon0, step, grid)
    return RadarFrame(ref, ref.scan_start, rate, len(gz), fetch_s + time.monotonic() - t0, {"step_native": step})


class LocalMrmsSource:
    """MRMS files already on disk (test fixtures)."""

    def __init__(self, path):
        from pathlib import Path

        self.path = Path(path)
        self.name = f"dir:{self.path}"

    def list_frames(self, start: datetime, end: datetime) -> list[RadarRef]:
        refs = [RadarRef.from_key(p.name, p.stat().st_size) for p in self.path.glob("*.grib2.gz")]
        return sorted((r for r in refs if r and start <= r.scan_start <= end), key=lambda r: r.scan_start)

    def read(self, ref: RadarRef, grid: Grid) -> RadarFrame:
        return frame_from_bytes(ref, (self.path / ref.key).read_bytes(), grid)
