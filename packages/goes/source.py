"""Where GOES frames come from.

`FrameSource` is the seam the plan (§9) asks for: today frames come from
NOAA's public S3 bucket over the internet (`S3Source`); a later HRIT receiver
at Figtree is another implementation reading locally received files, and the
nowcast code does not change. `LocalDirSource` reads files from a directory
and is also how the tests replay recorded frames offline.

Bandwidth is a first-class constraint. A full-disk band-13 file is ~23 MB,
but it is HDF5 with row-band chunks (24 × 5424), so reading only the domain's
rows over HTTP range requests costs ~1.3 MB. Every frame records the bytes it
actually pulled.
"""

from __future__ import annotations

import io
import logging
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

import h5py
import httpx
import numpy as np

from .geo import AxisScale, GeosProjection, Grid, plan_subset, resample

log = logging.getLogger(__name__)

# Full-disk N/S scan-angle extent of the ABI fixed grid (PUG vol. 3).
FULL_DISK_Y_RAD = 0.151872

_NAME = re.compile(
    r"OR_(?P<product>ABI-L2-CMIP[FCM]\d?)-M(?P<mode>\d)C(?P<band>\d{2})_G(?P<sat>\d{2})"
    r"_s(?P<s>\d{14})_e(?P<e>\d{14})_c(?P<c>\d{14})\.nc$"
)


def _goes_time(s: str) -> datetime:
    """`YYYYJJJHHMMSSt` (day of year, tenths of a second)."""
    base = datetime.strptime(s[:13], "%Y%j%H%M%S").replace(tzinfo=timezone.utc)
    return base + timedelta(milliseconds=100 * int(s[13]))


@dataclass(frozen=True)
class FrameRef:
    key: str
    scan_start: datetime
    scan_end: datetime
    band: int
    satellite: str
    size: int | None = None

    @classmethod
    def from_name(cls, key: str, size: int | None = None) -> "FrameRef | None":
        m = _NAME.search(key)
        if not m:
            return None
        return cls(key, _goes_time(m["s"]), _goes_time(m["e"]), int(m["band"]), f"G{m['sat']}", size)


@dataclass
class Frame:
    ref: FrameRef
    time: datetime            # when the scan crossed the domain (see read_cmi)
    tb: np.ndarray            # the band's value on the Grid: brightness temperature (K) for IR,
                              # reflectance factor (0–1) for visible; NaN = missing
    bytes_read: int
    read_seconds: float
    projection: GeosProjection
    meta: dict = field(default_factory=dict)

    @property
    def valid_fraction(self) -> float:
        return float(np.isfinite(self.tb).mean())


class FrameSource(Protocol):
    name: str

    def list_frames(self, start: datetime, end: datetime) -> list[FrameRef]: ...

    def read(self, ref: FrameRef, grid: Grid) -> Frame: ...


def read_cmi(fileobj, ref: FrameRef, grid: Grid, bytes_counter=lambda: 0) -> Frame:
    """Read the domain from an ABI L2 CMIP file (any file-like object h5py
    accepts) and resample it to `grid`."""
    t0 = time.monotonic()
    with h5py.File(fileobj, "r") as h:
        proj = GeosProjection.from_attrs(h["goes_imager_projection"].attrs)
        x, y, cmi = h["x"], h["y"], h["CMI"]
        xs = AxisScale(float(np.ravel(x.attrs["scale_factor"])[0]), float(np.ravel(x.attrs["add_offset"])[0]), x.shape[0])
        ys = AxisScale(float(np.ravel(y.attrs["scale_factor"])[0]), float(np.ravel(y.attrs["add_offset"])[0]), y.shape[0])
        sub = plan_subset(proj, xs, ys, grid)
        raw = cmi[sub.row0:sub.row1, sub.col0:sub.col1]
        sf = float(np.ravel(cmi.attrs["scale_factor"])[0])
        ao = float(np.ravel(cmi.attrs["add_offset"])[0])
        fill = np.ravel(cmi.attrs.get("_FillValue", [-1]))[0]
        block = np.where(raw == fill, np.nan, raw.astype("float64") * sf + ao)
        if "DQF" in h:
            dqf = h["DQF"][sub.row0:sub.row1, sub.col0:sub.col1]
            block = np.where(dqf > 1, np.nan, block)  # 0 good, 1 conditionally usable
        y_mid = ys.offset + ys.scale * (sub.row0 + sub.row1) / 2
    tb = resample(block, sub)
    # A full-disk scan sweeps north to south over ~10 min. Time-stamp the
    # frame by when the scan reached this domain, not the scan start, so the
    # motion field sees the true interval between frames. Worked out from the
    # scan angle, so a cut-down fixture file gets the same time as the
    # full-disk original.
    # Sector files (CONUS, ~2.5 min) are short enough to time at mid-scan.
    if "CMIPF" in ref.key:
        frac = min(max((FULL_DISK_Y_RAD - y_mid) / (2 * FULL_DISK_Y_RAD), 0.0), 1.0)
    else:
        frac = 0.5
    t = ref.scan_start + (ref.scan_end - ref.scan_start) * frac
    return Frame(ref, t, tb, bytes_counter(), time.monotonic() - t0, proj,
                 {"rows": [sub.row0, sub.row1], "cols": [sub.col0, sub.col1]})


class RangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests, block-cached.
    h5py reads only the chunks it needs through it."""

    def __init__(self, client: httpx.Client, url: str, size: int | None = None, block: int = 256 * 1024):
        super().__init__()
        self.c, self.url, self.block = client, url, block
        self.pos, self.cache, self.bytes, self.requests = 0, {}, 0, 0
        if size is None:
            r = client.head(url)
            r.raise_for_status()
            size = int(r.headers["content-length"])
        self.size = size

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _blk(self, i: int) -> bytes:
        if i not in self.cache:
            a = i * self.block
            b = min(a + self.block, self.size) - 1
            r = self.c.get(self.url, headers={"Range": f"bytes={a}-{b}"})
            r.raise_for_status()
            self.cache[i] = r.content
            self.bytes += len(r.content)
            self.requests += 1
        return self.cache[i]

    def readinto(self, buf) -> int:
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        out = bytearray()
        while len(out) < n:
            i, o = divmod(self.pos + len(out), self.block)
            chunk = self._blk(i)[o:o + n - len(out)]
            if not chunk:
                break
            out += chunk
        buf[:len(out)] = out
        self.pos += len(out)
        return len(out)


class S3Source:
    """NOAA's anonymous public bucket over plain HTTPS (no AWS SDK)."""

    def __init__(self, bucket_url: str, product: str, band: int, client: httpx.Client | None = None):
        self.bucket_url = bucket_url.rstrip("/")
        self.product, self.band = product, band
        self.c = client or httpx.Client(timeout=30, headers={"User-Agent": "nevis-forecast/0.2"})
        self.name = f"s3:{self.bucket_url.split('//')[-1].split('.')[0]}"

    def _list_prefix(self, prefix: str) -> Iterator[tuple[str, int]]:
        token = None
        while True:
            params = {"list-type": "2", "prefix": prefix}
            if token:
                params["continuation-token"] = token
            r = self.c.get(self.bucket_url + "/", params=params)
            r.raise_for_status()
            root = ET.fromstring(r.content)
            ns = {"s": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
            q = (lambda t: f"s:{t}") if ns else (lambda t: t)
            for c in root.findall(q("Contents"), ns):
                yield c.findtext(q("Key"), "", ns), int(c.findtext(q("Size"), "0", ns))
            if root.findtext(q("IsTruncated"), "false", ns) != "true":
                return
            token = root.findtext(q("NextContinuationToken"), None, ns)

    def list_frames(self, start: datetime, end: datetime) -> list[FrameRef]:
        out = []
        h = start.replace(minute=0, second=0, microsecond=0)
        while h <= end:
            prefix = f"{self.product}/{h:%Y}/{h:%j}/{h:%H}/"
            for key, size in self._list_prefix(prefix):
                ref = FrameRef.from_name(key, size)
                if ref and ref.band == self.band and start <= ref.scan_start <= end:
                    out.append(ref)
            h += timedelta(hours=1)
        return sorted(out, key=lambda r: r.scan_start)

    def read(self, ref: FrameRef, grid: Grid) -> Frame:
        with RangeFile(self.c, f"{self.bucket_url}/{ref.key}", ref.size) as f:
            frame = read_cmi(f, ref, grid, lambda: f.bytes)
            frame.meta["requests"] = f.requests
        return frame


class LocalDirSource:
    """Frames already on disk: recorded test fixtures today, HRIT-received
    files later (§9). Same file format, same code path after the open."""

    def __init__(self, path: str | Path, band: int = 13):
        self.path, self.band = Path(path), band
        self.name = f"dir:{self.path}"

    def list_frames(self, start: datetime, end: datetime) -> list[FrameRef]:
        refs = []
        for p in self.path.rglob("*.nc"):
            ref = FrameRef.from_name(str(p.relative_to(self.path)).replace("\\", "/"), p.stat().st_size)
            if ref and ref.band == self.band and start <= ref.scan_start <= end:
                refs.append(ref)
        return sorted(refs, key=lambda r: r.scan_start)

    def read(self, ref: FrameRef, grid: Grid) -> Frame:
        p = self.path / ref.key
        with open(p, "rb") as f:
            return read_cmi(f, ref, grid, lambda: p.stat().st_size)
