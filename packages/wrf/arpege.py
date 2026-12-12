"""ARPEGE 0.25° boundary files for one cycle, cut to the outer domain.

ARPEGE is Météo-France's global model. Its open data comes in packets of
24-ish hours (IP1: pressure levels, SP1/SP2: surface), each one global
GRIB2 file of a few hundred MB to 2.5 GB, packed with CCSDS compression,
which WPS's ungrib may not read. So, like the AROME logger:

1. walk each packet's message headers with small HTTP range reads (a GRIB2
   message says its own length in its first 16 bytes),
2. download only the messages a WRF run needs (3-hourly, levels from 1000 to
   50 hPa, the fields in VTABLE), merging neighbours into one read,
3. cut each to the box around the outer domain and re-pack it with simple
   packing, which every ungrib reads,
4. write one GRIB2 file per lead time (arpege.t00z.f006.grib2, a few MB).

Soil is not taken from ARPEGE (two layers of soil water in local codes, no
deep soil temperature): the runner takes it from GFS through a second ungrib
pass (vtables.GFS_SOIL). The grids are cut to the same box as the GFS files
so metgrid's land masks line up.
"""

from __future__ import annotations

import logging
import struct
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np

from .config import Arpege
from .gfs import is_whole_grib, leads

log = logging.getLogger(__name__)

HEADER_BYTES = 2048
# Neighbouring wanted messages are read together up to this size.
MAX_READ = 64 << 20
BITS_PER_VALUE = 24

# Packets and the lead hours each covers (from the store, 2026-12-07).
RANGES = [(0, 24, "000H024H"), (25, 48, "025H048H"), (49, 72, "049H072H"), (73, 102, "073H102H")]


@dataclass(frozen=True)
class Field:
    packet: str
    discipline: int
    category: int
    number: int
    level_type: int
    level: float | None = None        # None: every level (pressure levels)
    static: bool = False              # only at 0 h; copied to every lead time


# The fields WRF needs, as these files encode them (read 2026-12-07). The
# names ungrib gives them are in vtables.ARPEGE.
FIELDS = [
    Field("IP1", 0, 0, 0, 100),               # temperature
    Field("IP1", 0, 1, 1, 100),               # relative humidity
    Field("IP1", 0, 2, 2, 100),               # u
    Field("IP1", 0, 2, 3, 100),               # v
    Field("IP1", 0, 3, 4, 100),               # geopotential (ungrib makes height)
    Field("SP1", 0, 3, 1, 101),               # mean sea-level pressure
    Field("SP1", 0, 0, 0, 103, 2),            # 2 m temperature
    Field("SP1", 0, 1, 1, 103, 2),            # 2 m relative humidity
    Field("SP1", 0, 2, 2, 103, 10),           # 10 m u
    Field("SP1", 0, 2, 3, 103, 10),           # 10 m v
    Field("SP2", 0, 3, 0, 1),                 # surface pressure
    Field("SP2", 0, 0, 0, 1),                 # skin (sea surface) temperature
    Field("SP2", 0, 3, 6, 1, static=True),    # model terrain height
]
PACKETS = sorted({f.packet for f in FIELDS})


@dataclass(frozen=True)
class Header:
    offset: int
    length: int
    discipline: int
    category: int
    number: int
    hour: int
    level_type: int
    level: float


def iso(cycle: datetime) -> str:
    return cycle.strftime("%Y-%m-%dT%H:%M:%SZ")


def range_for(lead: int) -> str:
    for lo, hi, name in RANGES:
        if lo <= lead <= hi:
            return name
    raise ValueError(f"ARPEGE has no lead {lead} h in the open packets (0–102 h)")


def file_key(cycle: datetime, packet: str, rng: str) -> str:
    return f"pnt/{iso(cycle)}/arpege/025/{packet}/arpege__025__{packet}__{rng}__{iso(cycle)}.grib2"


def file_name(cycle: datetime, lead: int) -> str:
    return f"arpege.t{cycle:%H}z.f{lead:03d}.grib2"


_UNIT_HOURS = {0: 1 / 60, 1: 1, 2: 24, 10: 3, 11: 6, 12: 12, 13: 1 / 3600}


def parse_header(buf: bytes, offset: int = 0) -> Header | None:
    """Field, level and lead hour of one GRIB2 message from its first bytes
    (product template 4.0 or 4.8: the fields read here sit at the same place
    in both). None if this is not a GRIB2 message start or section 4 is not
    in the buffer."""
    if len(buf) < 16 or buf[:4] != b"GRIB" or buf[7] != 2:
        return None
    length = struct.unpack(">Q", buf[8:16])[0]
    pos = 16
    while pos + 5 <= len(buf):
        sec_len = struct.unpack(">I", buf[pos:pos + 4])[0]
        if buf[pos + 4] == 4:
            if pos + 34 > len(buf):
                return None
            unit = buf[pos + 17]
            fc = struct.unpack(">I", buf[pos + 18:pos + 22])[0]
            scale = buf[pos + 23]
            raw = struct.unpack(">I", buf[pos + 24:pos + 28])[0]
            level = float(raw) / 10 ** scale if scale < 128 else float(raw)
            return Header(offset, length, buf[6], buf[pos + 9], buf[pos + 10],
                          round(fc * _UNIT_HOURS.get(unit, 1)), buf[pos + 22], level)
        if sec_len < 5:
            return None
        pos += sec_len
    return None


def wanted(h: Header, packet: str, hours: set[int], min_pressure_pa: int) -> Field | None:
    for f in FIELDS:
        if (f.packet, f.discipline, f.category, f.number, f.level_type) != (
                packet, h.discipline, h.category, h.number, h.level_type):
            continue
        if f.level is not None and abs(h.level - f.level) > 1e-6:
            continue
        if f.level_type == 100 and h.level < min_pressure_pa:
            continue
        if (h.hour == 0) if f.static else (h.hour in hours):
            return f
    return None


def spans(headers: list[Header], max_read: int = MAX_READ) -> list[tuple[int, int, list[Header]]]:
    """Wanted messages grouped into contiguous reads: (start, end, messages)."""
    out: list[tuple[int, int, list[Header]]] = []
    for h in sorted(headers, key=lambda x: x.offset):
        if out and out[-1][1] == h.offset and h.offset + h.length - out[-1][0] <= max_read:
            s, _, msgs = out[-1]
            out[-1] = (s, h.offset + h.length, [*msgs, h])
        else:
            out.append((h.offset, h.offset + h.length, [h]))
    return out


def grid_box(path: Path) -> dict | None:
    """north/south/west/east (west/east in 0–360) of the first message's
    lat-lon grid, to cut ARPEGE to the same points as the GFS files."""
    import eccodes

    with path.open("rb") as fh:
        h = eccodes.codes_grib_new_from_file(fh)
    if h is None:
        return None
    try:
        g = {k: eccodes.codes_get(h, k) for k in (
            "latitudeOfFirstGridPointInDegrees", "latitudeOfLastGridPointInDegrees",
            "longitudeOfFirstGridPointInDegrees", "longitudeOfLastGridPointInDegrees", "Ni", "Nj")}
    finally:
        eccodes.codes_release(h)
    if g["Ni"] >= 1440:          # a whole global file (the AWS fallback): no box to copy
        return None
    la = (g["latitudeOfFirstGridPointInDegrees"], g["latitudeOfLastGridPointInDegrees"])
    return {"north": max(la), "south": min(la),
            "west": g["longitudeOfFirstGridPointInDegrees"] % 360,
            "east": g["longitudeOfLastGridPointInDegrees"] % 360}


def box_from_bounds(bounds: dict, margin: float) -> dict:
    """The 0.25° points GFS's grib filter returns for the box it is asked
    for (gfs.filter_params): its edges rounded to 0.01°, then the grid
    points inside them."""
    north, south = round(bounds["north"] + margin, 2), round(bounds["south"] - margin, 2)
    west, east = round(bounds["west"] - margin, 2), round(bounds["east"] + margin, 2)
    return {"north": float(np.floor(north * 4) / 4), "south": float(np.ceil(south * 4) / 4),
            "west": float(np.ceil(west * 4) / 4) % 360, "east": float(np.floor(east * 4) / 4) % 360}


def crop(message: bytes, box: dict, hour: int | None = None) -> bytes:
    """One global 0.25° message cut to `box` and re-packed (simple packing),
    optionally stamped with another lead hour (the static terrain)."""
    import eccodes

    h = eccodes.codes_new_from_message(message)
    try:
        ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
        lat1 = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees")
        lon1 = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees")
        d = eccodes.codes_get(h, "iDirectionIncrementInDegrees")
        if eccodes.codes_get(h, "jScansPositively") or abs(lat1 - 90) > 1e-6 or abs(lon1) > 1e-6:
            raise ValueError("ARPEGE grid is not the expected global 90N→90S, 0E→ grid")
        vals = eccodes.codes_get_values(h).reshape(nj, ni)
        j0, j1 = round((90 - box["north"]) / d), round((90 - box["south"]) / d)
        i0, i1 = round(box["west"] / d), round(box["east"] / d)
        cols = np.arange(i0, i1 + 1) % ni if i1 >= i0 else np.r_[np.arange(i0, ni), np.arange(0, i1 + 1)]
        sub = vals[j0:j1 + 1][:, cols]
        c = eccodes.codes_clone(h)
    finally:
        eccodes.codes_release(h)
    try:
        eccodes.codes_set(c, "packingType", "grid_simple")
        for k, v in (("Ni", sub.shape[1]), ("Nj", sub.shape[0]),
                     ("latitudeOfFirstGridPointInDegrees", 90 - j0 * d),
                     ("longitudeOfFirstGridPointInDegrees", (i0 * d) % 360),
                     ("latitudeOfLastGridPointInDegrees", 90 - j1 * d),
                     ("longitudeOfLastGridPointInDegrees", (i1 * d) % 360)):
            eccodes.codes_set(c, k, v)
        if hour is not None:
            eccodes.codes_set(c, "forecastTime", hour)
        eccodes.codes_set(c, "bitsPerValue", BITS_PER_VALUE)
        eccodes.codes_set_values(c, sub.ravel())
        return eccodes.codes_get_message(c)
    finally:
        eccodes.codes_release(c)


class Store:
    def __init__(self, cfg: Arpege, client: httpx.Client, sleep=time.sleep):
        self.cfg, self.client, self.sleep = cfg, client, sleep

    def _get(self, url: str, **kw) -> httpx.Response:
        err = None
        for attempt in range(self.cfg.retries):
            try:
                r = self.client.get(url, **kw)
                r.raise_for_status()
                return r
            except httpx.HTTPError as e:
                err = e
                self.sleep(min(30, 5 * (attempt + 1)))
        raise RuntimeError(f"ARPEGE {url.rsplit('/', 1)[-1]}: {err}")

    def size(self, key: str) -> int:
        """Bytes in the file, from a one-byte read (no HEAD: some stores
        refuse it through proxies)."""
        r = self._get(f"{self.cfg.base_url.rstrip('/')}/{key}", headers={"Range": "bytes=0-0"})
        rng = r.headers.get("content-range", "")
        if "/" not in rng:
            raise RuntimeError(f"ARPEGE {key}: no size in the reply")
        return int(rng.rsplit("/", 1)[1])

    def index(self, key: str) -> list[Header]:
        url = f"{self.cfg.base_url.rstrip('/')}/{key}"
        size, off, out = self.size(key), 0, []
        while off < size:
            r = self._get(url, headers={"Range": f"bytes={off}-{min(off + HEADER_BYTES, size) - 1}"})
            h = parse_header(r.content, off)
            if h is None:
                raise RuntimeError(f"ARPEGE {key}: unreadable GRIB2 header at byte {off}")
            out.append(h)
            off += h.length
        return out

    def read(self, key: str, start: int, end: int) -> bytes:
        r = self._get(f"{self.cfg.base_url.rstrip('/')}/{key}", headers={"Range": f"bytes={start}-{end - 1}"})
        if len(r.content) != end - start:
            raise RuntimeError(f"ARPEGE {key}: short read at {start}")
        return r.content


def fetch(cfg: Arpege, cycle: datetime, lead_hours: int, interval_hours: int, box: dict, dest_dir: Path,
          client: httpx.Client | None = None, sleep=time.sleep) -> list[Path]:
    """One cut-down GRIB2 file per lead time in dest_dir (whole ones already
    there are kept). Raises if any field is missing at any lead: a missing
    boundary time would only fail hours later in real.exe."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    want_leads = leads(lead_hours, interval_hours)
    todo = [h for h in want_leads if not is_whole_grib(dest_dir / file_name(cycle, h))]
    if not todo:
        return [dest_dir / file_name(cycle, h) for h in want_leads]
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": "nevis-forecast-wrf/0.1"}, timeout=cfg.timeout_s)
    store = Store(cfg, client, sleep)
    hours = set(todo)
    files = sorted({(p, range_for(h)) for p in PACKETS for h in todo}
                   | {("SP2", range_for(0))})          # the static terrain lives at 0 h
    try:
        t0 = time.monotonic()
        # Packets walked side by side: the walk is one small read per message.
        # Capped, so a long forecast doesn't start a thread per file.
        with ThreadPoolExecutor(max_workers=max(cfg.workers, min(len(files), 16))) as pool:
            indexes = dict(zip(files, pool.map(lambda pr: store.index(file_key(cycle, *pr)), files)))
        jobs = []
        for (packet, rng), headers in indexes.items():
            sel = [h for h in headers if wanted(h, packet, hours, cfg.min_pressure_pa)]
            jobs += [(packet, rng, s, e, msgs) for s, e, msgs in spans(sel)]
        log.info("ARPEGE %s: %d reads after indexing %d files (%.0f s)", iso(cycle), len(jobs), len(files),
                 time.monotonic() - t0)

        def one(job):
            packet, rng, s, e, msgs = job
            data = store.read(file_key(cycle, packet, rng), s, e)
            out = []
            for h in msgs:
                f = wanted(h, packet, hours, cfg.min_pressure_pa)
                raw = data[h.offset - s:h.offset - s + h.length]
                if f.static:
                    out += [(lead, f, crop(raw, box, hour=lead)) for lead in todo]
                else:
                    out.append((h.hour, f, crop(raw, box)))
            return len(data), out

        by_lead: dict[int, list[tuple[Field, bytes]]] = defaultdict(list)
        got = 0
        with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
            for n, out in pool.map(one, jobs):
                got += n
                for lead, f, msg in out:
                    by_lead[lead].append((f, msg))
        log.info("ARPEGE %s: %.0f MB read in %.0f s", iso(cycle), got / 1e6, time.monotonic() - t0)
        for lead in todo:                  # every lead whole before any is written
            check(by_lead.get(lead, []), lead)
        for lead in todo:
            path = dest_dir / file_name(cycle, lead)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(b"".join(m for _, m in by_lead[lead]))
            tmp.replace(path)
    finally:
        if own:
            client.close()
    return [dest_dir / file_name(cycle, h) for h in want_leads]


def check(items: list[tuple[Field, bytes]], lead: int) -> None:
    counts: dict[Field, int] = defaultdict(int)
    for f, _ in items:
        counts[f] += 1
    missing = [f for f in FIELDS if counts.get(f, 0) == 0]
    if missing:
        raise RuntimeError(f"ARPEGE lead {lead} h: missing {[(f.packet, f.category, f.number) for f in missing]}")
    levels = {counts[f] for f in FIELDS if f.level_type == 100}
    if len(levels) != 1:
        raise RuntimeError(f"ARPEGE lead {lead} h: pressure-level fields have unequal level counts {levels}")
