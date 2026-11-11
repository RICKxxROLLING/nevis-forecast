"""Log Météo-France AROME Outre-Mer Antilles, the regional model that sees
Nevis as land.

AROME-OM Antilles runs at 0.025° (~2.5 km), convection-permitting, four times
a day (00/06/12/18 UTC) to 48 h, published ~6.5–7 h after each run starts, over 9.7–22.9 °N, 75.3–51.7 °W. Its terrain
puts 123 m under the house and 488 m under ISAINT9262, where the global
models see one 763 m cell, or ocean. It is published as open data
(Licence Ouverte 2.0) in a public object store, no key needed:

    {base}/pnt/{run}/arome-om/ANTIL/0025/SP1/arome-om-ANTIL__0025__SP1__{HHH}H__{run}.grib2

Bandwidth: SP1 is ~5 MB per lead hour, but each file is a sequence of GRIB2
messages, and the rain field is one of them (110 KB at 3 h, ~330 KB by 24 h
as the accumulation gains structure). So we read each message's first
kilobyte over HTTP range requests to find it, then fetch only that: measured
15 MB per run (2026-11-11), instead of ~240 MB for the whole package.

This is a candidate, logged and scored like the Open-Meteo models: a run is
stored once, when it is complete, with `fetched_at` as its issue time and
`model_init_time` as the run. Whether it beats the global models at Nevis is
what decides if a home-run 1 km model (Phase 3) is worth building at all.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import math
import struct
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np

from nevis_forecast.config import Arome, Site
from nevis_forecast.timeutil import utcnow

from .openmeteo import FetchedRun

log = logging.getLogger(__name__)

PROVIDER = "meteo-france"
HEADER_BYTES = 1024
# A run is stored only if at least this share of its values could be read.
MIN_COMPLETE = 0.9


@dataclass(frozen=True)
class Param:
    """How to find a field in the files and turn it into our variable."""

    short_name: str
    discipline: int
    category: int
    number: int
    accumulated: bool = False
    scale: float = 1.0
    offset: float = 0.0


# (discipline, category, number) as these files encode them, read from SP1
# on 2026-11-11. Météo-France puts accumulated total precipitation at 0/1/52,
# not the WMO 0/1/8 — so every decoded field is also checked by short name.
PARAMS = {
    "tp": Param("tp", 0, 1, 52, accumulated=True),           # kg m-2 = mm, from run start
    "2t": Param("2t", 0, 0, 0, offset=-273.15),              # K → °C
    "2r": Param("2r", 0, 1, 1),                              # %
    "prmsl": Param("prmsl", 0, 3, 1, scale=0.01),            # Pa → hPa
    "10si": Param("10si", 0, 2, 1),                          # m/s
    "10wdir": Param("10wdir", 0, 2, 0),                      # degrees
}


def run_id(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def file_key(cfg: Arome, run: datetime, hour: int) -> str:
    r = run_id(run)
    return (f"pnt/{r}/arome-om/{cfg.domain}/{cfg.resolution}/{cfg.package}/"
            f"arome-om-{cfg.domain}__{cfg.resolution}__{cfg.package}__{hour:03d}H__{r}.grib2")


def candidate_runs(cfg: Arome, now: datetime) -> list[datetime]:
    """Run times not older than max_run_age_hours, newest first."""
    out = []
    t = now.replace(minute=0, second=0, microsecond=0)
    for _ in range(int(cfg.max_run_age_hours) + 1):
        if t.hour in cfg.run_hours:
            out.append(t)
        t -= timedelta(hours=1)
    return out


def list_files(client: httpx.Client, cfg: Arome, run: datetime) -> dict[int, int]:
    """Lead hour → file size, for the run's files present in the store."""
    prefix = file_key(cfg, run, 0).rsplit("/", 1)[0] + "/"
    out: dict[int, int] = {}
    token = None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        r = client.get(cfg.base_url.rstrip("/") + "/", params=params, timeout=30)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
        for c in root.iter(f"{ns}Contents"):
            key = c.findtext(f"{ns}Key", "")
            try:
                hour = int(key.rsplit("__", 2)[-2].rstrip("H"))
            except (ValueError, IndexError):
                continue
            out[hour] = int(c.findtext(f"{ns}Size", "0"))
        if root.findtext(f"{ns}IsTruncated", "false") != "true":
            return out
        token = root.findtext(f"{ns}NextContinuationToken")


def parse_header(buf: bytes) -> dict | None:
    """Discipline, category, number and total length of a GRIB2 message, from
    its first bytes. None if the buffer is not a GRIB2 message start or
    does not reach section 4."""
    if len(buf) < 16 or buf[:4] != b"GRIB" or buf[7] != 2:
        return None
    out = {"discipline": buf[6], "length": struct.unpack(">Q", buf[8:16])[0]}
    pos = 16
    while pos + 5 <= len(buf):
        sec_len = struct.unpack(">I", buf[pos:pos + 4])[0]
        sec_num = buf[pos + 4]
        if sec_num == 4:
            if pos + 11 > len(buf):
                return None
            out["category"], out["number"] = buf[pos + 9], buf[pos + 10]
            return out
        if sec_len < 5:
            return None
        pos += sec_len
    return None


def find_messages(client: httpx.Client, url: str, size: int, wanted: dict[tuple[int, int, int], str]) -> dict[str, tuple[int, int]]:
    """short name → (offset, length) for the wanted fields in one file."""
    found: dict[str, tuple[int, int]] = {}
    offset = 0
    while offset < size and len(found) < len(wanted):
        r = client.get(url, headers={"Range": f"bytes={offset}-{min(offset + HEADER_BYTES, size) - 1}"}, timeout=30)
        r.raise_for_status()
        h = parse_header(r.content)
        if h is None:
            raise ValueError(f"unreadable GRIB2 header at byte {offset} of {url.rsplit('/', 1)[-1]}")
        name = wanted.get((h["discipline"], h["category"], h["number"]))
        if name and name not in found:
            found[name] = (offset, h["length"])
        offset += h["length"]
    return found


def nearest_index(lat1: float, lon1: float, di: float, dj: float, j_positive: bool, lat: float, lon: float) -> tuple[int, int]:
    lon360 = lon % 360 if lon1 > 180 else lon
    row = round((lat - lat1) / dj) if j_positive else round((lat1 - lat) / dj)
    col = round((lon360 - lon1) / di)
    return int(row), int(col)


def decode_points(message: bytes, points: dict[str, tuple[float, float]]) -> tuple[dict[str, float | None], dict]:
    """Values at the grid points nearest each (lat, lon), and the grid."""
    import eccodes

    h = eccodes.codes_new_from_message(message)
    try:
        g = {k: eccodes.codes_get(h, k) for k in (
            "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees",
            "iDirectionIncrementInDegrees", "jDirectionIncrementInDegrees", "Ni", "Nj", "jScansPositively")}
        short = eccodes.codes_get(h, "shortName")
        vals = eccodes.codes_get_values(h).reshape(g["Nj"], g["Ni"])
        miss = eccodes.codes_get(h, "missingValue") if eccodes.codes_get(h, "bitmapPresent") else None
    finally:
        eccodes.codes_release(h)
    out = {}
    for name, (la, lo) in points.items():
        r, c = nearest_index(g["latitudeOfFirstGridPointInDegrees"], g["longitudeOfFirstGridPointInDegrees"],
                             g["iDirectionIncrementInDegrees"], g["jDirectionIncrementInDegrees"],
                             bool(g["jScansPositively"]), la, lo)
        if not (0 <= r < g["Nj"] and 0 <= c < g["Ni"]):
            raise ValueError(f"point {name} ({la}, {lo}) is outside the AROME domain")
        v = float(vals[r, c])
        out[name] = None if (miss is not None and v == miss) or not math.isfinite(v) else v
    g["shortName"] = short
    return out, g


def grid_point(g: dict, lat: float, lon: float) -> tuple[float, float]:
    r, c = nearest_index(g["latitudeOfFirstGridPointInDegrees"], g["longitudeOfFirstGridPointInDegrees"],
                         g["iDirectionIncrementInDegrees"], g["jDirectionIncrementInDegrees"],
                         bool(g["jScansPositively"]), lat, lon)
    sign = 1 if g["jScansPositively"] else -1
    glat = g["latitudeOfFirstGridPointInDegrees"] + sign * r * g["jDirectionIncrementInDegrees"]
    glon = g["longitudeOfFirstGridPointInDegrees"] + c * g["iDirectionIncrementInDegrees"]
    return round(glat, 4), round(glon - 360 if glon > 180 else glon, 4)


def deaccumulate(acc: dict[int, float | None], hours: list[int]) -> dict[int, float | None]:
    """Hourly amounts from totals since run start. An hour is None unless
    both its own and the previous total are known, so a missing file never
    turns two hours of rain into one."""
    out = {}
    for h in hours:
        a, b = acc.get(h), (0.0 if h == 1 else acc.get(h - 1))
        out[h] = None if a is None or b is None else max(a - b, 0.0)
    return out


def grid_elevation(client: httpx.Client, cfg: Arome, lat: float, lon: float, cache_dir: Path | None) -> float | None:
    """Model terrain height at the point, from the constants file (cached)."""
    try:
        path = (cache_dir / "arome_constants.grib2") if cache_dir else None
        if path and path.exists():
            data = path.read_bytes()
        else:
            r = client.get(cfg.constants_url, timeout=60, follow_redirects=True)
            r.raise_for_status()
            data = r.content
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        import eccodes

        pos = 0
        while pos < len(data):
            h = parse_header(data[pos:pos + HEADER_BYTES])
            if h is None:
                break
            msg = data[pos:pos + h["length"]]
            hh = eccodes.codes_new_from_message(msg)
            try:
                short = eccodes.codes_get(hh, "shortName")
            finally:
                eccodes.codes_release(hh)
            if short in ("h", "orog", "z"):
                vals, _ = decode_points(msg, {"p": (lat, lon)})
                return None if vals["p"] is None else round(vals["p"], 1)
            pos += h["length"]
    except Exception as e:  # metadata only; never block the forecast
        log.info("AROME terrain height unavailable: %s", e)
    return None


def fetch_run(client: httpx.Client, cfg: Arome, site: Site, run: datetime, files: dict[int, int],
              fetched_at: datetime | None = None, cache_dir: Path | None = None) -> FetchedRun:
    fetched_at = fetched_at or utcnow()
    point = {"site": (site.latitude, site.longitude)}
    params = {var: PARAMS[name] for var, name in cfg.variables.items()}
    wanted = {(p.discipline, p.category, p.number): p.short_name for p in params.values()}
    hours = list(range(1, cfg.max_lead_h + 1))
    raw: dict[str, dict[int, float | None]] = {v: {} for v in params}
    digest = hashlib.sha256()
    grid: dict = {}
    problems: list[str] = []
    base = cfg.base_url.rstrip("/")

    def one(hour: int):
        if hour not in files:
            return hour, None, "missing file"
        url = f"{base}/{file_key(cfg, run, hour)}"
        try:
            locs = find_messages(client, url, files[hour], wanted)
            got = {}
            for short, (off, length) in locs.items():
                r = client.get(url, headers={"Range": f"bytes={off}-{off + length - 1}"}, timeout=60)
                r.raise_for_status()
                vals, g = decode_points(r.content, point)
                if g["shortName"] != short:
                    raise ValueError(f"expected {short}, file has {g['shortName']} at that code")
                got[short] = (vals["site"], g, hashlib.sha256(r.content).hexdigest())
            return hour, got, None
        except Exception as e:  # one bad hour is recorded as missing, not fatal
            return hour, None, str(e)

    with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        results = sorted(pool.map(one, hours), key=lambda x: x[0])
    by_short = {p.short_name: var for var, p in params.items()}
    for hour, got, err in results:
        if err:
            problems.append(f"{hour:03d}H: {err}")
            continue
        for short, (val, g, sha) in got.items():
            var = by_short[short]
            p = params[var]
            raw[var][hour] = None if val is None else val * p.scale + p.offset
            digest.update(sha.encode())
            grid = grid or g
        for short in by_short:
            if short not in got:
                problems.append(f"{hour:03d}H: no {short} message")

    values: list[tuple[str, datetime, float | None]] = []
    for var, p in params.items():
        series = deaccumulate(raw[var], hours) if p.accumulated else {h: raw[var].get(h) for h in hours}
        for h in hours:
            v = series.get(h)
            values.append((var, run + timedelta(hours=h), None if v is None else round(v, 3)))
    if problems:
        log.warning("AROME %s: %d problem(s), e.g. %s", run_id(run), len(problems), problems[:3])
    glat, glon = grid_point(grid, site.latitude, site.longitude) if grid else (None, None)
    record = {"run": run_id(run), "point": [site.latitude, site.longitude], "problems": problems,
              "values": [[v, t.isoformat(), x] for v, t, x in values]}
    run_row = {
        "provider": PROVIDER,
        "model": cfg.model,
        "latitude": site.latitude,
        "longitude": site.longitude,
        "fetched_at": fetched_at,
        "model_init_time": run,
        "grid_latitude": glat,
        "grid_longitude": glon,
        "grid_elevation": grid_elevation(client, cfg, site.latitude, site.longitude, cache_dir),
        "response_sha256": digest.hexdigest(),
        # The point values we extracted, gzipped JSON. The GRIB fields
        # themselves are not kept: ~6 MB per run, and re-downloadable for a
        # while from the store.
        "raw_gz": gzip.compress(json.dumps(record).encode()),
    }
    return FetchedRun(run=run_row, values=values)


def complete(cfg: Arome, files: dict[int, int]) -> bool:
    return all(h in files for h in range(1, cfg.max_lead_h + 1))


def log_arome(cfg: Arome, site: Site, db, client: httpx.Client | None = None, now: datetime | None = None,
              cache_dir: Path | None = None) -> dict:
    """Store the newest complete run not yet stored. Older runs are never
    back-filled: fetched now they would be stale forecasts with the wrong
    issue time."""
    now = now or utcnow()
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": "nevis-forecast/0.3"}, timeout=30)
    try:
        for run in candidate_runs(cfg, now):
            if db.has_run(cfg.model, run):
                log.info("AROME %s already stored; nothing newer published yet", run_id(run))
                return {"status": "current", "run": run_id(run)}
            files = list_files(client, cfg, run)
            if not files:
                continue
            if not complete(cfg, files):
                missing = [h for h in range(1, cfg.max_lead_h + 1) if h not in files]
                log.info("AROME %s still arriving: %d of %d hours missing", run_id(run), len(missing), cfg.max_lead_h)
                # Do not fall back to an older run: wait for this one.
                return {"status": "waiting", "run": run_id(run), "missing_hours": len(missing)}
            fr = fetch_run(client, cfg, site, run, files, now.replace(microsecond=0), cache_dir)
            n_ok = sum(1 for v in fr.values if v[2] is not None)
            if n_ok < MIN_COMPLETE * len(fr.values):
                # Not stored: an empty or holed run would be scored as a
                # forecast of no rain. Retried at the next check.
                log.error("AROME %s: only %d of %d values readable; not stored", run_id(run), n_ok, len(fr.values))
                return {"status": "incomplete", "run": run_id(run), "values": n_ok}
            rid = db.insert_forecast_run(fr.run, fr.values)
            log.info("AROME %s stored: %d of %d values", run_id(run), n_ok, len(fr.values))
            return {"status": "stored" if rid else "duplicate", "run": run_id(run), "values": n_ok}
        log.warning("AROME: no published run in the last %.0f h", cfg.max_run_age_hours)
        return {"status": "none", "detail": f"no run in the last {cfg.max_run_age_hours:.0f} h"}
    finally:
        if own:
            client.close()
