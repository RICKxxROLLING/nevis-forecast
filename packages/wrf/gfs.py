"""GFS 0.25° boundary files for one cycle.

NOMADS' grib filter cuts each file to a box around the outer domain (all
variables and levels: ungrib's Vtable.GFS picks what it needs), a few MB
instead of ~500 MB. A file is kept only if it is a whole GRIB file (starts
with GRIB, ends with 7777), so a cut-off download is fetched again rather
than handed to ungrib.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path

import httpx

from .config import Gfs

log = logging.getLogger(__name__)


def file_name(cycle: datetime, lead: int) -> str:
    return f"gfs.t{cycle:%H}z.pgrb2.0p25.f{lead:03d}"


def leads(lead_hours: int, interval_hours: int) -> list[int]:
    return list(range(0, lead_hours + 1, interval_hours))


def filter_params(cycle: datetime, lead: int, box: dict, margin: float) -> dict:
    return {
        "dir": f"/gfs.{cycle:%Y%m%d}/{cycle:%H}/atmos",
        "file": file_name(cycle, lead),
        "all_var": "on", "all_lev": "on", "subregion": "",
        "toplat": round(box["north"] + margin, 2), "bottomlat": round(box["south"] - margin, 2),
        "leftlon": round(box["west"] - margin, 2), "rightlon": round(box["east"] + margin, 2),
    }


def aws_url(cfg: Gfs, cycle: datetime, lead: int) -> str:
    return f"{cfg.aws_url}/gfs.{cycle:%Y%m%d}/{cycle:%H}/atmos/{file_name(cycle, lead)}"


def is_whole_grib(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 100:
        return False
    with path.open("rb") as fh:
        head = fh.read(4)
        fh.seek(-4, 2)
        tail = fh.read(4)
    return head == b"GRIB" and tail == b"7777"


def _get(client: httpx.Client, url: str, params: dict | None, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url, params=params) as r:
        r.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in r.iter_bytes(1 << 20):
                fh.write(chunk)
    tmp.replace(dest)


def fetch(cfg: Gfs, cycle: datetime, lead_hours: int, box: dict, dest_dir: Path,
          client: httpx.Client | None = None, sleep=time.sleep) -> list[Path]:
    """Download every boundary file for the cycle into dest_dir (skipping
    whole ones already there). Raises if any file cannot be had: a run with a
    missing boundary time would fail hours later inside real.exe."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": "nevis-forecast-wrf/0.1"}, timeout=cfg.timeout_s,
                                    follow_redirects=True)
    out = []
    try:
        for lead in leads(lead_hours, cfg.interval_hours):
            dest = dest_dir / file_name(cycle, lead)
            if is_whole_grib(dest):
                out.append(dest)
                continue
            err = None
            for attempt in range(cfg.retries):
                for url, params in ((cfg.filter_url, filter_params(cycle, lead, box, cfg.margin_deg)),
                                    (aws_url(cfg, cycle, lead), None)):
                    try:
                        _get(client, url, params, dest)
                        if is_whole_grib(dest):
                            break
                        err = f"{dest.name}: not a whole GRIB file from {url}"
                    except httpx.HTTPError as e:
                        err = f"{dest.name}: {e}"
                    log.warning("GFS %s", err)
                if is_whole_grib(dest):
                    break
                sleep(min(60, 10 * (attempt + 1)))
            if not is_whole_grib(dest):
                raise RuntimeError(f"GFS boundary file unavailable: {err}")
            out.append(dest)
            log.info("GFS %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
    finally:
        if own:
            client.close()
    return out
