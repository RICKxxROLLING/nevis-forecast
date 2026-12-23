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
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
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


class _TooSlow(Exception):
    pass


def _get(client: httpx.Client, url: str, params: dict | None, dest: Path, limit_s: float) -> None:
    """Download to dest, giving up after limit_s in all: a request can crawl
    for many minutes without ever hitting the read timeout."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    end = time.monotonic() + limit_s
    with client.stream("GET", url, params=params) as r:
        r.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in r.iter_bytes():
                fh.write(chunk)
                if time.monotonic() > end:
                    raise _TooSlow(f"not done after {limit_s:g} s")
    tmp.replace(dest)


def _missing(e: Exception) -> bool:
    return isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 404


def _fetch_one(cfg: Gfs, cycle: datetime, lead: int, box: dict, dest: Path, client: httpx.Client, sleep,
               recent: bool) -> Path:
    """One boundary file: NOMADS' cut-out, then from the second try on also
    the whole file from AWS. A file neither has yet (404 on a recent cycle)
    is waited for, up to cfg.wait_minutes, without using up a try."""
    if is_whole_grib(dest):
        return dest
    err, tries, waited = None, 0, 0.0
    while tries < cfg.retries:
        # NOMADS lacks it for good once the cycle is old; on a new one it is
        # usually a minute behind, much less than AWS's ~500 MB would take.
        use_aws = tries > 0 or not recent or waited >= cfg.aws_after_s
        sources = [(cfg.filter_url, filter_params(cycle, lead, box, cfg.margin_deg), cfg.file_limit_s)]
        if use_aws:
            sources.append((aws_url(cfg, cycle, lead), None, cfg.aws_limit_s))
        missing = 0
        for url, params, limit in sources:
            try:
                _get(client, url, params, dest, limit)
                if is_whole_grib(dest):
                    log.info("GFS %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
                    return dest
                err = f"{dest.name}: not a whole GRIB file from {url}"
            except (httpx.HTTPError, _TooSlow) as e:
                missing += _missing(e)
                err = f"{dest.name}: {e or type(e).__name__}"
            log.warning("GFS %s", err)
        if recent and missing == len(sources) and waited < cfg.wait_minutes * 60:
            sleep(cfg.poll_s)
            waited += cfg.poll_s
            continue
        tries += 1
        if tries < cfg.retries:
            sleep(min(60, 10 * tries))
    raise RuntimeError(f"GFS boundary file unavailable: {err}")


def fetch(cfg: Gfs, cycle: datetime, lead_hours: int, box: dict, dest_dir: Path,
          client: httpx.Client | None = None, sleep=time.sleep, now: datetime | None = None) -> list[Path]:
    """Download every boundary file for the cycle into dest_dir (skipping
    whole ones already there), a few at a time. Raises if any file cannot be
    had: a run with a missing boundary time would fail hours later inside
    real.exe."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": "nevis-forecast-wrf/0.1"}, follow_redirects=True,
                                    timeout=min(cfg.timeout_s, cfg.file_limit_s))
    recent = (now or datetime.now(UTC)) - cycle < timedelta(hours=12)
    pool = ThreadPoolExecutor(max_workers=cfg.workers)
    try:
        jobs = [pool.submit(_fetch_one, cfg, cycle, lead, box, dest_dir / file_name(cycle, lead), client, sleep, recent)
                for lead in leads(lead_hours, cfg.interval_hours)]
        return [j.result() for j in jobs]
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        if own:
            client.close()
