"""Archive Météo-France's Antilles radar mosaics as they are published.

The Guadeloupe (Le Moule) and Martinique (Diamant) radars are composited
every 5 minutes into an Antilles mosaic, open data (Licence Ouverte 2.0)
through Météo-France's "Données Radar" API, which needs a free key and
serves only the most recent frame. Nothing is archived upstream, so every
frame we want later has to be saved now.

Checked 2026-11-30: Nevis is 161 km from Le Moule and inside its 256 km
range; the 0° scan's beam centre is ~1.6 km over Nevis, quality index ~62
of 100 (68–73 over the sea upwind, ~34 at the far north-west of PEAK's
1 km domain). Use it for where and when showers fall, and the gauges for
how much.

Files are stored as delivered, so nothing is lost to cropping:

    {archive_dir}/YYYY/MM/DD/LAME_D_EAU_500_YYYYMMDDHHMM.h5        ODIM HDF5, 5-min accumulation, 0.01 mm
    {archive_dir}/YYYY/MM/DD/REFLECTIVITE_1000_YYYYMMDDHHMM.gz     as served (gzip)

~310 kB per 5 min, ~90 MB a day. Plus each configured radar's individual
sweeps (Le Moule's six, PAG: clutter-corrected reflectivity, spread and
radial velocity, polar BUFR with Météo-France local tables, not yet
decoded), ~330 kB per 5 min, ~95 MB a day:

    {archive_dir}/YYYY/MM/DD/st90_PAG_<tour A–F>_YYYYMMDDHHMM.bufr.gz
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import httpx

from nevis_forecast.config import MfRadar, MfRadarSweeps, Secrets, Site
from nevis_forecast.timeutil import utcnow

log = logging.getLogger(__name__)

# The mosaic's frame (from the file's own `where` attributes).
ANTILLES_BOX = (10.59, 21.0, -66.0, -57.0)   # lat_min, lat_max, lon_min, lon_max

MAGIC = {".h5": b"\x89HDF\r\n\x1a\n", ".gz": b"\x1f\x8b"}


# Météo-France's side having a bad moment. Not 429: if it says we ask too
# often, asking again is the wrong answer.
RETRY_STATUS = {500, 502, 503, 504}


class Unavailable(RuntimeError):
    """Météo-France refused or failed a request, retries included. Expected
    now and then (8% of runs on 1 Jan 2027, before retries); the next run
    asks again."""


class _Fetch:
    """GET with a few spaced-out retries, shared by the whole run: however
    many requests fail, one run makes at most len(waits) extra ones."""

    def __init__(self, client: httpx.Client, waits: list[float], sleep: Callable[[float], None]):
        self.client, self.waits, self.sleep = client, list(waits), sleep

    def __call__(self, url: str) -> httpx.Response:
        while True:
            try:
                r = self.client.get(url)
                if r.status_code not in RETRY_STATUS:
                    r.raise_for_status()
                    return r
                why = f"HTTP {r.status_code}"
            except httpx.TransportError as e:
                why = f"{type(e).__name__}: {e}"
            if not self.waits:
                raise Unavailable(f"{why} for {url}")
            self.sleep(self.waits.pop(0))


def covers(site: Site) -> bool:
    la0, la1, lo0, lo1 = ANTILLES_BOX
    return la0 <= site.latitude <= la1 and lo0 <= site.longitude <= lo1


def frame_path(root: Path, observation: str, maille: int, valid: datetime, suffix: str) -> Path:
    return root / f"{valid:%Y/%m/%d}" / f"{observation}_{maille}_{valid:%Y%m%d%H%M}{suffix}"


def _latest(get: _Fetch, base: str, zone: str, observation: str, maille: int) -> tuple[str, datetime] | None:
    """URL and validity time of the newest frame at this grid size."""
    r = get(f"{base}/mosaiques/{zone}/observations/{observation}")
    for link in r.json().get("links", []):
        href, vt = link.get("href", ""), link.get("validity_time")
        if vt and f"maille={maille}" in href:
            return href, datetime.fromisoformat(vt.replace("Z", "+00:00"))
    return None


def _write(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(body)
    tmp.replace(path)


def sweep_path(root: Path, station: int, observation: str, tour: str, valid: datetime) -> Path:
    return root / f"{valid:%Y/%m/%d}" / f"st{station}_{observation}_{tour}_{valid:%Y%m%d%H%M}.bufr.gz"


def sweep_time(listed: datetime, now: datetime) -> datetime:
    """The listing gives the sweeps of 00:00 on the 1st the month that is
    ending (31 Dec 23:55 scan: listed 1 Dec 00:00, really 1 Jan 00:00; the
    BUFR headers of 1 Dec and 1 Jan confirm it). Move such a time on a month,
    but only when that lands on the present."""
    if listed.day == 1:
        moved = (listed + timedelta(days=32)).replace(day=1)
        if abs(moved - now) < timedelta(hours=1):
            return moved
    return listed


def _sweeps(get: _Fetch, cfg: MfRadar, sw: MfRadarSweeps, root: Path, now: datetime) -> tuple[int, list[str]]:
    """One radar's sweeps: a listing, then each new antenna turn."""
    r = get(f"{cfg.base_url}/stations/{sw.station}/observations/{sw.observation}")
    have, saved = 0, []
    for link in r.json().get("links", []):
        href, vt = link.get("href", ""), link.get("validity_time")
        tour = href.rsplit("tour_antenne=", 1)[-1] if "tour_antenne=" in href else None
        if not vt or tour not in sw.tours:
            continue
        # Before looking for the file: last month's name may already be taken.
        valid = sweep_time(datetime.fromisoformat(vt.replace("Z", "+00:00")), now)
        path = sweep_path(root, sw.station, sw.observation, tour, valid)
        if path.exists():
            have += 1
            continue
        resp = get(href)
        body = resp.content
        if len(body) < cfg.min_bytes or not body.startswith(MAGIC[".gz"]):
            raise RuntimeError(f"station {sw.station} {sw.observation} {tour} {valid:%H:%M}: unexpected response "
                               f"({len(body)} bytes, {resp.headers.get('content-type')})")
        _write(path, body)
        saved.append(path.name)
    return have, saved


def archive_once(cfg: MfRadar, secrets: Secrets, root: Path | None = None,
                 client: httpx.Client | None = None, now: datetime | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> dict:
    """Save each product's newest frame if we don't have it. Safe to run
    every minute: an existing frame is never fetched twice."""
    key = secrets.meteofrance_api_key
    if key is None or not key.get_secret_value():
        raise RuntimeError("METEOFRANCE_API_KEY is not set")
    root = Path(root or cfg.archive_dir)
    own = client is None
    client = client or httpx.Client(timeout=cfg.timeout_s, follow_redirects=True,
                                    headers={"User-Agent": "nevis-forecast/0.1"})
    client.headers["apikey"] = key.get_secret_value()
    get = _Fetch(client, cfg.retry_waits_s, sleep)
    saved, have = [], 0
    try:
        for p in cfg.products:
            hit = _latest(get, cfg.base_url, cfg.zone, p.observation, p.maille)
            if hit is None:
                raise RuntimeError(f"no {p.observation} {p.maille} m frame listed for {cfg.zone}")
            url, valid = hit
            path = frame_path(root, p.observation, p.maille, valid, p.suffix)
            if path.exists():
                have += 1
                continue
            r = get(url)
            body = r.content
            if len(body) < cfg.min_bytes or not body.startswith(MAGIC[p.suffix]):
                raise RuntimeError(f"{p.observation} {valid:%H:%M}: unexpected response "
                                   f"({len(body)} bytes, {r.headers.get('content-type')})")
            _write(path, body)
            saved.append(path.name)
        for sw in cfg.sweeps:
            have_sw, got = _sweeps(get, cfg, sw, root, now or utcnow())
            have += have_sw
            saved += got
    finally:
        if own:
            client.close()
    if saved:
        log.info("antilles radar: saved %s", ", ".join(saved))
    return {"saved": saved, "already_had": have}
