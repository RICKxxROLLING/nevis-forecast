"""The 10-minute nowcast cycle: fetch new frames → tiles → nowcast → store →
publish. Nothing here may crash the service. A missing frame, an S3 outage
or a pysteps failure ends in an explicit stale or insufficient run that is
stored and published as such, never in a silently old forecast."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from nevis_forecast.config import Settings
from nevis_forecast.goes.geo import Grid, bilinear_point
from nevis_forecast.goes.source import FrameSource, S3Source
from nevis_forecast.goes.tiles import TileStore
from nevis_forecast.timeutil import utcnow

from .engine import NowcastResult, compute

log = logging.getLogger(__name__)


def grid_from(settings: Settings) -> Grid:
    d = settings.goes.domain
    return Grid(d.lat_min, d.lat_max, d.lon_min, d.lon_max, d.step_deg)


def points_from(settings: Settings) -> dict[str, tuple[float, float]]:
    pts = {"house": (settings.site.latitude, settings.site.longitude)}
    for st in settings.stations:
        pts[st.name] = (st.latitude, st.longitude)
    return pts


class NowcastJob:
    def __init__(self, settings: Settings, db, source: FrameSource | None = None, publisher=None,
                 clock=utcnow):
        if settings.goes is None:
            raise ValueError("settings.yaml has no `goes` section")
        self.s, self.db, self.clock = settings, db, clock
        self.grid = grid_from(settings)
        self.points = points_from(settings)
        self.scoring = settings.scoring_point()
        self.source = source or S3Source(settings.goes.bucket_url, settings.goes.product, settings.goes.band)
        self.tiles = TileStore(settings.goes.tiles_dir)
        self.publisher = publisher
        self.last: NowcastResult | None = None

    # -- ingest -----------------------------------------------------------------

    def ingest(self, now: datetime | None = None) -> dict:
        now = now or self.clock()
        g = self.s.goes
        since = now - timedelta(minutes=g.catchup_minutes)
        refs = self.source.list_frames(since, now)
        known = self.db.known_scans(since - timedelta(minutes=1))
        known_min = {k.replace(second=0, microsecond=0) for k in known}
        new = [r for r in refs
               if r.scan_start.replace(second=0, microsecond=0) not in known_min
               and r.scan_start.minute % g.cadence_minutes < 5]
        stored, failed, over = 0, [], 0
        for ref in new:
            try:
                fr = self.source.read(ref, self.grid)
            except Exception as e:  # one bad frame must not stop the rest
                log.warning("GOES frame %s unreadable: %s", ref.key, e)
                failed.append(ref.key.rsplit("/", 1)[-1])
                continue
            if fr.bytes_read > g.max_bytes_per_frame:
                over += 1
                log.warning("GOES frame used %.1f MB, over the %.1f MB budget: raise goes.cadence_minutes",
                            fr.bytes_read / 1e6, g.max_bytes_per_frame / 1e6)
            self.tiles.save(fr.time, fr.tb, self.grid, ref)
            r = self.s.nowcast.point_radius_km
            hl, ho = self.points["house"]
            near = self.grid.disk_mask(hl, ho, r)
            row = {
                "scan_start": ref.scan_start, "frame_time": fr.time, "source": self.source.name,
                "object_key": ref.key, "satellite": ref.satellite, "band": ref.band,
                "bytes_read": int(fr.bytes_read), "read_seconds": float(fr.read_seconds),
                "valid_fraction": fr.valid_fraction,
                "tb_house_k": bilinear_point(fr.tb, self.grid, hl, ho),
                "tb_min_house_k": float(np.nanmin(np.where(near, fr.tb, np.nan))) if np.isfinite(fr.tb[near]).any() else None,
                "tb_obs_k": (bilinear_point(fr.tb, self.grid, *self.points[self.scoring])
                             if self.scoring in self.points and self.scoring != "house" else None),
            }
            self.db.insert_goes_frame(row)
            stored += 1
        return {"listed": len(refs), "new": len(new), "stored": stored, "failed": failed, "over_budget": over}

    # -- one cycle --------------------------------------------------------------

    def run_once(self) -> dict:
        now = self.clock()
        ingest: dict
        try:
            ingest = self.ingest(now)
        except Exception as e:  # S3 unreachable: carry on with what is on disk, which will go stale
            log.error("GOES listing failed: %s", e)
            ingest = {"error": str(e)}
        p = self.s.nowcast
        lookback = timedelta(minutes=p.step_minutes * (p.motion_frames + 3) + p.max_frame_age_minutes)
        frames = self.tiles.recent(now - lookback, now)
        newest = self.tiles.latest_time()
        try:
            if not frames and newest is not None:
                # Outage longer than the lookback: still say how old the
                # newest picture is, so it reads as stale, not as "never ran".
                age = (now - newest).total_seconds() / 60
                res = NowcastResult(issued_at=now, frame_time=newest, status="stale", method=None, n_frames=0,
                                    step_minutes=p.step_minutes, proxy_version=p.proxy.version,
                                    detail=f"newest frame is {age:.0f} min old (limit {p.max_frame_age_minutes:.0f})")
            else:
                res = compute(frames, self.grid, self.points, p, now)
        except Exception as e:
            log.exception("nowcast failed")
            res = NowcastResult(issued_at=now, frame_time=frames[-1][0] if frames else None,
                                status="insufficient", method=None, n_frames=len(frames),
                                step_minutes=p.step_minutes, detail=f"nowcast failed: {e}",
                                proxy_version=p.proxy.version)
        self.last = res
        self._store(res)
        self._save_motion(res)
        if self.publisher is not None:
            try:
                self.publisher.publish_nowcast(res)
            except Exception as e:
                log.error("MQTT publish failed: %s", e)
        out = {"status": res.status, "method": res.method, "frame_time": res.frame_time.isoformat() if res.frame_time else None,
               "ingest": ingest, "detail": res.detail}
        log.info("nowcast %s (%s) frame %s; ingest %s", res.status, res.method, res.frame_time, ingest)
        return out

    def _store(self, res: NowcastResult) -> None:
        run = {
            "issued_at": res.issued_at, "frame_time": res.frame_time, "status": res.status,
            "method": res.method, "n_frames": res.n_frames, "step_minutes": res.step_minutes,
            "wet_fraction": res.wet_fraction, "motion": res.motion or None, "detail": res.detail or None,
            "proxy_version": res.proxy_version, "engine_version": res.engine_version,
        }
        pts = {n: (res.valid_end, np.round(m, 3).tolist()) for n, m in res.points.items()}
        self.db.insert_nowcast(run, pts)

    def _save_motion(self, res: NowcastResult) -> None:
        if res.velocity is None or res.frame_time is None:
            return
        p = Path(self.s.goes.tiles_dir) / "motion_latest.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, velocity=res.velocity, frame_time=np.array(res.frame_time.isoformat()),
                            step_minutes=np.array(res.step_minutes))
        tmp.replace(p)

    def prune(self) -> int:
        n = self.tiles.prune(self.s.goes.tile_retention_days, self.clock())
        log.info("pruned %d satellite tiles older than %s days", n, self.s.goes.tile_retention_days)
        return n
