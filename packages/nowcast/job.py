"""The 10-minute nowcast cycle: fetch new frames (IR, and visible by day) →
tiles → satellite nowcast → warm-shower layers (model background, station
nearcast) → store → publish. Nothing here may crash the service. A missing frame, an S3 outage
or a pysteps failure ends in an explicit stale or insufficient run that is
stored and published as such, never in a silently old forecast."""

from __future__ import annotations

import dataclasses
import logging
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from nevis_forecast import units
from nevis_forecast.config import Settings
from nevis_forecast.goes.geo import Grid, bilinear_point
from nevis_forecast.goes.source import FrameSource, S3Source
from nevis_forecast.goes.sun import solar_elevation
from nevis_forecast.goes.tiles import TileStore
from nevis_forecast.obs.series import increments
from nevis_forecast.timeutil import utcnow

from . import background as bgmod
from . import lowcloud
from . import nearcast as ncmod
from . import terrain as terr
from .engine import NowcastResult, compute

log = logging.getLogger(__name__)


def grid_from(settings: Settings) -> Grid:
    d = settings.goes.domain
    return Grid(d.lat_min, d.lat_max, d.lon_min, d.lon_max, d.step_deg)


def vis_grid_from(settings: Settings) -> Grid:
    d = settings.goes.visible.domain
    return Grid(d.lat_min, d.lat_max, d.lon_min, d.lon_max, d.step_deg)


def radar_grid_from(settings: Settings) -> Grid | None:
    r = settings.nowcast.radar
    if not r.enabled:
        return None
    d = r.domain
    return Grid(d.lat_min, d.lat_max, d.lon_min, d.lon_max, d.step_deg)


def warm_layers(layers: dict | None) -> dict:
    """A run's warm-shower layers, without the radar variant's note (which
    is stored alongside them but is not a layer of the published forecast)."""
    return {k: v for k, v in (layers or {}).items() if k != "mf_radar"}


def points_from(settings: Settings) -> dict[str, tuple[float, float]]:
    pts = {"house": (settings.site.latitude, settings.site.longitude)}
    for st in settings.stations:
        pts[st.name] = (st.latitude, st.longitude)
    return pts


class NowcastJob:
    def __init__(self, settings: Settings, db, source: FrameSource | None = None, publisher=None,
                 clock=utcnow, vis_source: FrameSource | None = None):
        if settings.goes is None:
            raise ValueError("settings.yaml has no `goes` section")
        self.s, self.db, self.clock = settings, db, clock
        self.grid = grid_from(settings)
        self.points = points_from(settings)
        self.scoring = settings.scoring_point()
        self.radar_frames = settings.goes.source == "mrms"
        if source is None and self.radar_frames:
            from nevis_forecast.goes.mrms import MrmsSource

            source = MrmsSource(settings.goes.bucket_url, settings.goes.product)
        self.source = source or S3Source(settings.goes.bucket_url, settings.goes.product, settings.goes.band)
        self.tiles = TileStore(settings.goes.tiles_dir)
        v = settings.goes.visible
        self.vis_grid = vis_grid_from(settings)
        self.vis_tiles = TileStore(settings.goes.tiles_dir, "vis")
        self.vis_source = vis_source if vis_source is not None else (
            S3Source(settings.goes.bucket_url, v.product, v.band) if v.enabled and not self.radar_frames else None)
        self.publisher = publisher
        self.last: NowcastResult | None = None
        self.mf_archive = None
        self.mf_map_archive = None
        mf = settings.mf_radar
        if mf.enabled and mf.nowcast and not self.radar_frames:
            from nevis_forecast.goes.antilles import AntillesArchive
            from nevis_forecast.obs.mfradar import covers

            if covers(settings.site):
                self.mf_archive = AntillesArchive(mf.archive_dir, self.grid, mf.min_quality)
                rg = radar_grid_from(settings)
                # The same frames on the map's ~1 km grid, for its measured part.
                self.mf_map_archive = AntillesArchive(mf.archive_dir, rg, mf.min_quality) if rg else None
        self.hybrid: NowcastResult | None = None
        self.radar_base: np.ndarray | None = None   # the radar nowcast's map before the layers

    # -- ingest -----------------------------------------------------------------

    def ingest(self, now: datetime | None = None) -> dict:
        now = now or self.clock()
        g = self.s.goes
        since = now - timedelta(minutes=g.catchup_minutes)
        refs = self.source.list_frames(since, now)
        known = self.db.known_scans(since - timedelta(minutes=1), g.band)
        known_min = {k.replace(second=0, microsecond=0) for k in known}
        new = [r for r in refs
               if r.scan_start.replace(second=0, microsecond=0) not in known_min
               and self._take(r.scan_start)]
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

    def _take(self, t: datetime) -> bool:
        """Which scans to fetch. GOES full disk: the one starting each
        cadence. MRMS (every 2 min): one per cadence, valid 2 min before the
        cadence mark, so it is published by the time the nowcast runs."""
        c = self.s.goes.cadence_minutes
        if self.radar_frames:
            return t.minute % c == (c - 2) % c
        return t.minute % c < 5

    def sun_up(self, t: datetime) -> bool:
        hl, ho = self.points["house"]
        return solar_elevation(t, hl, ho) >= self.s.goes.visible.min_sun_elevation_deg

    def ingest_visible(self, now: datetime) -> dict | None:
        """Visible frames, daylight only. Same budget rules as IR."""
        v = self.s.goes.visible
        if not v.enabled or self.vis_source is None or self.radar_frames or not self.sun_up(now):
            return None
        since = now - timedelta(minutes=min(self.s.goes.catchup_minutes, 40))
        refs = self.vis_source.list_frames(since, now)
        known = {k.replace(second=0, microsecond=0)
                 for k in self.db.known_scans(since - timedelta(minutes=1), v.band)}
        new = [r for r in refs if r.scan_start.replace(second=0, microsecond=0) not in known
               and r.scan_start.minute % v.cadence_minutes < 5 and self.sun_up(r.scan_start)]
        stored, failed, over, mb = 0, [], 0, 0.0
        for ref in new:
            try:
                fr = self.vis_source.read(ref, self.vis_grid)
            except Exception as e:
                log.warning("visible frame %s unreadable: %s", ref.key, e)
                failed.append(ref.key.rsplit("/", 1)[-1])
                continue
            mb += fr.bytes_read / 1e6
            if fr.bytes_read > v.max_bytes_per_frame:
                over += 1
                log.warning("visible frame used %.1f MB, over the %.1f MB budget: raise goes.visible.cadence_minutes",
                            fr.bytes_read / 1e6, v.max_bytes_per_frame / 1e6)
            self.vis_tiles.save(fr.time, fr.tb, self.vis_grid, ref)
            self.db.insert_goes_frame({
                "scan_start": ref.scan_start, "frame_time": fr.time, "source": self.vis_source.name,
                "object_key": ref.key, "satellite": ref.satellite, "band": ref.band,
                "bytes_read": int(fr.bytes_read), "read_seconds": float(fr.read_seconds),
                "valid_fraction": fr.valid_fraction, "tb_house_k": None, "tb_min_house_k": None, "tb_obs_k": None,
            })
            stored += 1
        return {"listed": len(refs), "new": len(new), "stored": stored, "failed": failed, "over_budget": over,
                "mb": round(mb, 2)}

    # -- one cycle --------------------------------------------------------------

    def run_once(self) -> dict:
        now = self.clock()
        ingest: dict
        try:
            ingest = self.ingest(now)
        except Exception as e:  # S3 unreachable: carry on with what is on disk, which will go stale
            log.error("GOES listing failed: %s", e)
            ingest = {"error": str(e)}
        try:
            vis = self.ingest_visible(now)
            if vis is not None:
                ingest["visible"] = vis
        except Exception as e:  # visible is an extra: never let it stop the cycle
            log.warning("visible ingest failed: %s", e)
            ingest["visible"] = {"error": str(e)}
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
                res = compute(frames, self.grid, self.points, p, now, radar_grid=radar_grid_from(self.s),
                              frames_are_rain=self.radar_frames)
        except Exception as e:
            log.exception("nowcast failed")
            res = NowcastResult(issued_at=now, frame_time=frames[-1][0] if frames else None,
                                status="insufficient", method=None, n_frames=len(frames),
                                step_minutes=p.step_minutes, detail=f"nowcast failed: {e}",
                                proxy_version=p.proxy.version)
        if res.current:
            try:
                self.add_layers(res, now, frames)
            except Exception as e:  # the satellite nowcast still stands on its own
                log.exception("warm-shower layers failed")
                res.layers = {"error": str(e)}
        self._radar_variant(res, now, frames)
        self.last = res
        self._store(res)
        self._save_motion(res)
        try:
            self._save_radar(res)
        except Exception as e:  # a display product: never let it stop the cycle
            log.warning("synthetic radar not saved: %s", e)
        if hasattr(self.db, "latest_calibrations"):
            from nevis_forecast.verify import calibrate

            res.calibration = calibrate.active(self.db)
        if self.publisher is not None:
            try:
                self.publisher.publish_nowcast(self.published(res))
            except Exception as e:
                log.error("MQTT publish failed: %s", e)
        out = {"status": res.status, "method": res.method, "frame_time": res.frame_time.isoformat() if res.frame_time else None,
               "ingest": ingest, "detail": res.detail}
        log.info("nowcast %s (%s) frame %s; ingest %s", res.status, res.method, res.frame_time, ingest)
        return out

    def published(self, res: NowcastResult) -> NowcastResult:
        """The nowcast Home Assistant gets (`nowcast.publish`). A radar
        variant replaces the satellite nowcast only when it is current for
        this run; otherwise the satellite one goes out, marked as such. The
        calibration is fitted on the satellite nowcast, so a variant goes
        out without it."""
        want = self.s.nowcast.publish
        rr = self.hybrid
        if want == "satellite" or rr is None or not rr.current or want not in res.variants:
            if want != "satellite":
                res.layers = {**(res.layers or {}), "published": "satellite",
                              "published_note": f"{want} nowcast not current; satellite nowcast published instead"}
            return res
        valid_end, pts = res.variants[want]
        layers = dict(rr.layers or {}) if want == "hybrid" else {}
        layers["published"] = want
        return dataclasses.replace(rr, valid_end=valid_end, points=pts, sat_points={}, variants={},
                                   calibration={}, layers=layers)

    def _radar_variant(self, res: NowcastResult, now: datetime,
                       sat_frames: list[tuple[datetime, np.ndarray]] | None = None) -> None:
        """The same ensemble run on Météo-France's Antilles radar: alone
        ("radar"), and with the warm-shower layers added on top ("hybrid":
        measured rain in place of the cold-top proxy). Both are stored and
        scored; `nowcast.publish` picks the one Home Assistant gets, and the
        map draws the same one. A failure only leaves them out."""
        self.hybrid = self.radar_base = None
        if self.mf_archive is None:
            return
        p = self.s.nowcast
        info: dict = {}
        try:
            lookback = timedelta(minutes=p.step_minutes * (p.motion_frames + 3) + p.max_frame_age_minutes)
            frames = self.mf_archive.frames(now - lookback, now, p.step_minutes)
            cover = float(np.isfinite(frames[-1][1]).mean()) if frames else None
            filled = [(t, np.nan_to_num(x, nan=0.0)) for t, x in frames]   # out of range = no rain seen
            rr = compute(filled, self.grid, self.points, p, now, radar_grid=radar_grid_from(self.s),
                         frames_are_rain=True)
            info = {"status": rr.status, "method": rr.method, "n_frames": rr.n_frames,
                    "frame_time": rr.frame_time.isoformat() if rr.frame_time else None,
                    "wet_fraction": None if rr.wet_fraction is None else round(rr.wet_fraction, 4),
                    "coverage": None if cover is None else round(cover, 3),
                    "motion": rr.motion or None, "detail": rr.detail or None}
            if rr.current:
                self.radar_base = rr.radar                       # add_layers draws on a copy
                try:
                    self.add_layers(rr, now, sat_frames or [])
                except Exception as e:   # radar alone still stands
                    log.warning("layers on the radar nowcast failed: %s", e)
                    rr.layers = {"error": str(e)}
                radar_only = rr.sat_points or rr.points          # add_layers keeps the base part here
                res.variants["radar"] = (rr.valid_end, radar_only)
                if rr.sat_points and "error" not in rr.layers:
                    res.variants["hybrid"] = (rr.valid_end, rr.points)
                    info["hybrid"] = True
                self.hybrid = rr
        except Exception as e:
            log.exception("Antilles radar nowcast failed")
            info = {"status": "error", "detail": str(e)}
        if res.layers is None:
            res.layers = {}
        res.layers["mf_radar"] = info

    # -- warm-shower layers -----------------------------------------------------

    def low_cloud_fields(self, frames: list[tuple[datetime, np.ndarray]]) -> list[lowcloud.LowCloud]:
        """Low cloud for the last few IR frames, with the visible frame
        nearest each (within 15 min: low cloud changes slowly) by day."""
        p = self.s.nowcast
        vis_all = (self.vis_tiles.recent(frames[0][0] - timedelta(minutes=10), frames[-1][0] + timedelta(minutes=10))
                   if frames and self.s.goes.visible.enabled else [])
        vis_all = [x for x in vis_all if x[1].shape == self.vis_grid.shape]   # tiles from an older strip
        out = []
        for t, tb in frames[-3:]:
            vis = None
            if vis_all:
                vt, refl = min(vis_all, key=lambda x: abs((x[0] - t).total_seconds()))
                if abs((vt - t).total_seconds()) <= 900:
                    vis = (vt, refl, self.vis_grid)
            out.append(lowcloud.low_cloud(tb, self.grid, t, p.background, p.proxy.max_tb_k, vis,
                                          self.s.goes.visible.min_sun_elevation_deg))
        return out

    def _units(self) -> tuple[str, dict, dict]:
        src = self.s.home_assistant.source_name
        specs = {e.key: e for e in self.s.home_assistant.entities}
        meta = self.db.series_meta(src)
        unit = dict(zip(meta["key"], meta["unit"])) if meta is not None and not meta.empty else {}
        return src, specs, unit

    def _station_wind(self, now: datetime) -> list[tuple[float, float]]:
        src, specs, unit = self._units()
        out = []
        # The stations' anemometers, and the house's own (the Tempest's
        # wind_speed / wind_direction keys) when it has one.
        pairs = [(st.wind_speed_key, st.wind_direction_key) for st in self.s.stations]
        if "wind_speed" in specs and "wind_direction" in specs:
            pairs.append(("wind_speed", "wind_direction"))
        for speed_key, dir_key in pairs:
            if not speed_key or not dir_key:
                continue
            latest = []
            for k in (speed_key, dir_key):
                df = self.db.load_observations(src, k, now - timedelta(minutes=30), now)
                df = df[df["value"].notna()] if not df.empty else df
                latest.append(None if df.empty else float(df["value"].iloc[-1]))
            if None in latest or speed_key not in specs:
                continue
            kmh = units.to_canonical(specs[speed_key].quantity, unit.get(speed_key), latest[0]) * 3.6
            out.append((kmh, latest[1]))
        return out

    def _station_rain(self, now: datetime) -> list[ncmod.StationRain]:
        nc = self.s.nowcast.nearcast
        src, specs, unit = self._units()
        tol = self.s.home_assistant.reset_noise_tolerance
        start = now - timedelta(minutes=nc.window_minutes)
        out = []
        for st in self.s.stations:
            if not st.rain_key or st.rain_key not in specs:
                continue
            df = self.db.load_observations(src, st.rain_key, start, now + timedelta(minutes=1))
            if df.empty or df["value"].notna().sum() < 2:
                continue
            inc = increments(df.set_index("ts")["value"], tol.get(st.rain_key, 0.0))
            inc = inc[(inc.index >= start) & (inc > 0)]
            if inc.empty:
                continue
            mm = units.to_canonical("rain", unit.get(st.rain_key), float(inc.sum()))
            if mm < nc.min_rain_mm or (now - inc.index[-1]).total_seconds() / 60 > nc.max_report_age_minutes:
                continue
            out.append(ncmod.StationRain(st.name, st.latitude, st.longitude, mm,
                                         inc.index[0].to_pydatetime(), inc.index[-1].to_pydatetime()))
        return out

    def _wrf_pattern(self, now: datetime, tp):
        """Our own 1 km model's rain pattern for the next hours, or (None, why)."""
        from . import wrf_pattern

        if not tp.wrf_pattern or not hasattr(self.db, "wrf_fields"):
            return None, {"status": "off"}
        try:
            return wrf_pattern.build(self.db.wrf_fields(2), now, tp)
        except Exception as e:                       # no table yet, or a bad row: the formula alone
            log.warning("1 km terrain pattern unavailable: %s", e)
            return None, {"status": "unavailable", "detail": str(e)}

    def _model_values(self, now: datetime):
        """Fresh model runs' rain, rain chance and 10 m wind at Nevis."""
        bg = self.s.nowcast.background
        runs = [r for r in self.db.latest_runs(self.s.forecast_models())
                if (now - r["fetched_at"]).total_seconds() <= bg.max_model_age_minutes * 60]
        if not runs:
            return None, {}
        vals = self.db.run_values([r["run_id"] for r in runs],
                                  ["precipitation", "precipitation_probability", "wind_speed_10m", "wind_direction_10m"])
        return vals, {r["run_id"]: r["model"] for r in runs}

    def add_layers(self, res: NowcastResult, now: datetime, frames: list[tuple[datetime, np.ndarray]]) -> None:
        p = self.s.nowcast
        bg, nc = p.background, p.nearcast
        if not (bg.enabled or nc.enabled) or not res.valid_end:
            return
        layers: dict = {"version": f"{bg.version}+{nc.version}" + (f"+{p.terrain.version}" if p.terrain.enabled else "")}
        rng = np.random.default_rng(int(res.frame_time.timestamp()) // 60 + 7)
        lcs = self.low_cloud_fields(frames) if frames else []
        latest = lcs[-1] if lcs else None
        if latest is not None:
            layers["low_cloud"] = {"source": latest.source, "time": latest.time.isoformat(),
                                   "cover": None if latest.cover is None else round(latest.cover, 3)}

        try:
            vals, run_model = self._model_values(now)
        except Exception as e:
            log.warning("model runs unavailable: %s", e)
            vals, run_model, layers["models_error"] = None, {}, str(e)

        # Steering for shallow showers. Measured wind first (the stations),
        # then the models' 10 m wind, then the climatological trades; both
        # scaled up from the surface to cloud level. The low cloud's own
        # motion replaces it only when it agrees (within 60°): tracking
        # sparse cumulus is noisy, a wrong direction is worse than none.
        steer, how = None, None
        if nc.enabled:
            try:
                steer = ncmod.wind_vector(self._station_wind(now), nc.wind_to_steering)
                how = "station wind" if steer else None
            except Exception as e:
                log.warning("station wind unavailable: %s", e)
        if steer is None and vals is not None:
            steer = bgmod.model_wind(vals, now, nc.wind_to_steering)
            how = "model wind" if steer else None
        if steer is None:
            a = math.radians(bg.default_from_deg)
            steer = (-bg.default_speed_kmh * math.sin(a), -bg.default_speed_kmh * math.cos(a))
            how = "default trades"
        try:
            mv = lowcloud.motion([(x.time, x.field) for x in lcs], self.grid) if lcs else None
        except Exception as e:
            log.warning("low-cloud motion failed: %s", e)
            mv = None
        if mv is not None:
            if ncmod.angle_between(mv, steer) <= 60:
                steer, how = mv, f"low-cloud motion (agrees with {how})"
            else:
                layers["low_cloud_motion_rejected"] = {"east_kmh": round(mv[0], 1), "north_kmh": round(mv[1], 1)}
        rpts: dict[str, tuple[float, float]] = {}
        rcells: dict[str, tuple[int, int]] = {}
        if res.radar is not None and res.radar_grid is not None:
            rg = res.radar_grid
            for i, la in enumerate(rg.lats):
                for j, lo in enumerate(rg.lons):
                    rpts[f"r{i}_{j}"] = (float(la), float(lo))
                    rcells[f"r{i}_{j}"] = (i, j)
        frm = (math.degrees(math.atan2(-steer[0], -steer[1])) + 360) % 360
        layers["steering"] = {"source": how, "speed_kmh": round(math.hypot(*steer), 1), "from_deg": round(frm)}

        # Terrain: one factor per point and radar square for this steering.
        tp = p.terrain
        tf: dict[str, float] = {}
        if tp.enabled:
            wp, winfo = self._wrf_pattern(now, tp)
            try:
                for name, (lat, lon) in list(self.points.items()) + list(rpts.items()):
                    f = terr.factor(lat, lon, steer, tp)["factor"]
                    tf[name] = wp.blend(f, lat, lon) if wp else f
                parts = {}
                for n, (lat, lon) in self.points.items():
                    d = terr.factor(lat, lon, steer, tp)
                    if wp:
                        w = wp.factor(lat, lon)
                        d = {**d, "formula": d["factor"], "wrf": None if w is None else round(w, 3),
                             "factor": round(tf[n], 3)}
                    parts[n] = d
                version = tp.version + ("+wrf" if wp else "")
                layers["terrain"] = {"version": version, "points": parts, "wrf": winfo}
                if wp:
                    layers["version"] += "+wrf"
            except Exception as e:
                log.warning("terrain factors unavailable: %s", e)
                tf, layers["terrain"] = {}, {"error": str(e)}

        sat = res.points
        combined = {n: m.copy() for n, m in sat.items()}
        taus = np.array([max((ve - timedelta(minutes=res.step_minutes / 2) - now).total_seconds() / 3600, 0.0)
                         for ve in res.valid_end])

        radar = res.radar.copy() if res.radar is not None else None

        if bg.enabled:
            try:
                hours = bgmod.model_hours(vals, run_model, bg) if vals is not None else []
                for name, (lat, lon) in rpts.items():
                    cover = (lowcloud.coverage_along(latest.field, self.grid, lat, lon, steer[0], steer[1], taus,
                                                     bg.radius_km)
                             if latest is not None else np.full(len(taus), np.nan))
                    sh, _ = bgmod.showers(res.valid_end, res.step_minutes, hours,
                                          bgmod.multiplier(cover, bg) * tf.get(name, 1.0), bg, p.members, rng,
                                          size_factor=np.sqrt(tf.get(name, 1.0)))
                    i, j = rcells[name]
                    radar[:, :, i, j] = np.maximum(radar[:, :, i, j], sh)
                if hours:
                    bgl = {"status": "ok", "n_models": max(h.n_models for h in hours), "points": {}}
                    for name, (lat, lon) in self.points.items():
                        cover = (lowcloud.coverage_along(latest.field, self.grid, lat, lon, steer[0], steer[1], taus,
                                                         bg.radius_km)
                                 if latest is not None else np.full(len(taus), np.nan))
                        mult = bgmod.multiplier(cover, bg) * tf.get(name, 1.0)
                        sh, diag = bgmod.showers(res.valid_end, res.step_minutes, hours, mult, bg, p.members, rng,
                                                 size_factor=np.sqrt(tf.get(name, 1.0)))
                        combined[name] = np.maximum(combined[name], sh)
                        bgl["points"][name] = diag
                    layers["background"] = bgl
                else:
                    layers["background"] = {"status": "unavailable", "detail": "no fresh model runs"}
            except Exception as e:
                log.warning("model background unavailable: %s", e)
                layers["background"] = {"status": "unavailable", "detail": str(e)}

        if nc.enabled:
            try:
                raining = self._station_rain(now)
                near, diag = ncmod.showers(self.points, raining, steer, res.valid_end, res.step_minutes, now, nc,
                                           p.members, rng)
                for name, m in near.items():
                    combined[name] = np.maximum(combined[name], m * tf.get(name, 1.0))
                if rpts:
                    rnear, _ = ncmod.showers(rpts, raining, steer, res.valid_end, res.step_minutes, now, nc,
                                             p.members, rng)
                    for name, m in rnear.items():
                        i, j = rcells[name]
                        radar[:, :, i, j] = np.maximum(radar[:, :, i, j], m * tf.get(name, 1.0))
                layers["nearcast"] = {"status": "ok", "arrivals": diag, "raining": [
                    {"station": r.name, "rain_mm": round(r.rain_mm, 2), "last": r.last.isoformat()} for r in raining]}
            except Exception as e:
                log.warning("station nearcast unavailable: %s", e)
                layers["nearcast"] = {"status": "unavailable", "detail": str(e)}

        res.sat_points = sat
        res.points = combined
        res.layers = layers
        if radar is not None:
            res.radar = radar

    def _store(self, res: NowcastResult) -> None:
        run = {
            "issued_at": res.issued_at, "frame_time": res.frame_time, "status": res.status,
            "method": res.method, "n_frames": res.n_frames, "step_minutes": res.step_minutes,
            "wet_fraction": res.wet_fraction, "motion": res.motion or None, "detail": res.detail or None,
            "proxy_version": res.proxy_version, "engine_version": res.engine_version,
            "layers": res.layers or None,
        }
        pts = {n: (res.valid_end, np.round(m, 3).tolist(),
                   np.round(res.sat_points[n], 3).tolist() if n in res.sat_points else None)
               for n, m in res.points.items()}
        for vname, (ve, vpts) in res.variants.items():
            for n, m in vpts.items():
                pts[f"{n}|{vname}"] = (ve, np.round(m, 3).tolist(), None)
        self.db.insert_nowcast(run, pts)

    def _save_radar(self, res: NowcastResult) -> None:
        """The synthetic radar for the page: chance of rain and mean rate per
        cell and step. Only for a current run; otherwise the page shows the
        last one as stale (its issue time says so).

        With Météo-France radar (Nevis) the map is the last hour of measured
        radar, then the radar nowcast: alone when that is what is published
        ("measured"), so the map and the page's chances agree, else with the
        warm-shower layers on top ("hybrid"). Without it, the satellite
        nowcast and its layers, as before."""
        src, m, field = "satellite", res, res.radar
        h = self.hybrid
        if h is not None and h.current and h.radar is not None and h.radar_grid is not None:
            src, m, field = "hybrid", h, h.radar
            if self.s.nowcast.publish == "radar" and self.radar_base is not None:
                src, field = "measured", self.radar_base
        if field is None or m.radar_grid is None or not m.current:
            return
        thr = self.s.nowcast.radar.wet_mm_per_step
        prob = (field >= thr).mean(axis=0)                           # steps × rows × cols
        rate = field.mean(axis=0) * 60 / m.step_minutes                 # mm/h
        g = m.radar_grid
        obs_t, obs = [], np.zeros((0,) + g.shape, dtype="uint16")
        if src != "satellite" and self.mf_map_archive is not None:
            try:
                fr = self.mf_map_archive.frames(m.frame_time - timedelta(minutes=60), m.frame_time, m.step_minutes)
                if fr and fr[0][1].shape == g.shape:
                    obs_t = [t.isoformat() for t, _ in fr]
                    obs = np.stack([np.where(np.isfinite(x), np.round(np.clip(x, 0, 600) * 100), 65535)
                                    for _, x in fr]).astype("uint16")
            except Exception as e:   # the forecast part still stands
                log.warning("measured radar frames for the map unavailable: %s", e)
        p = Path(self.s.goes.tiles_dir) / "radar_latest.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, prob=np.round(prob * 200).astype("uint8"),
                            rate_cmh=np.round(np.clip(rate, 0, 600) * 100).astype("uint16"),
                            valid_end=np.array([v.isoformat() for v in m.valid_end]),
                            issued_at=np.array(m.issued_at.isoformat()), status=np.array(m.status),
                            grid=np.array([g.lat_min, g.lat_max, g.lon_min, g.lon_max, g.step_deg]),
                            step_minutes=np.array(m.step_minutes),
                            layered=np.array(src != "measured" and bool(warm_layers(m.layers)) and "error" not in m.layers),
                            source=np.array(src), obs_rate_cmh=obs, obs_time=np.array(obs_t, dtype=str))
        tmp.replace(p)

    def _save_motion(self, res: NowcastResult) -> None:
        if res.velocity is None or res.frame_time is None:
            return
        p = Path(self.s.goes.tiles_dir) / "motion_latest.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, velocity=res.velocity, frame_time=np.array(res.frame_time.isoformat()),
                            step_minutes=np.array(res.step_minutes),
                            reliable=np.array(bool((res.motion or {}).get("reliable", True))))
        tmp.replace(p)

    def prune(self) -> int:
        n = self.tiles.prune(self.s.goes.tile_retention_days, self.clock())  # visible tiles share the folders
        log.info("pruned %d satellite tiles older than %s days", n, self.s.goes.tile_retention_days)
        return n
