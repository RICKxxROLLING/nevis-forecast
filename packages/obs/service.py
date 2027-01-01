"""The long-running Phase 0 service: live HA ingest plus scheduled jobs."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import httpx
import psycopg
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from nevis_forecast.config import Secrets, Settings
from nevis_forecast.db import Database
from nevis_forecast.timeutil import utcnow
from nevis_forecast.verify import gaps as gapmod
from nevis_forecast.verify import report

from . import openmeteo
from .mfradar import Unavailable
from .ha_client import HAError
from .ingest import Ingestor

log = logging.getLogger(__name__)

EXIT_DISK = 3
LIVE_RETRY_S = 600
# Threads for blocking work (jobs, DB writes). asyncio's default is
# min(32, cores + 4): 12 on the 8-core Unraid box, each one a malloc arena
# and an OpenMP team of its own.
JOB_THREADS = 8


def process_memory() -> dict:
    """This process's resident memory and thread count, from /proc (Linux
    only; empty elsewhere). Written to status.json to compare deploys."""
    out = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            key, _, val = line.partition(":")
            if key == "VmRSS":
                out["rss_mb"] = round(int(val.split()[0]) / 1024)
            elif key == "VmHWM":
                out["peak_rss_mb"] = round(int(val.split()[0]) / 1024)
            elif key == "Threads":
                out["threads"] = int(val)
    except (OSError, ValueError):
        pass
    return out


class DiskLow(RuntimeError):
    pass


def check_disk(settings: Settings) -> float:
    p = Path(settings.storage.data_path)
    if not p.exists():
        return float("inf")
    free_gb = shutil.disk_usage(p).free / 1e9
    if free_gb < settings.storage.min_free_gb:
        raise DiskLow(f"only {free_gb:.1f} GB free on {p} (minimum {settings.storage.min_free_gb} GB); stopping writes")
    if free_gb < settings.storage.warn_free_gb:
        log.warning("disk filling: %.1f GB free on %s (warn below %s GB)", free_gb, p, settings.storage.warn_free_gb)
    return free_gb


def log_forecasts(settings: Settings, db: Database) -> dict:
    with httpx.Client(headers={"User-Agent": "nevis-forecast/0.1"}) as client:
        runs, failures = openmeteo.fetch_all(client, settings.open_meteo, settings.site)
    stored = 0
    for r in runs:
        if db.insert_forecast_run(r.run, r.values) is not None:
            stored += 1
    log.info("forecasts: %d stored, %d failed %s", stored, len(failures), list(failures) or "")
    return {"stored": stored, "failures": failures}


def gap_report(settings: Settings, db: Database, days: int) -> gapmod.GapReport:
    end = utcnow()
    start = end - timedelta(days=days)
    src = settings.home_assistant.source_name
    coverage = db.coverage_intervals(src, start, end)
    # "none" is a real text state here (precipitation type: none).
    missing_text = {"unavailable", "unknown", ""}

    per_entity = {}
    for e in settings.home_assistant.entities:
        df = db.load_observations(src, e.key, start, end)
        if e.kind == "event" and not df.empty:
            # Text states ("rain", "none", "on"): only unavailable/unknown is missing.
            st = df["state"].astype(str).str.strip().str.lower()
            df = df.assign(value=st.map(lambda x: float("nan") if x in missing_text else 0.0))
        per_entity[e.key] = df[["ts", "value"]]
    return gapmod.build_report(coverage, per_entity, start, end, settings.gaps.max_missing_fraction)


class Service:
    def __init__(self, settings: Settings, secrets: Secrets | None = None):
        self.s = settings
        self.secrets = secrets or Secrets()
        self.db = Database(self.secrets.require_dsn())
        self.stop = asyncio.Event()
        self.exit_code = 0
        self.status: dict = {"started_at": utcnow().isoformat(), "jobs": {}}

    def _status_path(self) -> Path:
        return Path(self.s.storage.data_path) / "status.json"

    def _record(self, job: str, ok: bool, detail=None) -> None:
        self.status["jobs"][job] = {"at": utcnow().isoformat(), "ok": ok, "detail": detail}
        mem = process_memory()
        if mem:
            self.status["process"] = {"at": utcnow().isoformat(), **mem}
        try:
            self._status_path().write_text(json.dumps(self.status, indent=2, default=str))
        except OSError:
            pass

    async def _job(self, name: str, fn, *args):
        try:
            check_disk(self.s)
            result = await asyncio.to_thread(fn, *args)
            self._record(name, True, result if isinstance(result, (dict, int, str)) else None)
        except (DiskLow, psycopg.errors.DiskFull) as e:
            log.critical("DISK: %s", e)
            self._record(name, False, str(e))
            self.exit_code = EXIT_DISK
            self.stop.set()
        except Unavailable as e:   # the other side's trouble: one line, no traceback
            log.warning("job %s failed: %s", name, e)
            self._record(name, False, str(e))
        except Exception as e:
            log.exception("job %s failed", name)
            self._record(name, False, str(e))

    async def run(self) -> int:
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(max_workers=JOB_THREADS, thread_name_prefix="nevis-job"))
        check_disk(self.s)
        self._check_settings_file()
        if self.db.ensure_database():
            log.info("created the database for this site")
        self.db.init_schema()
        self.db.sync_pairing(self.s.pairing)
        self._web_role()
        try:
            ingestor = Ingestor.from_env(self.s, self.db, self.secrets)
            ingestor.on_status = lambda ok, detail: self._record("ha_live", ok, detail)
        except RuntimeError as e:
            # No HA config at all: still log forecasts, which need none.
            log.critical("Home Assistant ingest disabled: %s. Forecast logging continues.", e)
            self._record("ha_live", False, str(e))
            ingestor = None

        # A start-up run queued before the scheduler starts must not be dropped
        # as "missed" when start-up takes more than the default 1 s grace.
        sched = AsyncIOScheduler(timezone="UTC", job_defaults={"misfire_grace_time": 600, "coalesce": True})
        sched.add_job(self._job, "cron", minute=self.s.open_meteo.fetch_minute,
                      args=["forecasts", log_forecasts, self.s, self.db], id="forecasts")
        # One round at start too, so a fresh deploy is visibly working within
        # a minute rather than at the next scheduled minute.
        sched.add_job(self._job, args=["forecasts", log_forecasts, self.s, self.db], id="forecasts_now")
        if ingestor is not None:
            sched.add_job(self._job, "cron", minute="*/15",
                          args=["rollup", lambda: ingestor.rollup(utcnow() - timedelta(hours=72), utcnow())], id="rollup")
            if self.s.catchment.enabled:
                sched.add_job(self._job, "cron", hour=4, minute=20,
                              args=["catchment", lambda: ingestor.catchment().as_dict()], id="catchment")
        if self.s.arome is not None and self.s.arome.enabled:
            from . import arome

            args = [self.s.arome, self.s.site, self.db, None, None, Path(self.s.storage.data_path)]
            sched.add_job(self._job, "cron", minute=self.s.arome.check_minute,
                          args=["arome", arome.log_arome, *args], id="arome", max_instances=1, coalesce=True)
            sched.add_job(self._job, args=["arome", arome.log_arome, *args], id="arome_now")
        if self.s.quality.enabled:
            from nevis_forecast.verify import quality

            # After the :25 radar check, so the radar hours are cached.
            sched.add_job(self._job, "cron", minute=35, args=["quality", quality.run, self.s, self.db],
                          id="quality", max_instances=1, coalesce=True)
            sched.add_job(self._job, args=["quality", quality.run, self.s, self.db], id="quality_now")
        sched.add_job(self._job, "cron", hour=5, minute=0,
                      args=["gaps", lambda: self._log_gaps()], id="gaps")
        if self.s.mos.enabled:
            from nevis_forecast.mos import model as mos

            m = self.s.mos
            sched.add_job(self._job, "cron", day_of_week=m.train_day_of_week, hour=m.train_hour, minute=m.train_minute,
                          args=["mos", mos.train, self.s, self.db], id="mos")
            sched.add_job(self._job, args=["mos", mos.train, self.s, self.db], id="mos_now")
        if self.s.verification.calibration.enabled:
            from nevis_forecast.verify import calibrate

            sched.add_job(self._job, "cron", hour=5, minute=30,
                          args=["calibration", calibrate.run, self.s, self.db], id="calibration")
            sched.add_job(self._job, args=["calibration", calibrate.run, self.s, self.db], id="calibration_now")
        if self.s.climate.enabled:
            from nevis_forecast.climate import job as climate

            c = self.s.climate
            sched.add_job(self._job, "cron", hour=c.update_hour, minute=c.update_minute,
                          args=["climate", climate.update, self.s, self.db], id="climate")
            # At start too: the first run back-fills 1991 onward (one request).
            sched.add_job(self._job, args=["climate", climate.update, self.s, self.db], id="climate_now")
        sched.add_job(self._job, "cron", day_of_week="mon", hour=6, minute=0,
                      args=["verify", lambda: str(report.run(self.s, self.db, utcnow() - timedelta(days=90), utcnow())[1])],
                      id="verify")
        self._mf_radar_job(sched)
        nowcast, publisher = self._nowcast_job()
        if publisher is not None:
            # Independent of the nowcast job, so a hung cycle still shows its age.
            sched.add_job(publisher.tick, "interval", seconds=60, id="nowcast_age", max_instances=1, coalesce=True)
        if nowcast is None and publisher is not None:
            # No nowcast at this site: still publish the 24 h forecast and the rest.
            sched.add_job(self._job, "cron", minute="4-59/10", args=["publish", publisher.publish_nowcast, None],
                          id="publish", max_instances=1, coalesce=True)
            sched.add_job(self._job, args=["publish", publisher.publish_nowcast, None], id="publish_now")
        if nowcast is not None:
            # GOES-19 full-disk scans start on the 10 minutes and land in the
            # bucket ~11 min later; run 2 min after each lands.
            sched.add_job(self._job, "cron", minute="2-59/10", args=["nowcast", nowcast.run_once], id="nowcast",
                          max_instances=1, coalesce=True)
            sched.add_job(self._job, args=["nowcast", nowcast.run_once], id="nowcast_now")
            sched.add_job(self._job, "cron", hour=3, minute=40, args=["goes_prune", nowcast.prune], id="goes_prune")
            im = self.s.nowcast.imminent
            if im.enabled:
                from nevis_forecast.nowcast.imminent import SoonJob

                soon = SoonJob(nowcast, publisher)
                # Odd minutes: MRMS frames are stamped on even minutes and
                # land about a minute later.
                sched.add_job(self._job, "cron", minute=f"1-59/{im.every_minutes}", args=["soon", soon.run_once],
                              id="soon", max_instances=1, coalesce=True)
        sched.start()

        live = asyncio.create_task(self.supervise_live(ingestor)) if ingestor is not None else None
        await self.stop.wait()
        if live is not None:
            live.cancel()
        sched.shutdown(wait=False)
        if publisher is not None:
            publisher.close()
        return self.exit_code

    def _check_settings_file(self) -> None:
        from nevis_forecast.config import missing_sections

        try:
            missing = missing_sections()
        except Exception as e:  # a diagnostic must never stop the service
            log.debug("settings comparison skipped: %s", e)
            return
        if missing:
            msg = (f"settings.yaml is older than this image: missing {', '.join(missing)}. Those features are off. "
                   "Merge in the new sections, or replace the file with the image's copy "
                   "(README → Updating) and restart.")
            log.critical(msg)
            self._record("settings", False, msg)
        else:
            self._record("settings", True, None)

    def _web_role(self) -> None:
        pw = self.secrets.nevis_web_db_password
        if not pw or not pw.get_secret_value():
            log.warning("NEVIS_WEB_DB_PASSWORD not set: the web container uses the read-write login")
            return
        try:
            self.db.ensure_readonly_role(self.secrets.nevis_web_db_user, pw.get_secret_value())
            log.info("read-only database login %s ready for the web container", self.secrets.nevis_web_db_user)
        except Exception as e:  # never block ingest over the web's login
            log.error("could not set up the read-only web login: %s", e)

    def _mf_radar_job(self, sched) -> bool:
        """Antilles radar archive: only inside the mosaic, only with a key."""
        from . import mfradar

        cfg = self.s.mf_radar
        key = self.secrets.meteofrance_api_key
        if not cfg.enabled or not mfradar.covers(self.s.site):
            return False
        if key is None or not key.get_secret_value():
            log.warning("Antilles radar archive off: METEOFRANCE_API_KEY is not set")
            return False
        sched.add_job(self._job, "interval", seconds=cfg.check_seconds,
                      args=["mf_radar", mfradar.archive_once, cfg, self.secrets],
                      id="mf_radar", max_instances=1, coalesce=True, next_run_time=utcnow())
        # The /1km page: our 1 km maps scored against this radar, hourly.
        from nevis_forecast.verify import onekm

        sched.add_job(self._job, "cron", minute=25, args=["onekm_verify", onekm.run, self.s, self.db],
                      id="onekm_verify", max_instances=1, coalesce=True)
        sched.add_job(self._job, args=["onekm_verify", onekm.run, self.s, self.db], id="onekm_verify_now")
        return True

    def _nowcast_job(self):
        """The nowcast, if configured, and the MQTT publisher, if configured;
        each works without the other. Without MQTT_HOST everything is still
        stored and shown on the web page."""
        publisher = None
        if self.s.mqtt.enabled and self.secrets.mqtt_host:
            from nevis_forecast.publish.mqtt import MqttPublisher, extras_from_db

            publisher = MqttPublisher(self.s, self.secrets, extras_from_db(self.s, self.db))
        else:
            log.warning("MQTT publishing off: set MQTT_HOST in .env to publish entities to Home Assistant")
        if self.s.goes is None or not self.s.goes.enabled:
            log.warning("GOES nowcast off: settings.yaml has %s",
                        "goes.enabled: false" if self.s.goes else "no `goes` section")
            return None, publisher
        from nevis_forecast.nowcast.job import NowcastJob

        return NowcastJob(self.s, self.db, publisher=publisher), publisher

    async def supervise_live(self, ingestor, retry_s: float = LIVE_RETRY_S) -> None:
        """Keep live HA ingest running without ever taking the scheduler
        down with it. Forecast logging needs nothing from Home Assistant, and
        every hour it misses is lost for good, so an HA problem — missing
        entities, a rejected token, the VPN down — is logged at CRITICAL and
        recorded in status.json, then retried, while forecasts keep logging."""
        while not self.stop.is_set():
            try:
                await ingestor.run_live(self.stop)
            except asyncio.CancelledError:
                raise
            except HAError as e:
                log.critical("live HA ingest down, retrying in %.0f min: %s", retry_s / 60, e)
                self._record("ha_live", False, str(e))
            except Exception as e:
                log.critical("live HA ingest crashed, retrying in %.0f min: %r", retry_s / 60, e, exc_info=True)
                self._record("ha_live", False, repr(e))
            try:
                await asyncio.wait_for(self.stop.wait(), timeout=retry_s)
            except asyncio.TimeoutError:
                pass

    def _log_gaps(self) -> str:
        r = gap_report(self.s, self.db, self.s.gaps.default_days)
        (log.info if r.passed else log.warning)(
            "gap report %s: worst missing %.2f%%", "PASS" if r.passed else "FAIL", 100 * r.worst_fraction
        )
        return f"{'PASS' if r.passed else 'FAIL'} {r.worst_fraction:.4f}"
