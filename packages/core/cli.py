"""`nevis` command line."""

from __future__ import annotations

import argparse
import json
import asyncio
import logging
import sys
from datetime import timedelta

from .config import Secrets, load_settings
from .timeutil import parse_ts, utcnow


def _db(secrets: Secrets):
    from .db import Database

    return Database(secrets.require_dsn())


def main(argv: list[str] | None = None) -> int:
    """Expected failures (HA unreachable, bad token, missing entities, bad
    config) print one clear message, not a traceback. Use -v for the trace."""
    from nevis_forecast.obs.ha_client import HAError

    verbose = argv is not None and ("-v" in argv or "--verbose" in argv) or "-v" in sys.argv or "--verbose" in sys.argv
    try:
        return _main(argv)
    except (HAError, RuntimeError, ValueError, FileNotFoundError) as e:
        if verbose:
            raise
        print(f"error: {e}", file=sys.stderr)
        return 2


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nevis", description="Nevis hyperlocal forecast")
    p.add_argument("--config", help="path to settings.yaml (default: $NEVIS_CONFIG)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db", help="apply the schema (idempotent)")
    sub.add_parser("check-entities", help="confirm every configured entity exists in HA and show units")
    b = sub.add_parser("backfill", help="pull HA history into the database (idempotent)")
    b.add_argument("--days", type=float, default=10)
    b.add_argument("--start", help="ISO-8601 UTC start (overrides --days)")
    b.add_argument("--end", help="ISO-8601 UTC end (default now)")
    sub.add_parser("log-forecasts", help="fetch and store one round of Open-Meteo forecasts")
    sub.add_parser("log-arome", help="store the newest complete AROME-Antilles run, if not stored yet")
    r = sub.add_parser("rollup", help="recompute hourly observations")
    r.add_argument("--days", type=float, default=3)
    sub.add_parser("catchment", help="recompute the catchment ratio estimate")
    sub.add_parser("mos-train", help="Phase 2: build cases, train, compare on held-out days, promote if better")
    sub.add_parser("climate", help="update the long rain record (ERA5 1991-, ONI) and print where this year stands")
    g = sub.add_parser("gaps", help="observation gap report")
    g.add_argument("--days", type=int)
    v = sub.add_parser("verify", help="score baselines and raw models; write report")
    v.add_argument("--days", type=float, default=90)
    v.add_argument("--out", help="report directory (default from settings)")
    sub.add_parser("nowcast", help="run one GOES nowcast cycle: fetch frames, nowcast, store (no MQTT)")
    gr = sub.add_parser("goes-record", help="record small GOES-format fixture files of the domain")
    gr.add_argument("--start", required=True, help="ISO-8601 UTC time of the first scan")
    gr.add_argument("--frames", type=int, default=6)
    gr.add_argument("--out", required=True)
    sub.add_parser("run", help="run the service: live ingest + scheduled jobs")
    w = sub.add_parser("web", help="serve the web page, JSON API and /health")
    w.add_argument("--host", help="default from settings (0.0.0.0)")
    w.add_argument("--port", type=int, help="default from settings (8080)")
    w.add_argument("--demo", action="store_true", help="synthetic data, no database; for developing the page")

    a = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if a.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not a.verbose:
        # One line per HTTP range request (7 per satellite frame) is noise.
        logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = load_settings(a.config)
    secrets = Secrets()
    if a.cmd not in ("run", "web"):  # the service records it itself
        from .config import missing_sections

        try:
            stale = missing_sections(a.config)
        except Exception:
            stale = []
        if stale:
            print(f"warning: settings.yaml is older than this image: missing {', '.join(stale)} "
                  "(README → Updating)", file=sys.stderr)

    if a.cmd == "init-db":
        db = _db(secrets)
        db.init_schema()
        db.sync_pairing(settings.pairing)
        print("schema applied")
        pw = secrets.nevis_web_db_password
        if pw and pw.get_secret_value():
            db.ensure_readonly_role(secrets.nevis_web_db_user, pw.get_secret_value())
            print(f"read-only login {secrets.nevis_web_db_user} ready")
        return 0

    if a.cmd == "web":
        import uvicorn

        from nevis_forecast.web.app import create_app

        if a.demo:
            from nevis_forecast.web.demo import DemoDatabase

            db = DemoDatabase(settings.forecast_models())
        else:
            db = _db(secrets)
        app = create_app(settings, db, demo=a.demo)
        uvicorn.run(app, host=a.host or settings.web.host, port=a.port or settings.web.port,
                    log_level="debug" if a.verbose else "info")
        return 0

    if a.cmd == "run":
        from nevis_forecast.obs.service import Service

        return asyncio.run(Service(settings, secrets).run())

    if a.cmd == "nowcast":
        from nevis_forecast.nowcast.job import NowcastJob

        db = _db(secrets)
        db.init_schema()
        job = NowcastJob(settings, db)
        out = job.run_once()
        res = job.last
        print(f"status {out['status']} ({out['method']}), frame {out['frame_time']}, ingest {out['ingest']}")
        if out["detail"]:
            print(out["detail"])
        if res is not None and res.current:
            for name in res.points:
                for h in (1, 2, 3):
                    w = res.window(name, res.issued_at, h, settings.verification.rain_threshold_mm)
                    if w:
                        print(f"  {name:5s} next {h} h: P(rain) {w['prob']:.0%}, mean {w['mean_mm']:.1f} mm "
                              f"(p10 {w['p10_mm']:.1f}, p90 {w['p90_mm']:.1f})")
            print("  (IR cloud-top PROXY — not a measurement; unverified)")
        return 0 if res is not None and res.current else 1

    if a.cmd == "goes-record":
        from pathlib import Path

        from nevis_forecast.goes.record import record

        for p_, size in record(settings, parse_ts(a.start), a.frames, Path(a.out)):
            print(f"{p_}  {size / 1e3:.0f} kB")
        return 0

    if a.cmd == "mos-train":
        from nevis_forecast.mos import model as mos

        print(json.dumps(mos.train(settings, _db(secrets)), indent=2, default=str))
        return 0
    if a.cmd == "climate":
        from nevis_forecast.climate import job as climate

        db = _db(secrets)
        print(climate.update(settings, db))
        sm = climate.summarize(settings, db)
        if sm.get("status") != "ok":
            print(sm.get("status"))
            return 0
        print(f"as of {sm['as_of']} ({sm['source']}; normal = {sm['baseline'][0]}–{sm['baseline'][1]})")
        for w in sm["windows"]:
            print(f"  last {w['days']:>3} d: {w['total_mm']} mm = {w['pct_of_normal']}% of normal, "
                  f"percentile {w['percentile']} ({w['label']})")
        for k, v in sm["spi"].items():
            print(f"  {k.upper()} {v['month']}: {v['value']:+.2f} {v['label']}")
        if sm.get("enso"):
            e = sm["enso"]
            print(f"  ENSO: ONI {e['oni']:+.2f} ({e['season']}), {e['label']}")
        return 0
    if a.cmd == "log-arome":
        from pathlib import Path

        from nevis_forecast.obs.arome import log_arome

        if settings.arome is None or not settings.arome.enabled:
            print("arome is not enabled in settings.yaml")
            return 1
        out = log_arome(settings.arome, settings.site, _db(secrets), cache_dir=Path(settings.storage.data_path))
        print(out)
        return 0 if out["status"] in ("stored", "current", "duplicate", "waiting") else 1

    if a.cmd == "log-forecasts":
        from nevis_forecast.obs.service import log_forecasts

        res = log_forecasts(settings, _db(secrets))
        return 1 if res["failures"] and not res["stored"] else 0

    if a.cmd == "gaps":
        from nevis_forecast.obs.service import gap_report

        rep = gap_report(settings, _db(secrets), a.days or settings.gaps.default_days)
        print(rep.to_markdown())
        return 0 if rep.passed else 2

    if a.cmd == "verify":
        from nevis_forecast.verify import report

        md, path = report.run(settings, _db(secrets), utcnow() - timedelta(days=a.days), utcnow(), a.out)
        print(md)
        if path:
            print(f"\nwritten: {path}")
        return 0

    from nevis_forecast.obs.ingest import Ingestor

    ing = Ingestor.from_env(settings, _db(secrets) if a.cmd != "check-entities" else None, secrets)
    if a.cmd == "check-entities":
        for eid, unit in ing.check_entities().items():
            print(f"ok  {eid}  [{unit or 'no unit'}]")
        return 0
    if a.cmd == "backfill":
        end = parse_ts(a.end) if a.end else utcnow()
        start = parse_ts(a.start) if a.start else end - timedelta(days=a.days)
        n = ing.backfill(start, end)
        ing.rollup(start, end)
        print(f"{n} new observation rows")
        return 0
    if a.cmd == "rollup":
        print(f"{ing.rollup(utcnow() - timedelta(days=a.days), utcnow())} hourly rows")
        return 0
    if a.cmd == "catchment":
        est = ing.catchment()
        print("catchment ratio — ESTIMATE")
        for k, v in est.as_dict().items():
            print(f"  {k}: {v}")
        guess = settings.catchment.dashboard_guess_gal_per_inch
        if guess and est.rolling_median:
            print(f"  vs dashboard guess {guess:.0f} gal/in: {est.rolling_median / guess - 1:+.0%}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
