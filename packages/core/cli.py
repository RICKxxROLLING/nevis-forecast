"""`nevis` command line."""

from __future__ import annotations

import argparse
import json
import asyncio
import logging
import sys
from datetime import datetime, timedelta, timezone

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
    gh = sub.add_parser("gauge-history", help="import the scored gauge's hourly rain from HA's long-term statistics "
                                              "(for the climate card's gauge line; not used in scores)")
    gh.add_argument("--start", help="ISO-8601 UTC start (default 1 January of last year)")
    gh.add_argument("--end", help="ISO-8601 UTC end (default now)")
    sub.add_parser("log-forecasts", help="fetch and store one round of Open-Meteo forecasts")
    sub.add_parser("log-arome", help="store the newest complete AROME-Antilles run, if not stored yet")
    r = sub.add_parser("rollup", help="recompute hourly observations")
    r.add_argument("--days", type=float, default=3)
    sub.add_parser("catchment", help="recompute the catchment ratio estimate")
    sub.add_parser("mos-train", help="Phase 2: build cases, train, compare on held-out days, promote if better")
    sub.add_parser("climate", help="update the long rain record (ERA5 1991-, ONI) and print where this year stands")
    qp = sub.add_parser("quality", help="recompute station data-quality flags and print each station's health")
    qp.add_argument("--days", type=float, help="hours to re-check, in days (default quality.days)")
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
    wr = sub.add_parser("wrf", help="Phase 3 trial (in development): WRF 9/3/1 km on the PC")
    wr.add_argument("action", choices=["plan", "namelists", "fetch", "arpege", "run", "store", "experiment",
                                       "experiments", "terrain"])
    wr.add_argument("--wrf-config", help="default config/wrf.yaml")
    wr.add_argument("--cycle", help="cycle as YYYYMMDDHH (default: newest ready one)")
    wr.add_argument("--steps", help="comma-separated subset of: fetch,geogrid,ungrib,metgrid,real,wrf,post,store")
    wr.add_argument("--dry-run", action="store_true", help="print what would run")
    wr.add_argument("--lead", type=int, help="forecast length in hours (default from wrf.yaml; short for a benchmark)")
    wr.add_argument("--name", help="experiment: which one (default: the next not yet run)")
    wr.add_argument("--force", action="store_true", help="experiment: start even outside the daytime window")
    wr.add_argument("--job", choices=["nightly", "test"], default="nightly",
                    help="run: label its containers; 'test' is paused for games like an experiment and is never "
                         "taken for the nightly forecast")
    wr.add_argument("--no-promote", action="store_true",
                    help="run/plan/namelists: config/wrf.yaml as it is, not the best experiment so far")
    wr.add_argument("--check", nargs="*", metavar="GEO_EM",
                    help="terrain: only report the island peaks in these geo_em files (none given: every one "
                         "under the work dir)")
    wr.add_argument("--geogrid", action="store_true",
                    help="terrain: also run geogrid alone (seconds) for the E_fine_terrain grids, in "
                         "work_dir/terrain-check, and report their peaks")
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

    if a.cmd == "quality":
        from nevis_forecast.verify import quality

        db = _db(secrets)
        print(quality.run(settings, db, a.days))
        for st in quality.health(settings, db)["stations"]:
            sensors = ", ".join(f"{x['key']} ({'/'.join(x['flags'])})" for x in st["sensors"]) or "none"
            print(f"{st['station']:<12} {st['status']:<8} rain {st['rain']['mm']} mm in "
                  f"{st['rain']['usable']}/{st['rain']['hours']} usable hours; flagged: {sensors}")
        return 0

    if a.cmd == "gaps":
        from nevis_forecast.obs.service import gap_report

        rep = gap_report(settings, _db(secrets), a.days or settings.gaps.default_days)
        print(rep.to_markdown())
        return 0 if rep.passed else 2

    if a.cmd == "wrf":
        return _wrf(a, settings, secrets)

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
    if a.cmd == "gauge-history":
        end = parse_ts(a.end) if a.end else utcnow()
        start = parse_ts(a.start) if a.start else datetime(end.year - 1, 1, 1, tzinfo=timezone.utc)
        key, n = ing.gauge_history(start, end)
        print(f"{n} hourly rows stored as {key}")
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


def _wrf(a, settings, secrets) -> int:
    """Phase 3 trial on the PC. The house point comes from settings (and so
    from NEVIS_LATITUDE / NEVIS_LONGITUDE), never from config/wrf.yaml."""
    from datetime import UTC, datetime
    from pathlib import Path

    from nevis_forecast.wrf import config as wcfg, namelist, runner

    cfg = wcfg.load(a.wrf_config)
    if a.action == "terrain":
        return _wrf_terrain(a, cfg)
    if a.action in ("experiment", "experiments"):
        return _wrf_experiment(a, cfg, settings, secrets)
    base, promoted = cfg, None
    if a.action in ("run", "plan", "namelists") and a.job == "nightly" and not a.no_promote:
        # The best physics experiment so far, if one qualifies (wrf/promote.py).
        from nevis_forecast.wrf import promote

        try:
            cfg, promoted = promote.nightly_config(cfg)
        except Exception as e:                   # never lose a night over the choice
            print(f"promotion skipped: {e}")
            cfg, promoted = base, None
    if a.lead:
        cfg = cfg.model_copy(update={"run": cfg.run.model_copy(update={"lead_hours": a.lead})})
        base = base.model_copy(update={"run": base.run.model_copy(update={"lead_hours": a.lead})})
    cycle = (datetime.strptime(a.cycle, "%Y%m%d%H").replace(tzinfo=UTC) if a.cycle
             else runner.latest_cycle(cfg, utcnow()))
    r = runner.Runner(cfg, cycle, dry_run=a.dry_run or a.action in ("plan", "namelists"), job=a.job)
    lay = r.layout
    lat, lon = settings.site.latitude, settings.site.longitude

    if a.action == "plan":
        print(f"cycle {cycle:%Y-%m-%d %H}Z, lead {cfg.run.lead_hours} h, layout {runner.layout_id(cfg)}")
        for d in lay.domains:
            print(f"  {d.name} {d.spec.name:14s} {d.spec.dx_km:g} km {d.spec.e_we}x{d.spec.e_sn} "
                  f"({d.width_km:.0f}x{d.height_km:.0f} km) dt {d.time_step_s:g} s "
                  f"parent start ({d.i_parent_start},{d.j_parent_start}) {d.bounds(lay.projection)}")
        inner = lay.domains[-1]
        print(f"  house inside {inner.name} with 10 km to spare: {inner.contains(lay.projection, lat, lon, 10)}")
        for w in lay.work(cfg.run.lead_hours, cfg.run.e_vert):
            print(f"  work {w['domain']}: {w['columns']} columns x {w['steps']} steps = {w['share']:.0%} of the run")
        print(f"  kill criterion: compute under {cfg.run.lead_hours * cfg.run.max_wall_fraction:g} h")
        from nevis_forecast.wrf.domain import place

        for ds in cfg.downscale:
            g = place(cfg.downscale_layout_config(ds)).domains[-1]
            print(f"  downscale {ds.domain.name} ({ds.model}, after the forecast is stored{'' if ds.enabled else ', off'}): "
                  f"{g.spec.dx_km:g} km {g.spec.e_we}x{g.spec.e_sn} from d{ds.parent:02d}, parent start "
                  f"({g.i_parent_start},{g.j_parent_start}) {g.bounds(lay.projection)}")
        return 0

    if a.action == "namelists":
        out = Path(cfg.work_dir) / "preview"
        out.mkdir(parents=True, exist_ok=True)
        (out / "namelist.wps").write_text(namelist.wps(cfg, lay, cycle, r.cpath(r.static)), encoding="utf-8")
        (out / "namelist.input").write_text(namelist.wrf_input(cfg, lay, cycle, 34, 4), encoding="utf-8")
        print(f"wrote {out / 'namelist.wps'} and {out / 'namelist.input'} (level counts are placeholders "
              "until a real metgrid run)")
        return 0

    def store(run_dir: Path) -> None:
        import gzip

        from nevis_forecast.timeutil import parse_ts

        text = (run_dir / "forecast.json").read_text(encoding="utf-8")
        doc = json.loads(text)
        run = doc["run"]
        for k in ("fetched_at", "model_init_time"):
            run[k] = parse_ts(run[k])
        run["raw_gz"] = gzip.compress(text.encode())
        vals = [(v, parse_ts(t), x) for v, t, x in doc["values"]]
        db = _db(secrets)
        rid = db.insert_forecast_run(run, vals)
        print(f"stored {run['model']} {cycle:%Y%m%d%H}: run {rid}, {len(vals)} values")
        if (run_dir / "fields.npz").is_file():
            from nevis_forecast.wrf import post as wpost

            log = json.loads((run_dir / "run_log.json").read_text(encoding="utf-8")) if (run_dir / "run_log.json").is_file() else {}
            # In a nightly run the store step comes before the log's total.
            compute = log.get("compute_seconds") or round(sum(s["seconds"] for s in log.get("steps", [])), 1) or None
            db.insert_wrf_field(wpost.field_row(run_dir / "fields.npz", run["model_init_time"], run["fetched_at"],
                                                run["model"], {"compute_seconds": compute,
                                                               "physics": promoted or "config/wrf.yaml"}))
            print("stored the map for the page")

    def store_extra(npz: Path, model: str, detail: dict) -> None:
        from nevis_forecast.wrf import post as wpost

        _db(secrets).insert_wrf_verify_field(wpost.field_row(npz, cycle, utcnow(), model, detail))
        print(f"stored the {detail.get('domain')} map ({model}, verification only)")

    if a.action == "fetch":
        r.run(lat, lon, steps=["fetch"])
        print(f"GFS files in {r.run_dir / 'gfs'}")
        return 0
    if a.action == "store":
        store(r.run_dir)
        return 0
    if a.action == "arpege":
        # Bank a cycle's ARPEGE (cut to the domain, a few MB a time) in the
        # archive before Météo-France's store drops it (~2 weeks), with no
        # WRF run: experiments can then re-run that night from it.
        files = r.fetch_arpege()
        print(f"ARPEGE {cycle:%Y%m%d%H}: {len(files)} files, archived in {cfg.arpege.archive_dir}")
        return 0
    steps = a.steps.split(",") if a.steps else None
    can_store = bool(secrets.nevis_dsn) or a.dry_run
    rec = r.run(lat, lon, steps=steps, store=store if can_store else None,
                store_extra=store_extra if can_store else None)
    if promoted and rec["status"] != "ok" and not a.dry_run:
        # The adopted experiment failed: never again (unless it is pinned:
        # tomorrow tries it again), and if it failed early (real.exe refusing
        # a setting takes seconds), run tonight on config/wrf.yaml.
        from nevis_forecast.wrf import promote

        promote.mark_failed(base, promoted)
        spent = sum(s.get("seconds", 0) for s in rec.get("steps", []))
        print(f"{promoted} failed after {spent:.0f} s; "
              + ("pinned, so the next night tries it again" if promoted == base.promote.pin
                 else "it won't be adopted again"))
        if spent < 1800:
            promoted = None
            r = runner.Runner(base, cycle, job=a.job)
            rec = r.run(lat, lon, steps=steps, store=store if can_store else None,
                        store_extra=store_extra if can_store else None)
    if a.dry_run:
        print("\n".join(r.commands))
    print(json.dumps({k: rec[k] for k in ("status", "compute_seconds", "limit_seconds", "within_limit")}))
    return 0 if rec["status"] == "ok" else 1


def _wrf_terrain(a, cfg) -> int:
    """Build the finer 1 km terrain (Copernicus GLO-90) and its GEOGRID.TBL
    in the WPS geography folder for the E_fine_terrain experiment, then
    report the island peaks in the geo_em files there are. --check only
    reports."""
    import subprocess
    from pathlib import Path

    from nevis_forecast.wrf import terrain

    geog = Path(cfg.geog_dir).expanduser()
    work = Path(cfg.work_dir).expanduser()
    if a.check is None:
        tbl = "/opt/WPS/geogrid/GEOGRID.TBL"
        if cfg.executor == "docker":
            text = subprocess.run(["docker", "run", "--rm", cfg.image, "cat", tbl], check=True,
                                  capture_output=True, text=True).stdout
        else:
            text = Path(tbl).read_text(encoding="utf-8")
        info = terrain.build(geog, text, work / "static" / "cop90-tiles")
        print(f"built {info['dir']}: {info['tiles']} land tiles, {info['shape'][1]}x{info['shape'][0]} points, "
              f"highest {info['max_m']:.0f} m; table {geog / terrain.TBL_DIR / 'GEOGRID.TBL'}")
    if a.geogrid:
        from datetime import UTC, datetime

        from nevis_forecast.wrf import experiments as wx, runner

        # Its own folder: never the nightly's or the experiment's static
        # fields, and no run log, so the experiment still counts as not run.
        exp = wx.configure(cfg, wx.load(), "E_fine_terrain")
        exp = exp.model_copy(update={"work_dir": str(work / "terrain-check")})
        for c in (exp, *(exp.downscale_layout_config(ds) for ds in exp.downscale)):
            runner.Runner(c, datetime(2026, 12, 1, tzinfo=UTC), job="experiment").step_geogrid()
    files = [Path(p) for p in a.check] if a.check else sorted(
        f for pat in ("static/*/geo_em.d0*.nc", "terrain-check/static/*/geo_em.d0*.nc",
                      "experiments/*/static/*/geo_em.d0*.nc") for f in work.glob(pat))
    for f in files:
        rows = terrain.geo_em_peaks(f)
        print(f"{f}:")
        for r in rows:
            print(f"  {r['peak']:30s} {r['grid_m']:5d} m of {r['real_m']} m ({r['share']:.0%})")
    return 0


def _wrf_experiment(a, base, settings, secrets) -> int:
    """Physics screen: one past night with one change, by day; only its maps
    are stored (exp:<name>:<model> in wrf_verify_field)."""
    from datetime import UTC, datetime

    from nevis_forecast.wrf import experiments as wx, post as wpost, runner

    spec = wx.load()
    if a.action == "experiments":
        for row in wx.table(base, spec):
            print(f"{row['name']:22s} {row['cycle']}  {row['status'] or 'not run'}")
        return 0
    if a.name and a.cycle:
        name, cycle = a.name, a.cycle
    else:
        nxt = wx.next_pending(base, spec)
        if nxt is None:
            print("every experiment has run")
            return 0
        name, cycle = nxt
    now = datetime.now(UTC)
    if not a.force and not a.dry_run and not wx.can_start(now, spec, name):
        print(f"not starting {name} {cycle}: it would not finish before {spec.get('finish_by_utc')} UTC")
        return 3
    cfg = wx.configure(base, spec, name)
    cyc = datetime.strptime(cycle, "%Y%m%d%H").replace(tzinfo=UTC)
    # Even a forced run stops itself just before the next nightly run.
    r = runner.Runner(cfg, cyc, dry_run=a.dry_run, job="experiment", stop_at=wx.stop_at(now, spec))
    lat, lon = settings.site.latitude, settings.site.longitude
    db = None if a.dry_run or not secrets.nevis_dsn else _db(secrets)

    def store(run_dir):
        if db is not None:
            db.insert_wrf_verify_field(wpost.field_row(run_dir / "fields.npz", cyc, utcnow(),
                                                       wx.model_name(name, cfg.store.model), {"experiment": name}))

    def store_extra(npz, model, detail):
        if db is not None:
            db.insert_wrf_verify_field(wpost.field_row(npz, cyc, utcnow(), wx.model_name(name, model),
                                                       {**detail, "experiment": name}))

    steps = ["fetch", "geogrid", "ungrib", "metgrid", "real", "wrf", "post", "store", "downscale"]
    print(f"experiment {name} on {cycle}, lead {cfg.run.lead_hours} h, in {cfg.work_dir}")
    rec = r.run(lat, lon, steps=steps, store=store, store_extra=store_extra)
    if a.dry_run:
        print(chr(10).join(r.commands))
    print(json.dumps({k: rec.get(k) for k in ("status", "compute_seconds", "downscale")}, default=str))
    return 0 if rec["status"] == "ok" else 1
