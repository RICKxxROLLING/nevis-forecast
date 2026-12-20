"""One WRF cycle, step by step, with every step timed.

    fetch     GFS boundary files (gfs.py); with `parent: arpege` also
              ARPEGE's, cut to the same box (arpege.py)
    geogrid   static fields, once per domain layout (reused after)
    ungrib    GFS GRIB → WPS intermediate files (ARPEGE: two passes, its
              atmosphere and GFS's soil, vtables.py)
    metgrid   onto the domains
    real      initial and boundary conditions (namelist.input written first,
              with the level counts read from the met_em files)
    wrf       the forecast
    post      house point → FetchedRun JSON in the run dir
    store     into the database (needs NEVIS_DSN on the PC)
    downscale extra 1 km grids (Guadeloupe) from the hourly 3 km output,
              after the forecast is stored: verification only

Each external step runs in the WRF image (`executor: docker`) with the work
dir at /work and the static geography at /geog, or as-is when this already
runs inside the image (`executor: local`). The run log records how long each
step took and whether the cycle met the kill criterion: done in under half
its lead time (PLAN §7).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shlex
import shutil
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from . import arpege, gfs, namelist, pause, post, soil, vtables
from .config import Downscale, WrfConfig
from .domain import Layout, place
from .ncio import NcFile

log = logging.getLogger(__name__)

WORK_MOUNT = "/work"
WRF_HOME = "/opt/WRF"
STEPS = ["fetch", "geogrid", "ungrib", "metgrid", "real", "wrf", "post", "store", "downscale"]
THOMPSON_TABLES = ["freezeH2O.dat", "qr_acr_qg_V4.dat", "qr_acr_qsV2.dat"]


def layout_id(cfg: WrfConfig) -> str:
    """Geogrid output depends only on the domains; a changed layout gets a
    new static dir instead of reusing the wrong geo_em files."""
    # Output settings don't change the static fields.
    doms = [d.model_dump(exclude={"history_minutes"}) for d in cfg.domains]
    # Geogrid settings (finer terrain) change them too; none = the old id.
    geo = cfg.wps_namelist.get("geogrid")
    raw = json.dumps([*doms, geo] if geo else doms, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:10]


def latest_cycle(cfg: WrfConfig, now: datetime, ready_after_hours: float = 4.0) -> datetime:
    """The newest cycle at cfg.run.cycle_hour whose GFS should be complete
    (NOMADS finishes the 0.25° files ~3.5–4 h after the cycle)."""
    c = (now - timedelta(hours=ready_after_hours)).replace(hour=cfg.run.cycle_hour, minute=0, second=0,
                                                            microsecond=0)
    if c > now - timedelta(hours=ready_after_hours):
        c -= timedelta(days=1)
    return c


class Runner:
    def __init__(self, cfg: WrfConfig, cycle: datetime, dry_run: bool = False, clock=lambda: datetime.now(UTC),
                 job: str = "nightly", stop_at: datetime | None = None):
        self.cfg, self.cycle, self.dry_run, self.clock = cfg, cycle, dry_run, clock
        # Labels its containers, so the pause and the nightly run's
        # preemption can tell the nightly run from an experiment.
        self.job = job
        # An experiment stops itself at this time (just before the nightly
        # run), even mid-step or frozen by a game (experiments.stop_at).
        self.stop_at = stop_at if job == "experiment" else None
        self.layout: Layout = place(cfg)
        self.work = Path(cfg.work_dir).expanduser()
        self.run_dir = self.work / "runs" / f"{cycle:%Y%m%d%H}"
        self.static = self.work / "static" / layout_id(cfg)
        self.log_path = self.run_dir / "run_log.json"
        self.commands: list[str] = []           # what ran (or would run, when dry)
        self.started = time.time()

    def _interrupted(self) -> bool:
        """An experiment the nightly run has stopped (scripts/wrf-pause.sh)."""
        return self.job == "experiment" and pause.interrupted_since(self.started)

    def _overdue(self) -> bool:
        """An experiment past its stop time: stop it now, so the nightly run
        finds the PC free (it would otherwise wait for it)."""
        if self.stop_at is None or self.dry_run or self.clock() < self.stop_at:
            return False
        if not self._interrupted():
            log.warning("experiment still running at %s; stopping it for the nightly run", self.stop_at)
            pause.stop_experiments("the nightly run (out of time)")
        return True

    # --- paths as the container sees them ---------------------------------
    def cpath(self, p: Path) -> str:
        return f"{WORK_MOUNT}/{p.relative_to(self.work).as_posix()}"

    def exec(self, cmd: str, cwd: Path) -> None:
        """Run one shell command in the WRF image (or here, when local)."""
        if self.cfg.executor == "docker":
            # As the calling user: files owned by root could not be pruned
            # or removed by retain(), and disk use would creep up.
            user = [] if not hasattr(os, "getuid") else ["-u", f"{os.getuid()}:{os.getgid()}"]
            argv = ["docker", "run", "--rm", *user, "--label", f"{pause.LABEL}={self.job}",
                    "-v", f"{self.work.as_posix()}:{WORK_MOUNT}",
                    "-v", f"{Path(self.cfg.geog_dir).expanduser().as_posix()}:{namelist.GEOG_MOUNT}:ro",
                    "-w", self.cpath(cwd), self.cfg.image, "nice", "-n", str(self.cfg.run.nice), "bash", "-lc", cmd]
        else:
            argv = ["nice", "-n", str(self.cfg.run.nice), "bash", "-lc", cmd]
        self.commands.append(" ".join(shlex.quote(a) for a in argv))
        if self.dry_run:
            return
        # Paused (a game is on): an experiment starts nothing new until it
        # is lifted. The nightly forecast is never paused.
        if self.job != "nightly":
            pause.wait_while_paused(stop=lambda: self._interrupted() or self._overdue())
        if self._overdue() or self._interrupted():
            raise RuntimeError("stopped for the nightly run")
        proc = subprocess.Popen(argv, cwd=None if self.cfg.executor == "docker" else cwd,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        while True:
            try:
                out, err = proc.communicate(timeout=30)
                break
            except subprocess.TimeoutExpired:
                # Frozen by a pause the watcher no longer refreshes: thaw it.
                if pause.expired():
                    pause.lift()
                # Out of time before the nightly run: this stops the
                # experiment's container, and the step ends with it.
                self._overdue()
        (cwd / "last_step.log").write_text(out[-20000:] + "\n--- stderr ---\n" + err[-20000:],
                                           encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"step failed ({proc.returncode}): {cmd}; see {cwd / 'last_step.log'}")

    # --- steps --------------------------------------------------------------
    def step_fetch(self) -> None:
        if self.dry_run:
            self.commands.append(f"fetch GFS {self.cycle:%Y%m%d %H}Z f000-f{self.cfg.run.lead_hours:03d} "
                                 f"every {self.cfg.gfs.interval_hours} h, box {self.layout.bounds()}")
            if self.cfg.parent == "arpege":
                self.commands.append(f"fetch ARPEGE {self.cycle:%Y%m%d %H}Z same leads, cut to the GFS box")
            return
        dest = self.run_dir / "gfs"
        arch = Path(self.cfg.run.gfs_archive_dir).expanduser() / f"{self.cycle:%Y%m%d%H}"
        if arch.is_dir():                        # a re-run of a past night: its own boundary files
            dest.mkdir(parents=True, exist_ok=True)
            for f in arch.iterdir():
                if gfs.is_whole_grib(f) and not (dest / f.name).exists():
                    shutil.copy2(f, dest / f.name)
        files = gfs.fetch(self.cfg.gfs, self.cycle, self.cfg.run.lead_hours, self.layout.bounds(), dest)
        archive_gfs(files, arch, Path(self.cfg.run.gfs_archive_dir).expanduser(), self.cfg.run.gfs_archive_days,
                    self.clock())
        if self.cfg.parent == "arpege":
            self.fetch_arpege(files[0])

    def fetch_arpege(self, gfs_first: Path | None = None) -> list[Path]:
        """ARPEGE for this cycle, cut to the GFS files' own box (so the land
        mask, which comes from GFS, lines up), from the archive when it has
        the cycle."""
        cfg = self.cfg.arpege
        box = (arpege.grid_box(gfs_first) if gfs_first else None) or arpege.box_from_bounds(
            self.layout.bounds(), self.cfg.gfs.margin_deg)
        dest = self.run_dir / "arpege"
        root = Path(cfg.archive_dir).expanduser()
        arch = root / f"{self.cycle:%Y%m%d%H}"
        if arch.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
            for f in arch.iterdir():
                if gfs.is_whole_grib(f) and not (dest / f.name).exists():
                    shutil.copy2(f, dest / f.name)
        files = arpege.fetch(cfg, self.cycle, self.cfg.run.lead_hours, self.cfg.gfs.interval_hours, box, dest)
        archive_gfs(files, arch, root, cfg.archive_days, self.clock())
        return files

    def _write_wps(self, where: Path, prefix: str | None = None) -> None:
        text = namelist.wps(self.cfg, self.layout, self.cycle, self.cpath(self.static), prefix=prefix)
        if not self.dry_run:
            where.mkdir(parents=True, exist_ok=True)
            (where / "namelist.wps").write_text(text, encoding="utf-8")

    def _write(self, name: str, text: str) -> None:
        if not self.dry_run:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            (self.run_dir / name).write_text(text, encoding="utf-8")

    def step_geogrid(self) -> None:
        if (self.static / f"geo_em.d{len(self.layout.domains):02d}.nc").is_file():
            log.info("geogrid: static fields for this layout already made")
            return
        self._write_wps(self.static)
        self.exec(f"{namelist.WPS_HOME}/geogrid.exe", self.static)

    def step_ungrib(self) -> None:
        if self.cfg.parent == "arpege":
            # Pass 1: GFS's soil, land mask and snow only.
            self._write_wps(self.run_dir, prefix="GFS")
            self._write("Vtable.GFS_SOIL", vtables.GFS_SOIL)
            self.exec(f"{namelist.WPS_HOME}/link_grib.csh gfs/gfs.t* && ln -sf Vtable.GFS_SOIL Vtable && "
                      f"{namelist.WPS_HOME}/ungrib.exe", self.run_dir)
            # Pass 2: ARPEGE's atmosphere and surface. metgrid then reads both.
            self._write_wps(self.run_dir, prefix="ARP")
            self._write("Vtable.ARPEGE", vtables.ARPEGE)
            self.exec(f"{namelist.WPS_HOME}/link_grib.csh arpege/arpege.t* && ln -sf Vtable.ARPEGE Vtable && "
                      f"{namelist.WPS_HOME}/ungrib.exe", self.run_dir)
            return
        self._write_wps(self.run_dir)
        self.exec(f"{namelist.WPS_HOME}/link_grib.csh gfs/gfs.t* && "
                  f"ln -sf {namelist.WPS_HOME}/ungrib/Variable_Tables/Vtable.GFS Vtable && "
                  f"{namelist.WPS_HOME}/ungrib.exe", self.run_dir)

    def _metgrid_cmd(self) -> str:
        tbl = f"{vtables.METGRID_TBL_CMD} && " if self.cfg.parent == "arpege" else ""
        return f"{tbl}{namelist.WPS_HOME}/metgrid.exe"

    def step_metgrid(self) -> None:
        self.exec(self._metgrid_cmd(), self.run_dir)

    def metgrid_levels(self) -> tuple[int, int]:
        first = sorted(self.run_dir.glob("met_em.d01.*.nc"))
        if not first:
            raise RuntimeError("no met_em files: metgrid did not run")
        with NcFile(first[0]) as f:
            return int(f.shape("PRES")[1]), int(f.attrs["NUM_METGRID_SOIL_LEVELS"])

    def step_real(self) -> None:
        levels, soil = (34, 4) if self.dry_run else self.metgrid_levels()
        text = namelist.wrf_input(self.cfg, self.layout, self.cycle, levels, soil)
        if not self.dry_run:
            (self.run_dir / "namelist.input").write_text(text, encoding="utf-8")
        n = self.cfg.run.mpi_ranks
        # Thompson's lookup tables (~375 MB, ~1 min to build): made by the
        # first run, cached in the static dir, linked in after that.
        cache = self.cpath(self.work / "static" / "thompson")
        links = " ".join(f"[ -f {cache}/{t} ] && ln -sf {cache}/{t} {t};" for t in THOMPSON_TABLES)
        self.exec(f"for f in {WRF_HOME}/run/*; do b=$(basename $f); "
                  f"[ \"$b\" = namelist.input ] || ln -sf $f $b; done && {links} "
                  f"mpirun --allow-run-as-root -np {n} ./real.exe && "
                  f"grep -q 'SUCCESS COMPLETE REAL_EM' rsl.error.0000", self.run_dir)
        self._set_soil()

    def _set_soil(self) -> None:
        """soil.moisture: fraction → rewrite the islands' initial soil
        moisture in the wrfinput files real.exe just wrote (soil.py)."""
        s = self.cfg.soil
        if s.moisture != "fraction":
            return
        if self.dry_run:
            self.commands.append(f"soil moisture {s.fraction} of field capacity -> "
                                 + ", ".join(f"wrfinput_d{d:02d}" for d in s.domains))
            return
        for r in soil.apply(self.run_dir, s.domains, s.fraction):
            log.info("soil %s: %s", r["file"], r)

    def step_wrf(self) -> None:
        n = self.cfg.run.mpi_ranks
        self.exec(f"mpirun --allow-run-as-root -np {n} ./wrf.exe && grep -q 'SUCCESS COMPLETE WRF' rsl.error.0000",
                  self.run_dir)

    def step_post(self, lat: float, lon: float) -> Path:
        out = self.run_dir / "forecast.json"
        if self.dry_run:
            self.commands.append(f"post {self.cfg.store.domain} -> {out}")
            return out
        files = post.out_files(self.run_dir, self.cfg.store.domain)
        point = post.read_point(files, lat, lon)
        # The page's map: hourly rain and the model's terrain on a regular grid.
        post.save_fields(post.read_fields(files, self.cfg.store.map), self.run_dir / "fields.npz")
        fr = post.build_run(self.cfg.store, point, lat, lon, self.cycle, self.clock())
        run = {k: v for k, v in fr.run.items() if k != "raw_gz"}
        out.write_text(json.dumps({"run": run, "values": fr.values}, default=str, indent=1), encoding="utf-8")
        return out

    # --- downscaling, after the forecast is stored ----------------------------
    def downscale_dir(self, ds: Downscale) -> Path:
        return self.run_dir / f"ds_{ds.domain.name}"

    def _run_files(self) -> str:
        """Shell to link WRF's run tables and the cached Thompson tables here."""
        cache = self.cpath(self.work / "static" / "thompson")
        links = " ".join(f"[ -f {cache}/{t} ] && ln -sf {cache}/{t} {t};" for t in THOMPSON_TABLES)
        return (f"for f in {WRF_HOME}/run/*; do b=$(basename $f); "
                f"[ \"$b\" = namelist.input ] || ln -sf $f $b; done && {links} true")

    def step_downscale(self, ds: Downscale, store_extra=None) -> dict:
        """One downscale grid from this run's hourly 3 km output (ndown):
        geogrid once for its layout, metgrid + real.exe for its initial
        state, ndown.exe for initial and boundary files, then wrf.exe on it
        alone, then its rain map. Returns sub-step timings."""
        gcfg = self.cfg.downscale_layout_config(ds)
        glay = place(gcfg)
        parent, child = self.layout.domains[ds.parent - 1], glay.domains[-1]
        gstatic = self.work / "static" / layout_id(gcfg)
        ddir = self.downscale_dir(ds)
        real_dir = ddir / "real"
        times: dict[str, float] = {}

        def timed(name, fn):
            t0 = time.monotonic()
            fn()
            times[name] = round(time.monotonic() - t0, 1)

        nd = len(glay.domains)

        def geogrid():
            if (gstatic / f"geo_em.d{nd:02d}.nc").is_file():
                return
            text = namelist.wps(gcfg, glay, self.cycle, self.cpath(gstatic))
            if not self.dry_run:
                gstatic.mkdir(parents=True, exist_ok=True)
                (gstatic / "namelist.wps").write_text(text, encoding="utf-8")
            self.exec(f"{namelist.WPS_HOME}/geogrid.exe", gstatic)

        def init():
            text = namelist.wps(gcfg, glay, self.cycle, self.cpath(gstatic))
            if not self.dry_run:
                real_dir.mkdir(parents=True, exist_ok=True)
                (real_dir / "namelist.wps").write_text(text, encoding="utf-8")
            # The main run's ungribbed parent files, on this layout.
            links = " && ".join(f"ln -sf ../../{p}:* ." for p in namelist.sources(self.cfg))
            self.exec(f"{links} && {self._metgrid_cmd()}", real_dir)
            levels, soil = (34, 4) if self.dry_run else _levels(real_dir)
            if not self.dry_run:
                (real_dir / "namelist.input").write_text(
                    namelist.wrf_input(gcfg, glay, self.cycle, levels, soil), encoding="utf-8")
            n = self.cfg.run.mpi_ranks
            self.exec(f"{self._run_files()} && mpirun --allow-run-as-root -np {n} ./real.exe && "
                      f"grep -q 'SUCCESS COMPLETE REAL_EM' rsl.error.0000", real_dir)
            init.levels = (levels, soil)

        def ndown():
            levels, soil = init.levels
            if not self.dry_run:
                (ddir / "namelist.input").write_text(
                    namelist.ndown_input(self.cfg, parent, child, self.cycle, levels, soil), encoding="utf-8")
            n = self.cfg.run.mpi_ranks
            p = f"{ds.parent:02d}"
            # ndown reads the parent's output as wrfout_d01_* and the 1 km
            # initial state as wrfndi_d02; it writes wrfinput_d02/wrfbdy_d02.
            self.exec(f"{self._run_files()} && ln -sf real/wrfinput_d{nd:02d} wrfndi_d02 && "
                      f"for f in ../wrfout_d{p}_*; do ln -sf \"$f\" \"wrfout_d01_${{f#../wrfout_d{p}_}}\"; done && "
                      f"mpirun --allow-run-as-root -np {n} ./ndown.exe && grep -q 'SUCCESS COMPLETE' rsl.error.0000 && "
                      # The links must go before wrf.exe writes its own wrfout_d01_*
                      # (it would write through them into the 3 km output).
                      f"find . -maxdepth 1 -type l -name 'wrfout_d01_*' -delete && "
                      f"mv -f wrfinput_d02 wrfinput_d01 && mv -f wrfbdy_d02 wrfbdy_d01 && rm -f rsl.*", ddir)

        def forecast():
            levels, soil = init.levels
            if not self.dry_run:
                (ddir / "namelist.input").write_text(
                    namelist.downscaled_input(self.cfg, parent, child, self.cycle, levels, soil), encoding="utf-8")
            n = self.cfg.run.mpi_ranks
            self.exec(f"mpirun --allow-run-as-root -np {n} ./wrf.exe && grep -q 'SUCCESS COMPLETE WRF' rsl.error.0000",
                      ddir)

        def postproc():
            if self.dry_run:
                self.commands.append(f"post downscale {ds.domain.name} -> {ddir / 'fields.npz'}")
                return
            post.save_fields(post.read_fields(post.out_files(ddir, "d01"), ds.map), ddir / "fields.npz")

        def store():
            if store_extra is not None and not self.dry_run:
                store_extra(ddir / "fields.npz", ds.model, {"domain": ds.domain.name, "seconds": dict(times)})

        def parent_map():
            """The same night's parent (3 km) rain over the same area, so the
            scores can show what 1 km adds. Cheap, and stored first: its
            output is pruned after the run and could not be made later."""
            if not ds.parent_model:
                return
            if self.dry_run:
                self.commands.append(f"post d{ds.parent:02d} over {ds.domain.name} -> {ddir / 'parent_fields.npz'}")
                return
            ddir.mkdir(parents=True, exist_ok=True)
            post.save_fields(post.read_fields(post.out_files(self.run_dir, f"d{ds.parent:02d}"), ds.map),
                             ddir / "parent_fields.npz")
            if store_extra is not None:
                store_extra(ddir / "parent_fields.npz", ds.parent_model,
                            {"domain": f"d{ds.parent:02d} over {ds.domain.name}", "parent_of": ds.model})

        try:
            timed("parent_map", parent_map)
        except Exception as e:   # the 1 km grid still runs
            log.warning("parent map for %s failed: %s", ds.domain.name, e)
            times["parent_map_error"] = str(e)
        for name, fn in (("geogrid", geogrid), ("init", init), ("ndown", ndown), ("wrf", forecast),
                         ("post", postproc), ("store", store)):
            timed(name, fn)
        return times

    # --- the whole cycle ------------------------------------------------------
    def run(self, lat: float, lon: float, steps: list[str] | None = None, store=None, store_extra=None) -> dict:
        """`store(run_dir)` stores forecast.json; None leaves it for
        `nevis wrf store`. The downscale grids run last, after the forecast
        is stored; `store_extra(npz, model, detail)` stores each map (the parent's 3 km one first), and
        a failure there never fails the run. Returns the run log."""
        steps = steps or [s for s in STEPS if s != "store" or store is not None]
        if not self.dry_run:
            # Room for this run before it starts (it counts as one of keep_runs).
            before = retain(self.work / "runs", self.cfg.run.keep_runs, self.cfg.run.max_runs_gb, keep=self.run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)
        rec = {"cycle": self.cycle.isoformat(), "layout": layout_id(self.cfg), "parent": self.cfg.parent,
               "steps": [], "status": "running",
               "started_at": self.clock().isoformat()}
        posted = False
        self.started = time.time()
        try:
            for s in steps:
                t0, w0 = time.monotonic(), time.time()
                if s == "post":
                    self.step_post(lat, lon)
                    posted = True
                    if not self.dry_run:
                        cache_tables(self.run_dir, self.work / "static" / "thompson")
                elif s == "store":
                    if not self.dry_run:
                        store(self.run_dir)
                elif s == "downscale":
                    rec["downscale"] = {}
                    for ds in (d for d in self.cfg.downscale if d.enabled):
                        try:
                            rec["downscale"][ds.domain.name] = {"status": "ok",
                                                                "steps": self.step_downscale(ds, store_extra)}
                        except Exception as e:   # verification only: the forecast is already stored
                            if not self.dry_run and self._interrupted():
                                raise               # stopped for the nightly run: stop here
                            log.exception("downscale %s failed", ds.domain.name)
                            rec["downscale"][ds.domain.name] = {"status": "failed", "error": str(e)}
                        self._save(rec)
                else:
                    getattr(self, f"step_{s}")()
                entry = {"step": s, "seconds": round(time.monotonic() - t0, 1)}
                held = 0.0 if self.dry_run or self.job == "nightly" else pause.paused_seconds(w0, time.time())
                if held:
                    entry["paused_seconds"] = round(held, 1)
                rec["steps"].append(entry)
                self._save(rec)
            rec["status"] = "ok"
        except Exception as e:
            # Stopped by the nightly run (an experiment that overran): not a
            # failure of the physics, so it runs again another day.
            rec["status"] = "interrupted" if not self.dry_run and self._interrupted() else "failed"
            rec["error"] = str(e)
            raise
        finally:
            if posted and not self.dry_run:
                # Only now: the downscale grids need the GFS files, the 3 km
                # output and the met_em files the main run made.
                rec["pruned_mb"] = round(prune(self.run_dir) / 1e6, 1)
            rec["finished_at"] = self.clock().isoformat()
            rec.update(self.verdict(rec))
            if not self.dry_run:
                # Failed runs too: their leftovers count toward the cap.
                rec["removed_runs"] = before + retain(self.work / "runs", self.cfg.run.keep_runs,
                                                      self.cfg.run.max_runs_gb, keep=self.run_dir)
            self._save(rec)
        return rec

    def verdict(self, rec: dict) -> dict:
        """Kill criterion: the forecast's compute time against half the lead
        (the downscale grids run after it and don't count; nor does time
        spent paused)."""
        # Time spent paused for a game is not compute time.
        compute = sum(s["seconds"] - s.get("paused_seconds", 0) for s in rec["steps"] if s["step"] != "downscale")
        limit = self.cfg.run.lead_hours * 3600 * self.cfg.run.max_wall_fraction
        return {"compute_seconds": round(compute, 1), "limit_seconds": limit,
                "within_limit": compute <= limit if rec.get("status") == "ok" else None}

    def _save(self, rec: dict) -> None:
        if not self.dry_run:
            self.log_path.write_text(json.dumps(rec, indent=1), encoding="utf-8")


def archive_gfs(files: list[Path], arch: Path, root: Path, keep_days: int, now: datetime) -> None:
    """Keep this cycle's boundary files; drop cycles older than keep_days.
    Never fails the run: the archive is a convenience."""
    if keep_days <= 0:
        return
    try:
        arch.mkdir(parents=True, exist_ok=True)
        for f in files:
            if not (arch / f.name).exists():
                shutil.copy2(f, arch / f.name)
        cutoff = (now - timedelta(days=keep_days)).strftime("%Y%m%d%H")
        for d in root.iterdir():
            if d.is_dir() and d.name.isdigit() and len(d.name) == 10 and d.name < cutoff:
                shutil.rmtree(d, ignore_errors=True)
    except OSError as e:
        log.warning("GFS archive: %s", e)


def prune(run_dir: Path) -> int:
    """After a good post: drop what can be re-made (GRIB, intermediate and
    met_em files, outer-domain output). Keeps the 1 km output, the log and
    the namelists; in each downscale folder only its map, logs and
    namelists. Returns bytes freed."""
    freed = 0
    patterns = ["GRIBFILE.*", "FILE:*", "ARP:*", "GFS:*", "PFILE:*", "met_em.*", "wrfout_d01_*", "wrfout_d02_*", "wrfbdy_*", "wrfinput_*",
                "gfs/*", "arpege/*", *THOMPSON_TABLES,
                "ds_*/real/*.nc", "ds_*/real/FILE:*", "ds_*/real/ARP:*", "ds_*/real/GFS:*", "ds_*/real/wrf*", "ds_*/wrfout_*", "ds_*/wrfinput_*",
                "ds_*/wrfbdy_*", "ds_*/wrfndi_*"]
    for pat in patterns:
        for p in run_dir.glob(pat):
            if p.is_symlink():
                p.unlink()
            elif p.is_file():
                freed += p.stat().st_size
                p.unlink()
    return freed


def _levels(d: Path) -> tuple[int, int]:
    first = sorted(d.glob("met_em.d01.*.nc"))
    if not first:
        raise RuntimeError(f"no met_em files in {d}: metgrid did not run")
    with NcFile(first[0]) as f:
        return int(f.shape("PRES")[1]), int(f.attrs["NUM_METGRID_SOIL_LEVELS"])


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def retain(runs_dir: Path, keep_runs: int, max_gb: float, keep: Path | None = None) -> list[str]:
    """Keep disk use flat: at most `keep_runs` run folders counting the run
    in progress (`keep`, whether its folder exists yet or not), and fewer if
    they add up to more than `max_gb`. Oldest go first; `keep` is never
    removed. Returns the folders removed."""
    import shutil

    if not runs_dir.is_dir():
        return []
    runs = sorted((p for p in runs_dir.iterdir() if p.is_dir()), key=lambda p: p.name)
    sizes = {p: dir_bytes(p) for p in runs}
    removed = []

    def drop(p: Path) -> None:
        shutil.rmtree(p, ignore_errors=True)
        removed.append(p.name)
        sizes.pop(p, None)

    others = [p for p in runs if p != keep]
    n_others = max(keep_runs - 1, 0) if keep is not None else keep_runs
    for p in others[:len(others) - n_others]:
        drop(p)
    for p in sorted(sizes, key=lambda p: p.name):
        if sum(sizes.values()) <= max_gb * 1e9:
            break
        if p != keep:
            drop(p)
    if removed:
        log.info("removed old WRF runs: %s", ", ".join(removed))
    return removed


def cache_tables(run_dir: Path, cache: Path) -> None:
    """Keep the Thompson tables a run built, so later runs link them."""
    import shutil

    cache.mkdir(parents=True, exist_ok=True)
    for name in THOMPSON_TABLES:
        src, dst = run_dir / name, cache / name
        if src.is_file() and not src.is_symlink() and not dst.exists():
            shutil.copy2(src, dst)
