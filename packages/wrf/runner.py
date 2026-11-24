"""One WRF cycle, step by step, with every step timed.

    fetch     GFS boundary files (gfs.py)
    geogrid   static fields, once per domain layout (reused after)
    ungrib    GFS GRIB → WPS intermediate files
    metgrid   onto the domains
    real      initial and boundary conditions (namelist.input written first,
              with the level counts read from the met_em files)
    wrf       the forecast
    post      house point → FetchedRun JSON in the run dir
    store     into the database (needs NEVIS_DSN on the PC)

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
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from . import gfs, namelist, post
from .config import WrfConfig
from .domain import Layout, place
from .ncio import NcFile

log = logging.getLogger(__name__)

WORK_MOUNT = "/work"
WRF_HOME = "/opt/WRF"
STEPS = ["fetch", "geogrid", "ungrib", "metgrid", "real", "wrf", "post", "store"]
THOMPSON_TABLES = ["freezeH2O.dat", "qr_acr_qg_V4.dat", "qr_acr_qsV2.dat"]


def layout_id(cfg: WrfConfig) -> str:
    """Geogrid output depends only on the domains; a changed layout gets a
    new static dir instead of reusing the wrong geo_em files."""
    raw = json.dumps([d.model_dump() for d in cfg.domains], sort_keys=True)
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
    def __init__(self, cfg: WrfConfig, cycle: datetime, dry_run: bool = False, clock=lambda: datetime.now(UTC)):
        self.cfg, self.cycle, self.dry_run, self.clock = cfg, cycle, dry_run, clock
        self.layout: Layout = place(cfg)
        self.work = Path(cfg.work_dir).expanduser()
        self.run_dir = self.work / "runs" / f"{cycle:%Y%m%d%H}"
        self.static = self.work / "static" / layout_id(cfg)
        self.log_path = self.run_dir / "run_log.json"
        self.commands: list[str] = []           # what ran (or would run, when dry)

    # --- paths as the container sees them ---------------------------------
    def cpath(self, p: Path) -> str:
        return f"{WORK_MOUNT}/{p.relative_to(self.work).as_posix()}"

    def exec(self, cmd: str, cwd: Path) -> None:
        """Run one shell command in the WRF image (or here, when local)."""
        if self.cfg.executor == "docker":
            # As the calling user: files owned by root could not be pruned
            # or removed by retain(), and disk use would creep up.
            user = [] if not hasattr(os, "getuid") else ["-u", f"{os.getuid()}:{os.getgid()}"]
            argv = ["docker", "run", "--rm", *user, "-v", f"{self.work.as_posix()}:{WORK_MOUNT}",
                    "-v", f"{Path(self.cfg.geog_dir).expanduser().as_posix()}:{namelist.GEOG_MOUNT}:ro",
                    "-w", self.cpath(cwd), self.cfg.image, "bash", "-lc", cmd]
        else:
            argv = ["bash", "-lc", cmd]
        self.commands.append(" ".join(shlex.quote(a) for a in argv))
        if self.dry_run:
            return
        r = subprocess.run(argv, cwd=None if self.cfg.executor == "docker" else cwd, capture_output=True, text=True)
        (cwd / "last_step.log").write_text(r.stdout[-20000:] + "\n--- stderr ---\n" + r.stderr[-20000:],
                                           encoding="utf-8")
        if r.returncode != 0:
            raise RuntimeError(f"step failed ({r.returncode}): {cmd}; see {cwd / 'last_step.log'}")

    # --- steps --------------------------------------------------------------
    def step_fetch(self) -> None:
        if self.dry_run:
            self.commands.append(f"fetch GFS {self.cycle:%Y%m%d %H}Z f000-f{self.cfg.run.lead_hours:03d} "
                                 f"every {self.cfg.gfs.interval_hours} h, box {self.layout.bounds()}")
            return
        gfs.fetch(self.cfg.gfs, self.cycle, self.cfg.run.lead_hours, self.layout.bounds(), self.run_dir / "gfs")

    def _write_wps(self, where: Path) -> None:
        text = namelist.wps(self.cfg, self.layout, self.cycle, self.cpath(self.static))
        if not self.dry_run:
            where.mkdir(parents=True, exist_ok=True)
            (where / "namelist.wps").write_text(text, encoding="utf-8")

    def step_geogrid(self) -> None:
        if (self.static / f"geo_em.d{len(self.layout.domains):02d}.nc").is_file():
            log.info("geogrid: static fields for this layout already made")
            return
        self._write_wps(self.static)
        self.exec(f"{namelist.WPS_HOME}/geogrid.exe", self.static)

    def step_ungrib(self) -> None:
        self._write_wps(self.run_dir)
        self.exec(f"{namelist.WPS_HOME}/link_grib.csh gfs/gfs.t* && "
                  f"ln -sf {namelist.WPS_HOME}/ungrib/Variable_Tables/Vtable.GFS Vtable && "
                  f"{namelist.WPS_HOME}/ungrib.exe", self.run_dir)

    def step_metgrid(self) -> None:
        self.exec(f"{namelist.WPS_HOME}/metgrid.exe", self.run_dir)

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

    # --- the whole cycle ------------------------------------------------------
    def run(self, lat: float, lon: float, steps: list[str] | None = None, store=None) -> dict:
        """`store(run_dir)` stores forecast.json; None leaves it for
        `nevis wrf store`. Returns the run log."""
        steps = steps or [s for s in STEPS if s != "store" or store is not None]
        if not self.dry_run:
            # Room for this run before it starts (it counts as one of keep_runs).
            before = retain(self.work / "runs", self.cfg.run.keep_runs, self.cfg.run.max_runs_gb, keep=self.run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)
        rec = {"cycle": self.cycle.isoformat(), "layout": layout_id(self.cfg), "steps": [], "status": "running",
               "started_at": self.clock().isoformat()}
        try:
            for s in steps:
                t0 = time.monotonic()
                if s == "post":
                    self.step_post(lat, lon)
                    if not self.dry_run:
                        cache_tables(self.run_dir, self.work / "static" / "thompson")
                        rec["pruned_mb"] = round(prune(self.run_dir) / 1e6, 1)
                elif s == "store":
                    if not self.dry_run:
                        store(self.run_dir)
                else:
                    getattr(self, f"step_{s}")()
                rec["steps"].append({"step": s, "seconds": round(time.monotonic() - t0, 1)})
                self._save(rec)
            rec["status"] = "ok"
        except Exception as e:
            rec["status"] = "failed"
            rec["error"] = str(e)
            raise
        finally:
            rec["finished_at"] = self.clock().isoformat()
            rec.update(self.verdict(rec))
            if not self.dry_run:
                # Failed runs too: their leftovers count toward the cap.
                rec["removed_runs"] = before + retain(self.work / "runs", self.cfg.run.keep_runs,
                                                      self.cfg.run.max_runs_gb, keep=self.run_dir)
            self._save(rec)
        return rec

    def verdict(self, rec: dict) -> dict:
        """Kill criterion: compute time against half the lead."""
        compute = sum(s["seconds"] for s in rec["steps"])
        limit = self.cfg.run.lead_hours * 3600 * self.cfg.run.max_wall_fraction
        return {"compute_seconds": round(compute, 1), "limit_seconds": limit,
                "within_limit": compute <= limit if rec.get("status") == "ok" else None}

    def _save(self, rec: dict) -> None:
        if not self.dry_run:
            self.log_path.write_text(json.dumps(rec, indent=1), encoding="utf-8")


def prune(run_dir: Path) -> int:
    """After a good post: drop what can be re-made (GRIB, intermediate and
    met_em files, outer-domain output). Keeps the 1 km output, the log and
    the namelists. Returns bytes freed."""
    freed = 0
    patterns = ["GRIBFILE.*", "FILE:*", "met_em.*", "wrfout_d01_*", "wrfout_d02_*", "wrfbdy_*", "wrfinput_*",
                "gfs/*", *THOMPSON_TABLES]
    for pat in patterns:
        for p in run_dir.glob(pat):
            if p.is_file():
                freed += p.stat().st_size
                p.unlink()
    return freed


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
