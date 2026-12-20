"""Physics experiments: re-run past nights with one change, by day.

Defined in config/wrf_experiments.yaml. Each experiment gets its own work
folder (so the nightly run's folders, static fields and retention are never
touched), reuses the archived GFS files, and stores only its maps, as
`exp:<name>:<model>` in wrf_verify_field: never a forecast, never scored as
one. The Nevis service compares them with the nightly run's own maps for the
same hours (verify/screen.py).
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import yaml

from . import pause
from .config import WrfConfig

STORE_PREFIX = "exp"


def default_path() -> Path:
    """The repo's config/ (a checkout, as on the PC), else the folder of
    NEVIS_CONFIG's settings.yaml (the image: /app/config, where the package
    itself is installed under site-packages)."""
    name = "wrf_experiments.yaml"
    here = Path(__file__).resolve().parents[2] / "config" / name
    if here.is_file():
        return here
    env = os.environ.get("NEVIS_CONFIG")
    if env and (Path(env).parent / name).is_file():
        return Path(env).parent / name
    return here


def load(path: str | Path | None = None) -> dict:
    with Path(path or default_path()).open(encoding="utf-8") as fh:
        spec = yaml.safe_load(fh) or {}
    for name, e in spec.get("experiments", {}).items():
        unknown = set(e) - {"about", "namelist", "wps", "run", "hours", "needs", "parent", "soil",
                             "cycles"}
        if unknown:
            raise ValueError(f"experiment {name}: unknown keys {sorted(unknown)}")
        check(name, e)
    return spec


def check(name: str, e: dict) -> None:
    """Settings real.exe is known to refuse, caught here rather than after a
    wasted attempt on the PC."""
    phys = (e.get("namelist") or {}).get("physics", {})
    cu = [v for v in phys.get("cu_physics", []) if v]
    if len(set(cu)) > 1:
        raise ValueError(f"experiment {name}: WRF needs one cu_physics on every domain that uses one (or 0), "
                         f"not {phys['cu_physics']}")
    if 28 in (phys.get("mp_physics") or []):
        dom = (e.get("namelist") or {}).get("domains", {})
        metgrid = (e.get("wps") or {}).get("metgrid", {})
        if dom.get("wif_input_opt") != 1 or "constants_name" not in metgrid:
            raise ValueError(f"experiment {name}: mp_physics 28 needs domains.wif_input_opt: 1 and the aerosol "
                             "climatology as wps.metgrid.constants_name")


def configure(base: WrfConfig, spec: dict, name: str) -> WrfConfig:
    """The nightly config with this experiment's one change, its own work
    folder and the screen's lead time."""
    e = spec["experiments"][name]
    nl = {g: dict(items) for g, items in base.namelist.items()}
    for g, items in (e.get("namelist") or {}).items():
        nl.setdefault(g, {}).update(items)
    run = base.run.model_copy(update={**(e.get("run") or {}), "lead_hours": int(spec.get("lead_hours", 24)),
                                      # Its own runs only: keep every one of them for the screen.
                                      "keep_runs": 50, "max_runs_gb": 60})
    work = str(Path(spec.get("work_dir", "~/nevis-wrf/experiments")).expanduser() / name)
    wps = {g: dict(items) for g, items in base.wps_namelist.items()}
    for g, items in (e.get("wps") or {}).items():
        wps.setdefault(g, {}).update(items)
    update = {"namelist": nl, "wps_namelist": wps, "run": run, "work_dir": work}
    if e.get("soil"):
        update["soil"] = type(base.soil).model_validate({**base.soil.model_dump(), **e["soil"]})
    if e.get("parent"):
        # Another parent model (ARPEGE): validated like the config's own field.
        update["parent"] = type(base).model_validate({**base.model_dump(), "parent": e["parent"]}).parent
    return base.model_copy(update=update)


def adopt(base: WrfConfig, spec: dict, name: str) -> WrfConfig:
    """The nightly config with this experiment's change and nothing else of
    the screen's (its own work folder, lead time and run retention stay
    the nightly's): what promote.py hands the nightly run."""
    e = spec["experiments"][name]
    exp = configure(base, spec, name)
    run = base.run.model_copy(update=e.get("run") or {})
    return base.model_copy(update={"namelist": exp.namelist, "wps_namelist": exp.wps_namelist,
                                   "soil": exp.soil, "parent": exp.parent, "run": run})


def cycles(spec: dict, name: str) -> list[str]:
    """The nights this experiment re-runs: its own `cycles:` (a side test on
    other nights, never a promotion candidate) or the screen's."""
    return list((spec["experiments"][name] or {}).get("cycles") or spec.get("cycles", []))


def side_cycles(spec: dict) -> set[str]:
    """Nights only side tests run (YYYYMMDDHH), outside the screen's own."""
    main = set(spec.get("cycles", []))
    return {c for e in spec.get("experiments", {}).values() for c in (e or {}).get("cycles") or []} - main


def model_name(name: str, model: str) -> str:
    return f"{STORE_PREFIX}:{name}:{model}"


STALL_MINUTES = 30


def status(cfg: WrfConfig, cycle: str, now: datetime | None = None) -> str | None:
    """ok / failed / interrupted / running / paused / stalled for an
    experiment run, or None if not started. "running" with nothing written
    for STALL_MINUTES (WRF writes its log every few seconds) means it was
    killed: stalled, run again; unless it is paused for a game (it writes
    nothing then either). "interrupted": the nightly run stopped it when it
    overran; it runs again too."""
    run = Path(cfg.work_dir).expanduser() / "runs" / cycle
    try:
        st = json.loads((run / "run_log.json").read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError):
        return None
    if st == "running":
        if pause.active():
            return "paused"
        # Anywhere in the run: the Guadeloupe downscale writes only in its
        # own ds_* folder for its last hour or so.
        newest = max((p.stat().st_mtime for p in run.rglob("*") if p.is_file()), default=0)
        age = ((now or datetime.now(UTC)).timestamp() - newest) / 60
        if age > STALL_MINUTES:
            return "stalled"
    return st


def missing(base: WrfConfig, e: dict) -> list[str]:
    """Files an experiment needs in the WPS geography folder (`needs:`)
    that are not there yet. Until they are, it waits instead of failing
    (a failed run is never retried)."""
    geog = Path(base.geog_dir).expanduser()
    return [n for n in e.get("needs") or [] if not (geog / n).exists()]


def table(base: WrfConfig, spec: dict) -> list[dict]:
    out = []
    for name, e in spec.get("experiments", {}).items():
        cfg = configure(base, spec, name)
        lacking = missing(base, e)
        for c in cycles(spec, name):
            st = status(cfg, c)
            if st is None and lacking:
                st = "needs " + ", ".join(lacking)
            out.append({"name": name, "cycle": c, "status": st})
    return out


def next_pending(base: WrfConfig, spec: dict) -> tuple[str, str] | None:
    """The next (experiment, cycle) never run, or stopped before it could
    finish. A failed one is not retried automatically (it would fail the
    same way and use the day)."""
    for row in table(base, spec):
        if row["status"] in (None, "stalled", "interrupted"):
            return row["name"], row["cycle"]
    return None


def _hhmm(spec: dict, key: str, default: str) -> tuple[int, int]:
    hh, mm = (int(x) for x in str(spec.get(key, default)).split(":"))
    return hh, mm


def next_nightly(now: datetime, spec: dict) -> datetime:
    """When the nightly run next starts (`nightly_utc`, 04:15 UTC by
    default, as scripts/register-wrf-task.ps1 sets it)."""
    hh, mm = _hhmm(spec, "nightly_utc", "04:15")
    at = now.astimezone(UTC).replace(hour=hh, minute=mm, second=0, microsecond=0)
    return at if at > now else at + timedelta(days=1)


def stop_at(now: datetime, spec: dict) -> datetime:
    """The latest an experiment may still be running: a few minutes before
    the next nightly run (`stop_before_nightly_minutes`, 5 by default). An
    experiment still going then (it ran slow, or a game froze it) stops
    itself, so the nightly run never waits for it; it runs again another
    day."""
    return next_nightly(now, spec) - timedelta(minutes=float(spec.get("stop_before_nightly_minutes", 5)))


def can_start(now: datetime, spec: dict, name: str | None = None) -> bool:
    """Only if it should be done well before the next nightly run (by
    `finish_by_utc` on that run's day)."""
    hh, mm = _hhmm(spec, "finish_by_utc", "03:45")
    # The deadline belongs to the next nightly run. Between 03:45 and 04:15
    # it is today's, already passed, so nothing starts (it used to roll on
    # to tomorrow's and let a run start minutes before the nightly).
    deadline = next_nightly(now, spec).replace(hour=hh, minute=mm)
    if deadline <= now:
        return False
    # The nightly run holds the PC from 04:15 to ~14:00 UTC; never start in it.
    if 4 <= now.astimezone(UTC).hour < 13:
        return False
    hours = (spec.get("experiments", {}).get(name, {}) or {}).get("hours") if name else None
    return now + timedelta(hours=float(hours or spec.get("expected_hours", 4.5))) <= deadline
