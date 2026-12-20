"""Pausing WRF while the PC is wanted for something else (a game, a render).

The Windows watcher (scripts/wrf-watch.ps1) decides when; scripts/wrf-pause.sh
does it inside WSL: it freezes the running WRF containers (`docker pause`,
the cgroup freezer: nothing is lost, the run carries on where it stopped)
and writes a flag file so the runner starts no new step while it is set.
This module is the runner's side of the same files:

    ~/nevis-wrf/paused              "<since> <until>" (epoch seconds). The
                                    watcher refreshes `until` every few
                                    minutes; once it has passed (the watcher
                                    died, the PC slept) the pause is void and
                                    the runner lifts it itself.
    ~/nevis-wrf/logs/pauses.tsv     one "<since>\t<end>" line per pause, so
                                    paused time is not counted as compute
                                    time (the kill criterion).
    ~/nevis-wrf/interrupt           written when the nightly run stopped an
                                    overrunning experiment: that run is
                                    "interrupted" and runs again another day.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from pathlib import Path

log = logging.getLogger(__name__)

LABEL = "nevis.job"


def home() -> Path:
    return Path(os.environ.get("NEVIS_WRF_HOME", "~/nevis-wrf")).expanduser()


def flag_path() -> Path:
    return home() / "paused"


def log_path() -> Path:
    return home() / "logs" / "pauses.tsv"


def interrupt_path() -> Path:
    return home() / "interrupt"


def _read_flag() -> tuple[float, float] | None:
    try:
        since, until = (float(x) for x in flag_path().read_text().split()[:2])
        return since, until
    except (OSError, ValueError):
        return None


def active(now: float | None = None) -> bool:
    """A pause is asked for and has not run out."""
    f = _read_flag()
    return f is not None and f[1] > (time.time() if now is None else now)


def expired(now: float | None = None) -> bool:
    """A flag is there but the watcher stopped refreshing it."""
    f = _read_flag()
    return f is not None and f[1] <= (time.time() if now is None else now)


def lift(now: float | None = None) -> None:
    """End a pause the watcher abandoned: thaw the containers, log it, drop
    the flag (what `wrf-pause.sh resume` does)."""
    f = _read_flag()
    if f is None:
        return
    end = min(f[1], time.time() if now is None else now)
    log.warning("pause flag ran out (watcher gone?); resuming")
    try:
        ids = subprocess.run(["docker", "ps", "-q", "--filter", f"label={LABEL}", "--filter", "status=paused"],
                             capture_output=True, text=True, timeout=60).stdout.split()
        if ids:
            subprocess.run(["docker", "unpause", *ids], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        log.exception("could not unpause")
    record(f[0], end)
    flag_path().unlink(missing_ok=True)


def record(since: float, end: float) -> None:
    p = log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(f"{since:.0f}\t{end:.0f}\n")


def paused_seconds(start: float, end: float, now: float | None = None) -> float:
    """Seconds of [start, end] spent paused: logged pauses, plus one still
    going."""
    spans: list[tuple[float, float]] = []
    try:
        for line in log_path().read_text(encoding="utf-8").splitlines():
            a, b = (float(x) for x in line.split("\t")[:2])
            spans.append((a, b))
    except (OSError, ValueError):
        pass
    f = _read_flag()
    if f is not None:
        spans.append((f[0], min(f[1], time.time() if now is None else now)))
    total, last = 0.0, start
    for a, b in sorted(spans):        # merged, so overlapping lines count once
        a, b = max(a, last), min(b, end)
        if b > a:
            total += b - a
            last = b
    return total


def wait_while_paused(poll_s: float = 10, sleep=time.sleep, stop=lambda: False) -> float:
    """Before a step starts: hold while a pause is on; lift one that ran out.
    `stop()` true ends the wait early. Returns the seconds waited."""
    waited = 0.0
    while True:
        if expired():
            lift()
        if not active() or stop():
            return waited
        sleep(poll_s)
        waited += poll_s


def stop_experiments(reason: str = "the nightly run") -> None:
    """What `wrf-pause.sh stop-experiments` does: mark the experiment
    interrupted, thaw its containers if a game froze them, and stop them."""
    interrupt_path().parent.mkdir(parents=True, exist_ok=True)
    interrupt_path().touch()
    try:
        ids = subprocess.run(["docker", "ps", "-aq", "--filter", f"label={LABEL}=experiment"],
                             capture_output=True, text=True, timeout=60).stdout.split()
        if ids:
            subprocess.run(["docker", "unpause", *ids], capture_output=True, timeout=60)
            subprocess.run(["docker", "stop", "-t", "30", *ids], capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        log.exception("could not stop the experiment containers")
    p = home() / "logs" / "pause.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} stopped the running experiment for {reason}\n")


def interrupted_since(started: float) -> bool:
    """The nightly run stopped this run (an experiment) after it started."""
    try:
        # A second of slack: some file systems keep coarse times.
        return interrupt_path().stat().st_mtime >= started - 1
    except OSError:
        return False
