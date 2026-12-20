#!/bin/bash
# PEAK physics screen: run the experiments in config/wrf_experiments.yaml
# one after another, by day only (docs/PHASE3-WRF.md, "Why PEAK is dry").
# Shares the nightly run's lock, so the two never overlap; each run starts
# only if it should finish before 03:45 UTC. One that overruns (paused for a
# game, say) stops itself at 04:10 UTC, before the 04:15 nightly run, and
# runs again another day. Started by Windows Task
# Scheduler through scripts/wrf-experiments.ps1 (14:15 UTC daily).
set -u
REPO=~/nevis-forecast
LOGS=~/nevis-wrf/logs
mkdir -p "$LOGS"
LOG="$LOGS/experiments-$(date -u +%Y%m%d).log"

exec 9>"$LOGS/.lock"
# The nightly run may still be finishing (Guadeloupe ends ~14:00 UTC).
if ! flock -w 10800 9; then
    echo "$(date -Is) the nightly run is still going; no experiments today" >> "$LOG"
    exit 0
fi
echo experiments > "$LOGS/.lock-holder"

{
    cd "$REPO" || exit 1
    git pull -q --ff-only || echo "git pull failed; running the checked-out code"
    set -a; . ./.env; set +a
    docker info > /dev/null 2>&1 || { echo "docker is not running"; exit 1; }
    for i in 1 2 3 4; do
        echo "== $(date -Is) next experiment"
        .venv/bin/nevis --config config/settings.yaml wrf experiment
        rc=$?
        [ $rc -eq 3 ] && { echo "out of time for today"; break; }
        .venv/bin/nevis --config config/settings.yaml wrf experiments | grep -qE "not run|stalled|interrupted" || { echo "all done"; break; }
    done
    .venv/bin/nevis --config config/settings.yaml wrf experiments
    du -sh ~/nevis-wrf/experiments 2>/dev/null
} >> "$LOG" 2>&1
