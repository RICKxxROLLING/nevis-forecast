#!/bin/bash
# Phase 3 trial: one nightly WRF cycle on the PC, stored into the Unraid
# database (docs/PHASE3-WRF.md). Runs inside WSL; Windows Task Scheduler
# starts it through scripts/wrf-nightly.ps1.
#
# Reads ~/nevis-forecast/.env (never committed): NEVIS_LATITUDE,
# NEVIS_LONGITUDE and NEVIS_DSN. Logs go to ~/nevis-wrf/logs (30 kept).
set -u
REPO=~/nevis-forecast
LOGS=~/nevis-wrf/logs
mkdir -p "$LOGS"

# The 00 UTC GFS is complete about 4 h after the cycle, and the run starts
# at 04:00 UTC (it waits for files not out yet). Before 03:30 use the day
# before's. Not 04:00: WSL's clock can be a little behind Windows', and at
# 03:59:59 this would take last night's cycle and skip tonight's.
CYCLE=$(date -u -d '210 minutes ago' +%Y%m%d)00
LOG="$LOGS/$CYCLE.log"

exec 9>"$LOGS/.lock"
# The nightly run comes first. A daytime physics experiment should be done
# by 03:30 UTC and stops itself at 03:55 if it is not (it ran slow, or a
# game froze it). If one still holds the PC a minute after the start, stop
# it now: it runs again another day.
if ! flock -w 60 9; then
    if [ "$(cat "$LOGS/.lock-holder" 2>/dev/null)" = experiments ]; then
        echo "$(date -Is) an experiment overran; stopping it for $CYCLE" >> "$LOGS/skipped.log"
        "$REPO/scripts/wrf-pause.sh" stop-experiments
    fi
    if ! flock -w 5400 9; then
        echo "$(date -Is) the PC was busy for 2 h; skipping $CYCLE" >> "$LOGS/skipped.log"
        exit 0
    fi
fi
echo nightly > "$LOGS/.lock-holder"

{
    echo "== $(date -Is) cycle $CYCLE"
    cd "$REPO" || exit 1
    git pull -q --ff-only || echo "git pull failed; running the checked-out code"
    set -a; . ./.env; set +a
    if grep -q '"step": "store"' ~/nevis-wrf/runs/$CYCLE/run_log.json 2>/dev/null; then
        echo "already run and stored"; exit 0
    fi
    docker info > /dev/null 2>&1 || { echo "docker is not running"; exit 1; }
    .venv/bin/nevis --config config/settings.yaml wrf run --cycle "$CYCLE"
    rc=$?
    echo "== $(date -Is) exit $rc"
    df -h / | tail -1
    du -sh ~/nevis-wrf
    exit $rc
} >> "$LOG" 2>&1
rc=$?
ls -1t "$LOGS"/*.log 2>/dev/null | grep -v skipped.log | tail -n +31 | xargs -r rm -f
exit $rc
