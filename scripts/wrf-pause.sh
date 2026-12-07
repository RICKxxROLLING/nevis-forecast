#!/bin/bash
# Pause and resume WRF inside WSL, for the Windows watcher
# (scripts/wrf-watch.ps1) or by hand. Nothing is lost: `docker pause`
# freezes the containers where they are and `docker unpause` carries on.
# Only the physics experiments are ever paused: the nightly forecast runs
# on regardless, so it is stored before the 12 UTC day-ahead issue time.
#
#   wrf-pause.sh pause [SECONDS]  freeze the experiment containers and hold new
#                                 steps for SECONDS (default 900); call again
#                                 to extend. If nobody does, the run lifts
#                                 the pause itself once it runs out.
#   wrf-pause.sh resume           thaw them and let the run carry on
#   wrf-pause.sh status           "<job> <state> <paused-seconds>":
#                                 job none|nightly|experiments,
#                                 state idle|running|paused
#   wrf-pause.sh stop-experiments stop a running experiment (it runs again
#                                 another day); used by wrf-nightly.sh
#
# Files (see packages/wrf/pause.py): ~/nevis-wrf/paused,
# ~/nevis-wrf/logs/pauses.tsv, ~/nevis-wrf/interrupt.
set -u
HOME_WRF=${NEVIS_WRF_HOME:-~/nevis-wrf}
LOGS="$HOME_WRF/logs"
FLAG="$HOME_WRF/paused"
mkdir -p "$LOGS"
now=$(date +%s)

containers() {  # $1: running|paused; $2: a job label (default: any)
    docker ps -q --filter "label=nevis.job${2:+=$2}" --filter "status=$1" 2>/dev/null
}

job() {  # who holds the run lock, if anyone
    if [ -e "$LOGS/.lock" ] && ! flock -n "$LOGS/.lock" true 2>/dev/null; then
        cat "$LOGS/.lock-holder" 2>/dev/null || echo nightly
    else
        echo none
    fi
}

case "${1:-status}" in
pause)
    secs=${2:-900}
    since=$now
    [ -f "$FLAG" ] && since=$(awk '{print $1; exit}' "$FLAG")
    echo "$since $((now + secs))" > "$FLAG"
    # Experiments only; the nightly run ignores the flag too.
    ids=$(containers running experiment)
    [ -n "$ids" ] && docker pause $ids > /dev/null
    echo "$(date -Is) pause ($(job)) $(echo $ids | wc -w) container(s)" >> "$LOGS/pause.log"
    ;;
resume)
    ids=$(containers paused)
    [ -n "$ids" ] && docker unpause $ids > /dev/null
    if [ -f "$FLAG" ]; then
        read -r since until < "$FLAG"
        end=$(( until < now ? until : now ))
        printf '%s\t%s\n' "$since" "$end" >> "$LOGS/pauses.tsv"
        rm -f "$FLAG"
        echo "$(date -Is) resume after $(( (end - since) / 60 )) min" >> "$LOGS/pause.log"
    fi
    ;;
status)
    j=$(job)
    state=idle
    if [ "$j" != none ]; then
        state=running
        if [ "$j" != nightly ] && [ -f "$FLAG" ]; then
            read -r since until < "$FLAG"
            [ "$until" -gt "$now" ] && state=paused
        fi
    fi
    held=0
    [ "$state" = paused ] && held=$(( now - since ))
    echo "$j $state $held"
    ;;
stop-experiments)
    touch "$HOME_WRF/interrupt"
    ids=$(docker ps -aq --filter label=nevis.job=experiment 2>/dev/null)
    if [ -n "$ids" ]; then
        docker unpause $ids > /dev/null 2>&1
        docker stop -t 30 $ids > /dev/null
    fi
    echo "$(date -Is) stopped the running experiment for the nightly run" >> "$LOGS/pause.log"
    ;;
*)
    echo "usage: $0 pause [seconds] | resume | status | stop-experiments" >&2
    exit 2
    ;;
esac
