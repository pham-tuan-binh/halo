#!/usr/bin/env bash
# Spend guard for the pilot VM: kills a trainer whose log has not moved for STALL_MIN minutes (the hang
# after an OOM seen in the halo-gpu session) and, at DEADLINE_H hours after start, kills every SkyPilot
# keepalive `sleep` so the cluster goes idle and autodown (-i 20 --down) tears it down.
#
#   setsid nohup bash abc-halo/experiments/grpo-pilot/watchdog.sh <out>/train/pilot.log 16 > ~/watchdog.log 2>&1 &
set -uo pipefail
LOG="$1"; DEADLINE_H="${2:-16}"; STALL_MIN="${STALL_MIN:-45}"
END=$(( $(date +%s) + DEADLINE_H * 3600 ))
while true; do
    now=$(date +%s)
    if [ "$now" -gt "$END" ]; then
        echo "$(date -u) deadline: stopping trainer and keepalive"
        sudo docker exec abc-halo pkill -f train_abc_grpo || true
        pkill -f "sleep 86000" || true
        exit 0
    fi
    if sudo docker exec abc-halo pgrep -f train_abc_grpo >/dev/null 2>&1 && [ -f "$LOG" ]; then
        age=$(( now - $(stat -c %Y "$LOG") ))
        if [ "$age" -gt $(( STALL_MIN * 60 )) ] || grep -q "CUDA out of memory" "$LOG"; then
            echo "$(date -u) trainer stalled ${age}s or OOM: killing it"
            sudo docker exec abc-halo pkill -9 -f train_abc_grpo || true
            touch "$LOG.stalled"
        fi
    fi
    sleep 60
done
