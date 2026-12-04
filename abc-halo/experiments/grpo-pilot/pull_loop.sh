#!/usr/bin/env bash
# Copy a pilot VM's outputs to this host every few minutes, so a spot preemption loses at most one interval:
# adapters (no prefetch queue or scheduler state), training logs and completions, sync arrays, eval outputs, run.log.
#
#   bash abc-halo/experiments/grpo-pilot/pull_loop.sh abc-grpo8 abc-halo/runs/grpo-pilot [interval_s]
set -uo pipefail
HOST="$1"; DEST="$2"; EVERY="${3:-300}"
REMOTE=scratch/abc-runs/grpo-pilot
mkdir -p "$DEST"
while true; do
    rsync -az --exclude 'prefetch_pending*' --exclude 'scheduler.pt' -e "ssh -o LogLevel=ERROR -o ConnectTimeout=20" \
        "$HOST:$REMOTE/train" "$HOST:$REMOTE/sync" "$HOST:$REMOTE/eval" "$HOST:$REMOTE/run.log" "$DEST/" 2>/dev/null
    echo "$(date -u +%H:%M:%S) pulled rc=$?"
    sleep "$EVERY"
done
