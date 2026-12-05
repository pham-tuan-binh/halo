#!/usr/bin/env bash
# Copy the smoke test's records, logs, configs and eval episodes (no weights, no row images) from the VM to
# abc-halo/runs/smoke27/ (git-ignored). From the checkout root, once or in a loop beside the jobs (spot VMs vanish):
#   bash abc-halo/experiments/smoke27/pull.sh [abc-smoke27]
#   while sleep 180; do bash abc-halo/experiments/smoke27/pull.sh >/dev/null 2>&1; done &
set -euo pipefail
C="${1:-abc-smoke27}"
DST="abc-halo/runs/smoke27"
mkdir -p "$DST"
rsync -az --exclude 'checkpoint-*' --exclude 'merged' --exclude 'dataset' --exclude 'data/eval/*' \
    -e "ssh -o StrictHostKeyChecking=no" "$C:scratch/abc-runs/smoke27/" "$DST/"
echo "pulled $C -> $DST"
