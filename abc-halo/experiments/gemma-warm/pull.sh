#!/usr/bin/env bash
# Copy the run's records, logs, eval episodes and the adapters (adapter_model.safetensors + config only, no optimizer
# state) from a VM to abc-halo/runs/gemma-warm/<cluster>/ (git-ignored). From the checkout root, in a loop beside jobs:
#   while sleep 300; do bash abc-halo/experiments/gemma-warm/pull.sh abc-smoke27; done
set -euo pipefail
C="${1:-abc-smoke27}"
DST="abc-halo/runs/gemma-warm/$C"
mkdir -p "$DST"
rsync -az --exclude 'merged' --exclude 'dataset' --exclude 'data/*/' --exclude 'rows.jsonl' --exclude 'stress.jsonl' \
    --include 'checkpoint-*/' --include 'checkpoint-*/adapter_*' --include 'checkpoint-*/trainer_state.json' \
    --exclude 'checkpoint-*/*' -e "ssh -o StrictHostKeyChecking=no" "$C:scratch/abc-runs/gemma-warm/" "$DST/"
echo "pulled $C -> $DST"
