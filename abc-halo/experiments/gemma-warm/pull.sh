#!/usr/bin/env bash
# Copy the run's records, logs, eval episodes and adapter configs + trainer states (weights only with ADAPTERS=1,
# 1.9 GB each; every checkpoint is in the checkpoint bucket anyway) from a VM to abc-halo/runs/gemma-warm/<cluster>/ (git-ignored). From the checkout root, in a loop beside jobs:
#   while sleep 300; do bash abc-halo/experiments/gemma-warm/pull.sh abc-smoke27; done
#   RUN=gemma-v6 DST=abc-halo/runs/gemma-v6/abc-gv6 bash abc-halo/experiments/gemma-warm/pull.sh abc-gv6
set -euo pipefail
C="${1:-abc-smoke27}"
DST="${DST:-abc-halo/runs/gemma-warm/$C}"
mkdir -p "$DST"
rsync -az --exclude 'merged' --exclude 'adapters' --exclude 'dataset' --exclude 'data/*/' --exclude 'rows.jsonl' --exclude 'stress.jsonl' \
    --include 'checkpoint-*/' --include 'checkpoint-*/adapter_config.json' --include 'checkpoint-*/trainer_state.json' \
    $( [ "${ADAPTERS:-0}" = 1 ] && echo "--include checkpoint-*/adapter_model.safetensors" ) \
    --exclude 'checkpoint-*/*' -e "ssh -o StrictHostKeyChecking=no" "$C:scratch/abc-runs/${RUN:-gemma-warm}/" "$DST/"
echo "pulled $C -> $DST"
