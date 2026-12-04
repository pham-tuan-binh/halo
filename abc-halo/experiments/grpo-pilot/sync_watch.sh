#!/usr/bin/env bash
# Live sync check beside a training run: as each saved adapter appears, measure on a spare GPU how much of the
# trainer's intended log-prob change the bf16 fold sent to the engine realises (sync_probe.py), and rewrite the
# report. Needs <probe dir>/tokens.json (sync_probe.py tokens).
#
#   GPU=6 bash abc-halo/experiments/grpo-pilot/sync_watch.sh <run dir> <base model> <probe dir> "2 4 6 10 20 30 40 60"
set -uo pipefail
RUN_DIR="$1"; BASE="$2"; PROBE="$3"; STEPS="$4"
E=(sudo docker exec -w /workspace -e HF_HUB_OFFLINE=1 -e CUDA_VISIBLE_DEVICES="${GPU:-6}" abc-halo
   python abc-halo/experiments/grpo-pilot/sync_probe.py)
for s in $STEPS; do
    until [ -f "$RUN_DIR/checkpoint-$s/adapter_model.safetensors" ]; do
        sleep 30
        # run.sh logs "train <run>: exit" when the trainer ends; stop waiting then
        grep -q "train $(basename "$RUN_DIR"): exit" "$(dirname "$(dirname "$RUN_DIR")")/run.log" 2>/dev/null && \
            [ ! -f "$RUN_DIR/checkpoint-$s/adapter_model.safetensors" ] && exit 0
    done
    sleep 20  # the save finishes writing
    "${E[@]}" trainer --base "$BASE" --checkpoints "$RUN_DIR/checkpoint-$s" --out "$PROBE" >> "$PROBE.log" 2>&1
    "${E[@]}" report --out "$PROBE" --json "$PROBE/summary.json" 2>/dev/null | tail -1
done
