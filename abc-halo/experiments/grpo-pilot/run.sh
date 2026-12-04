#!/usr/bin/env bash
# GRPO pilot (Q16): fixed eval rows, base eval, LoRA GRPO on the reach rungs, eval of the checkpoints.
# Runs on a 2x H100 VM from abc-halo/infra/sky/train-h100x2.sky.yaml (container abc-halo, Halo's vLLM
# image), from the checkout root:
#
#   bash abc-halo/experiments/grpo-pilot/run.sh data             # train rows (gen seed 1601) + eval rows (1602)
#   bash abc-halo/experiments/grpo-pilot/run.sh eval base        # serve the base model, eval it
#   bash abc-halo/experiments/grpo-pilot/run.sh train            # serve the base model on GPU 1, train on GPU 0
#   bash abc-halo/experiments/grpo-pilot/run.sh eval step20      # merge checkpoint-20, serve it, eval it
#   bash abc-halo/experiments/grpo-pilot/run.sh all              # data, eval base, train, eval every checkpoint
#
# Environment: OUT (default <scratch>/abc-runs/grpo-pilot), CONFIG (default configs/grpo-pilot-9b-reach.yaml),
# RUN (training run name, default pilot), EVAL_SAMPLES (4), TRAIN_ARGS (extra --key=value for the trainer).
# The eval rows are the eval split (seeds 10,000-19,999), mild, unaided; the held-out split is never generated.
set -euo pipefail
ROOT="$(pwd)"
[ -f "$ROOT/abc-halo/run.py" ] || { echo "run from the checkout root"; exit 2; }
S="$(bash abc-halo/infra/sky/scratch.sh)"
OUT="${OUT:-$S/abc-runs/grpo-pilot}"
CONFIG="${CONFIG:-abc-halo/configs/grpo-pilot-9b-reach.yaml}"
RUN="${RUN:-pilot}"
MODEL=Qwen/Qwen3.5-9B
REVISION=c202236235762e1c871ad0ccb60c8ee5ba337b9a
TRAIN_SEED=1601 TRAIN_ROWS=480
EVAL_SEED=1602 EVAL_ROWS=100 EVAL_SAMPLES="${EVAL_SAMPLES:-4}"
mkdir -p "$OUT"
EXEC=(sudo docker exec -w /workspace -e ABC_RL_PROFILE=render_lite abc-halo)
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }

data() {
    [ -s "$OUT/data/train/train.jsonl" ] && [ -s "$OUT/data/eval/eval.jsonl" ] && return 0
    log "data: train rows seed $TRAIN_SEED, eval rows seed $EVAL_SEED"
    "${EXEC[@]}" python abc-halo/scripts/make_dataset.py --out "$OUT/data/train" --splits train \
        --generator-seed "$TRAIN_SEED" --train-rows "$TRAIN_ROWS" --rung-mix reach_above=0.6,reach=0.4 \
        --sdk-profile-mix minimal_v2=0.5,minimal_v2_unaided=0.5 --screen
    "${EXEC[@]}" python abc-halo/scripts/make_dataset.py --out "$OUT/data/eval" --splits eval \
        --generator-seed "$EVAL_SEED" --eval-rows "$EVAL_ROWS" --rung-mix reach_above=0.5,reach=0.5 \
        --eval-perturbation mild --eval-sdk-profile minimal_v2_unaided --screen
}

eval_model() {  # eval NAME: base, or stepN (checkpoint-N of $RUN, merged into the base)
    local name="$1" served res="$OUT/eval/$1"
    mkdir -p "$OUT/eval"
    grep -q run_done "$res.log" 2>/dev/null && { log "eval $name: done already"; return 0; }
    if [ "$name" = base ]; then
        REVISION=$REVISION TEMPLATE=qwen3.5-native.jinja IMAGES=4 bash abc-halo/infra/sky/serve_halo.sh "$MODEL"
        served="$MODEL"
    else
        local step="${name#step}" merged="$OUT/merged/$RUN-$name"
        if [ ! -f "$merged/config.json" ]; then
            log "merge $RUN checkpoint-$step"
            "${EXEC[@]}" python scripts/after_training/merge_peft_adapters.py --streaming \
                --adapter_dir "$OUT/train/$RUN/checkpoint-$step" --output_dir "$merged" \
                --base_revision "$REVISION"
            # The engine needs the processor and tokenizer beside the merged weights.
            "${EXEC[@]}" python -c "import sys; from transformers import AutoProcessor; \
AutoProcessor.from_pretrained('$MODEL', revision='$REVISION').save_pretrained(sys.argv[1])" "$merged"
        fi
        TEMPLATE=qwen3.5-native.jinja IMAGES=4 bash abc-halo/infra/sky/serve_halo.sh "$merged"
        served="$merged"
    fi
    log "eval $name: $EVAL_ROWS rows x $EVAL_SAMPLES samples"
    "${EXEC[@]}" python abc-halo/baseline-sample/rollouts/rollouts.py --rows "$OUT/data/eval/eval.jsonl" \
        --samples "$EVAL_SAMPLES" --model "$served" --contract-model "$MODEL" --observation image \
        --training-config "$CONFIG" --processes 8 --concurrency 6 --keep-trajectories 100 \
        --request-timeout 600 --out "$res" > "$res.log" 2>&1
    log "eval $name: $(tail -1 "$res.log")"
}

train() {
    local dir="$OUT/train/$RUN" cfg="$OUT/train/$RUN.yaml"
    mkdir -p "$dir"
    # Halo reads `dataset` only from the YAML: train from a copy that points at the generated rows.
    python3 - "$CONFIG" "$cfg" "$OUT/data/train/train.jsonl" <<'EOF'
import re, sys
src, dst, rows = sys.argv[1:]
text = open(src).read()
text, n = re.subn(r"^dataset:\n(- .*\n)+", f"dataset:\n- {rows}\n", text, flags=re.M)
assert n == 1, "config has no dataset list"
open(dst, "w").write(text)
EOF
    REVISION=$REVISION TEMPLATE=qwen3.5-native.jinja IMAGES=4 bash abc-halo/infra/sky/serve_halo.sh "$MODEL"
    log "train $RUN: $cfg ${TRAIN_ARGS:-}"
    # shellcheck disable=SC2086  # TRAIN_ARGS is a list of --key=value flags
    sudo docker exec -w /workspace -e ABC_RL_PROFILE=render_lite -e CUDA_VISIBLE_DEVICES=0 \
        -e DIST_NCCL_TIMEOUT_MINUTES=60 -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket \
        -e "NCCL_SOCKET_IFNAME=^docker,veth" -e NCCL_DEBUG=WARN abc-halo \
        python abc-halo/train_abc_grpo.py "$cfg" --output_dir="$dir" --report_to=none ${TRAIN_ARGS:-} \
        > "$dir.log" 2>&1
    log "train $RUN: exit $?"
}

case "${1:?usage: run.sh data|eval NAME|train|all}" in
data) data ;;
eval) eval_model "${2:?eval base|stepN}" ;;
train) train ;;
all)
    data
    eval_model base
    train
    for c in "$OUT/train/$RUN"/checkpoint-*; do eval_model "step${c##*-}"; done
    ;;
*) echo "unknown step $1"; exit 2 ;;
esac
