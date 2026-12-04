#!/usr/bin/env bash
# GRPO pilot (Q16): fixed eval rows, base eval, LoRA GRPO on the reach rungs, eval of the checkpoints.
# Runs on a 2x H100 VM from abc-halo/infra/sky/train-h100x2.sky.yaml (container abc-halo, Halo's vLLM
# image), from the checkout root:
#
#   bash abc-halo/experiments/grpo-pilot/run.sh data             # train rows (gen seed 1601) + eval rows (1602)
#   bash abc-halo/experiments/grpo-pilot/run.sh eval base        # serve the base model, eval it
#   bash abc-halo/experiments/grpo-pilot/run.sh train            # serve the base model on GPU 1, train on GPU 0
#   bash abc-halo/experiments/grpo-pilot/run.sh eval step20      # fold checkpoint-20 into bf16 weights, serve, eval
#   bash abc-halo/experiments/grpo-pilot/run.sh eval-lora step20 step40   # serve both adapters as LoRA, eval in parallel
#   bash abc-halo/experiments/grpo-pilot/run.sh all              # data, eval base, train, eval every checkpoint
#   bash abc-halo/experiments/grpo-pilot/run.sh warm             # GRPO from warmstart's SFT adapter (see below)
#   bash abc-halo/experiments/grpo-pilot/run.sh dp-smoke 2       # torchrun smoke on 2 (or 4) trainer GPUs + 2 servers
#   bash abc-halo/experiments/grpo-pilot/run.sh stage3           # reach_above 8 x 8, 4 turns, 4 trainers (8x H100 node)
#
# Warm start (`warm`): RUN=warm, CONFIG=configs/grpo-pilot-9b-warm.yaml, train rows from generator seed 1611
# (reach_above 0.75 / reach 0.25, unaided 0.75 / aided 0.25), warmstart's adapter WARM_ADAPTER (default
# <scratch>/abc-runs/warmstart/checkpoint-726) folded into the base as the new base model; then every checkpoint
# is evaluated as a LoRA on that base, and the last one folded too. EVAL_SAMPLES 8 (warmstart's protocol).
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
MODEL=Qwen/Qwen3.5-9B
REVISION=c202236235762e1c871ad0ccb60c8ee5ba337b9a
TRAIN_SEED=1601 TRAIN_ROWS=480
BASE_MODEL="${BASE_MODEL:-$MODEL}"     # the model the run trains on and serves (a local merged path for `warm`)
TRAIN_DATA="${TRAIN_DATA:-train}"     # rows under $OUT/data/<TRAIN_DATA>/train.jsonl
EVAL_SEED=1602 EVAL_ROWS=100 EVAL_SAMPLES="${EVAL_SAMPLES:-4}"
WARM_BASE="${WARM_BASE:-$S/abc-runs/warmstart/merged-step726}"
case "${1:-}" in
dp-smoke)   # torchrun data parallel smoke: N trainer ranks, 2 servers, 2 groups per rank, 3 real steps
    RUN="dp${2:?dp-smoke N}" CONFIG=abc-halo/configs/grpo-pilot-9b-warm-8x8.yaml BASE_MODEL="$WARM_BASE"
    TRAIN_DATA=train-ra TRAINERS="$2" SERVERS="${SERVERS:-2}" GROUPS_PER_STEP=$((2 * $2))
    TRAIN_ARGS="--max_steps=3 --warmup_steps=0 --save_steps=1000 ${TRAIN_ARGS:-}" ;;
stage3)     # reach_above from the warm start, 8 x 8, 4 turns, lr 5e-5, 4 trainer ranks + 2 servers
    RUN="${RUN:-ra8x8}" CONFIG="${CONFIG_STAGE3:-abc-halo/configs/grpo-pilot-9b-warm-8x8.yaml}" BASE_MODEL="$WARM_BASE"
    TRAIN_DATA=train-ra TRAINERS="${TRAINERS:-4}" SERVERS="${SERVERS:-2}" GROUPS_PER_STEP="${GROUPS_PER_STEP:-8}"
    EVAL_SAMPLES="${EVAL_SAMPLES_WARM:-8}" ;;
esac
RUN="${RUN:-pilot}"
TRAINERS="${TRAINERS:-1}"             # trainer GPUs 0..TRAINERS-1 (torchrun above 1)
SERVERS="${SERVERS:-1}"               # vLLM servers on the next GPUs, ports 8000..
if [ "${1:-}" = warm ] || [ "${RUN:-}" = warm ]; then
    RUN=warm CONFIG="${CONFIG_WARM:-abc-halo/configs/grpo-pilot-9b-warm.yaml}" BASE_MODEL="$WARM_BASE"
    TRAIN_DATA=train-warm EVAL_SAMPLES="${EVAL_SAMPLES_WARM:-8}"
fi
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

stop_many() {  # the training servers serve_many started (they hold ports 8000.. and GPUs TRAINERS..)
    local p
    for p in $(sudo docker ps --format '{{.Names}}' | sed -n 's/^\(abc-vllm[0-9]*\)-vllm-server-1$/\1/p'); do
        sudo HALO_SCRATCH="$S" docker compose -p "$p" -f docker-compose.vllm.yml down >/dev/null 2>&1 || true
    done
}

serve_base() {  # serve_base [LORA modules]: BASE_MODEL on :8000, the hub revision only for the hub id
    stop_many
    local rev=""; [ "$BASE_MODEL" = "$MODEL" ] && rev=$REVISION
    REVISION=$rev TEMPLATE=qwen3.5-native.jinja IMAGES=4 LORA="${1:-}" bash abc-halo/infra/sky/serve_halo.sh "$BASE_MODEL"
}

rollouts() {  # rollouts SERVED_NAME RESULT_DIR: the fixed eval rows against the server on :8000
    "${EXEC[@]}" python abc-halo/baseline-sample/rollouts/rollouts.py --rows "$OUT/data/eval/eval.jsonl" \
        --samples "$EVAL_SAMPLES" --model "$1" --contract-model "$MODEL" --observation image \
        --training-config "$CONFIG" --processes 8 --concurrency 6 --keep-trajectories 100 \
        --request-timeout 600 --out "$2" > "$2.log" 2>&1
}

eval_model() {  # eval NAME: base, or stepN (checkpoint-N of $RUN folded into bf16 base weights, as a sync does)
    local name="$1" served res
    mkdir -p "$OUT/eval"
    if [ "$name" = base ]; then res="$OUT/eval/base"; else res="$OUT/eval/$RUN-$name"; fi
    grep -q run_done "$res.log" 2>/dev/null && { log "eval $name: done already"; return 0; }
    if [ "$name" = base ]; then
        REVISION=$REVISION TEMPLATE=qwen3.5-native.jinja IMAGES=4 bash abc-halo/infra/sky/serve_halo.sh "$MODEL"
        served="$MODEL"
    else
        local step="${name#step}" merged="$OUT/merged/$RUN-$name" rev=()
        [ "$BASE_MODEL" = "$MODEL" ] && rev=(--base_revision "$REVISION")
        if [ ! -f "$merged/config.json" ]; then
            log "merge $RUN checkpoint-$step"
            "${EXEC[@]}" python scripts/after_training/merge_peft_adapters.py --streaming \
                --adapter_dir "$OUT/train/$RUN/checkpoint-$step" --output_dir "$merged" "${rev[@]}"
        fi
        TEMPLATE=qwen3.5-native.jinja IMAGES=4 bash abc-halo/infra/sky/serve_halo.sh "$merged"
        served="$merged"
    fi
    log "eval $name: $EVAL_ROWS rows x $EVAL_SAMPLES samples"
    rollouts "$served" "$res"
    log "eval $name: $(tail -1 "$res.log")"
}

eval_lora() {  # eval-lora stepA [stepB ...]: the adapters served beside the base (the trainer's policy, no fold), in parallel
    local lora="" name pids=()
    mkdir -p "$OUT/eval"
    for name in "$@"; do lora="$lora $RUN-$name-lora=$OUT/train/$RUN/checkpoint-${name#step}"; done
    serve_base "$lora --max-loras $#"
    for name in "$@"; do
        local res="$OUT/eval/$RUN-$name-lora"
        grep -q run_done "$res.log" 2>/dev/null && continue
        log "eval $RUN-$name-lora: $EVAL_ROWS rows x $EVAL_SAMPLES samples"
        rollouts "$RUN-$name-lora" "$res" & pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    for name in "$@"; do log "eval $RUN-$name-lora: $(tail -1 "$OUT/eval/$RUN-$name-lora.log")"; done
}

serve_many() {  # SERVERS vLLM servers for BASE_MODEL on GPUs TRAINERS.., ports 8000.., one compose project each
    local i gpu rev="" extra t0
    [ "$BASE_MODEL" = "$MODEL" ] && rev="--revision $REVISION"
    sudo HALO_SCRATCH="$S" docker compose -f docker-compose.vllm.yml down vllm-server >/dev/null 2>&1 || true
    for ((i = 0; i < SERVERS; i++)); do
        gpu=$((TRAINERS + i))
        extra="--chat-template /jinja-templates/qwen3/qwen3.5-native.jinja --max-model-len 32768 --limit-mm-per-prompt.image 4 $rev"
        sudo HALO_SCRATCH="$S" HF_HOME="$S/hf" VLLM_MODEL="$BASE_MODEL" VLLM_PORT=$((8000 + i)) VLLM_CUDA_DEVICES=$gpu \
            VLLM_TOOL_CALLING_FLAGS= VLLM_REASONING_PARSER=qwen3 VLLM_EXTRA_ARGS="$extra" \
            docker compose -p "abc-vllm$i" -f docker-compose.vllm.yml up -d --force-recreate vllm-server 2>&1 | tail -1
    done
    for ((i = 0; i < SERVERS; i++)); do
        t0=$(date +%s)
        until curl -sf "localhost:$((8000 + i))/health" >/dev/null; do
            sleep 5; [ $(( $(date +%s) - t0 )) -gt 900 ] && { log "server $i did not come up"; return 1; }
        done
    done
    log "served $BASE_MODEL on $SERVERS server(s), GPUs $TRAINERS..$((TRAINERS + SERVERS - 1))"
}

train() {
    local dir="$OUT/train/$RUN" cfg="$OUT/train/$RUN.yaml" gpus
    mkdir -p "$dir"
    # Halo reads list fields only from the YAML: train from a copy with the generated rows, the servers and the
    # per-rank accumulation (GROUPS_PER_STEP groups of num_generations over TRAINERS ranks) written in.
    python3 abc-halo/experiments/grpo-pilot/train_config.py "$CONFIG" "$cfg" --rows "$OUT/data/$TRAIN_DATA/train.jsonl" \
        --trainers "$TRAINERS" --servers "$SERVERS" ${GROUPS_PER_STEP:+--groups "$GROUPS_PER_STEP"}
    if [ "$TRAINERS" = 1 ] && [ "$SERVERS" = 1 ]; then serve_base; else serve_many; fi
    gpus=$(seq -s, 0 $((TRAINERS - 1)))
    local model_arg=""; [ "$BASE_MODEL" != "$MODEL" ] && model_arg="--model_name_or_path=$BASE_MODEL"
    log "train $RUN: $cfg trainers=$TRAINERS servers=$SERVERS $model_arg ${TRAIN_ARGS:-}"
    local launch=(python); [ "$TRAINERS" -gt 1 ] && launch=(torchrun --nproc_per_node="$TRAINERS")
    # shellcheck disable=SC2086  # TRAIN_ARGS is a list of --key=value flags
    sudo docker exec -w /workspace -e ABC_RL_PROFILE=render_lite -e CUDA_VISIBLE_DEVICES="$gpus" \
        -e DIST_NCCL_TIMEOUT_MINUTES=60 -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket \
        -e "NCCL_SOCKET_IFNAME=^docker,veth" -e NCCL_DEBUG=WARN abc-halo \
        "${launch[@]}" abc-halo/train_abc_grpo.py "$cfg" --output_dir="$dir" --report_to=none $model_arg ${TRAIN_ARGS:-} \
        > "$dir.log" 2>&1
    log "train $RUN: exit $?"
}

eval_checkpoints() {  # EVAL_STEPS (default: every checkpoint) as LoRA, the last one folded too
    local steps=()
    if [ -n "${EVAL_STEPS:-}" ]; then for n in $EVAL_STEPS; do steps+=("step$n"); done
    else for c in $(ls -d "$OUT/train/$RUN"/checkpoint-* | sort -t- -k2 -n); do steps+=("step${c##*-}"); done; fi
    eval_lora "${steps[@]}"
    eval_model "${steps[-1]}"
}

warm_data() {
    [ -s "$OUT/data/train-warm/train.jsonl" ] && return 0
    log "data: warm train rows seed 1611"
    "${EXEC[@]}" python abc-halo/scripts/make_dataset.py --out "$OUT/data/train-warm" --splits train \
        --generator-seed 1611 --train-rows 300 --rung-mix reach_above=0.75,reach=0.25 \
        --sdk-profile-mix minimal_v2_unaided=0.75,minimal_v2=0.25 --screen
}

ra_data() {  # reach_above only, unaided 0.75 / aided 0.25, generator seed 1622 (stage 3 and the smoke test; 1621 hits a put_relative scene that cannot be placed and make_dataset --screen raises)
    [ -s "$OUT/data/train-ra/train.jsonl" ] && return 0
    log "data: reach_above train rows seed 1622"
    "${EXEC[@]}" python abc-halo/scripts/make_dataset.py --out "$OUT/data/train-ra" --splits train \
        --generator-seed 1622 --train-rows 600 --rung-mix reach_above=1.0 \
        --sdk-profile-mix minimal_v2_unaided=0.75,minimal_v2=0.25 --screen
}

warm_base() {  # fold WARM_ADAPTER into the hub base: the warm start's base model
    local adapter="${WARM_ADAPTER:-$S/abc-runs/warmstart/checkpoint-726}"
    [ -f "$WARM_BASE/config.json" ] && return 0
    log "merge warm start $adapter -> $WARM_BASE"
    "${EXEC[@]}" python scripts/after_training/merge_peft_adapters.py --streaming --adapter_dir "$adapter" \
        --output_dir "$WARM_BASE" --base_revision "$REVISION"
}

case "${1:?usage: run.sh data|eval NAME|eval-lora stepN...|train|all}" in
data) data ;;
eval) eval_model "${2:?eval base|stepN}" ;;
eval-lora) shift; eval_lora "$@" ;;
eval-checkpoints) eval_checkpoints ;;
train) train ;;
all)
    data
    eval_model base
    train
    eval_checkpoints
    ;;
warm)
    data
    warm_data
    warm_base
    train
    eval_checkpoints
    ;;
dp-smoke|stage3)
    data
    ra_data
    warm_base
    train
    if [ "$1" = stage3 ]; then eval_checkpoints; fi
    ;;
*) echo "unknown step $1"; exit 2 ;;
esac
