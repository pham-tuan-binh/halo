#!/usr/bin/env bash
# First real Gemma-4-26B-A4B warm-start run: LoRA image SFT on the c3 mix (build.sh), then the fixed-row unaided evals.
# On a VM from gemma-warm.sky.yaml (2x H100, a3-highgpu-2g), from the checkout root:
#
#   bash abc-halo/experiments/gemma-warm/run.sh prep        # mix rows from the data bucket -> train/test split by episode
#   bash abc-halo/experiments/gemma-warm/run.sh stress      # 6 steps on the mix's 16 longest rows: the memory ceiling
#   bash abc-halo/experiments/gemma-warm/run.sh train       # one pass, ZeRO-3 on 2 GPUs; resumes from the newest
#                                                           # checkpoint on disk or in the checkpoint bucket
#   bash abc-halo/experiments/gemma-warm/run.sh eval NAME SUITE...   # NAME base|stepN; SUITE main|rungs2|full
#   bash abc-halo/experiments/gemma-warm/run.sh percept NAME         # percept's check-turn probe on NAME
#   bash abc-halo/experiments/gemma-warm/run.sh judged NAME          # python abc-halo/run.py judged-eval (seed 1) on NAME;
#       stepN goes in as --adapter (vLLM LoRA), or JUDGED_MERGED=1 as the merged checkpoint
#
# Model row, template, LoRA targets: experiments/smoke27/models.sh (KEY, default gemma4-26b). Recipe:
# configs/sft-image-lora.yaml (r32/a64 incl. native expert LoRA, lr 1e-4 cosine, 8 rows per optimizer step) with
# num_train_epochs 1, max_length 16384 (exact max of the mix: 15,043 tokens, build.sh tokens.json), a full checkpoint
# (adapter + optimizer) every SAVE (250) steps, eval loss every SAVE steps on the 5 % held-out episodes.
# Evals: the warm-start study's fixed rows (warmstart/run.sh data: reach seed 1602 x 100, touch/grasp_lift seed 1603
# x 32, 42 full-task rows seed 1604; sha256 checked against bigbase/rows.sha256), 8 samples, unaided, contract v3
# (signal-v3.yaml), served by Halo's vLLM image on one GPU (DP=N: data parallelism, failed for Gemma here).
# SHUFFLE=1: shuffle each split's rows (seed 0) after membership is fixed, so image-heavy rows do not sit together in one
# writer batch of Halo's VLM map (2 GB Arrow column cap; a source-ordered mix overflows it).
# Environment: OUT (<scratch>/abc-runs/gemma-warm), DATA (<scratch>/gwdata: the data bucket), CKPT (<scratch>/gwckpt:
# the checkpoint bucket), NGPU (2), SAVE (250), PROCS/CONC (8/6), SAMPLES (8), EVAL_ROWS (all); evals: GPU/PORT (0/8000), MAXLEN
# (vLLM context, 32768), TAG, MAX_TURNS, DEPLOY (see rollouts()); train: START (a model folder to train from instead
# of the hub base, e.g. a merged checkpoint), LR (learning_rate). Every step appends a line to
# $OUT/record.jsonl (step, commit, start, seconds, rc); GPU memory is sampled every 2 s during training.
set -euo pipefail
ROOT="$(pwd)"
[ -f "$ROOT/abc-halo/run.py" ] || { echo "run from the checkout root"; exit 2; }
HERE=abc-halo/experiments/gemma-warm
# shellcheck source=../smoke27/models.sh
source abc-halo/experiments/smoke27/models.sh
KEY="${KEY:-gemma4-26b}"
model_spec "$KEY"
S="$(bash abc-halo/infra/sky/scratch.sh)"
OUT="${OUT:-$S/abc-runs/gemma-warm}"
DATA="${DATA:-$S/gwdata}" CKPT="${CKPT:-$S/gwckpt}"
# ROWS_FILE / IMAGE_ROOT: the mix and the root its /images/ paths are re-rooted to; LINKS "name=target ..." makes
# IMAGE_ROOT/images/<name> point at <target> (a mix gathered from several buckets); TRAIN_MAXLEN: max_length, rows
# whose exact count (tokens_exact + 8) exceeds it are left out at prep and reported.
# VAL_FILE: an explicit validation file (its rows are the held-out split; nothing is re-split by episode).
VAL_FILE="${VAL_FILE:-}"
ROWS_FILE="${ROWS_FILE:-$DATA/train.jsonl}" IMAGE_ROOT="${IMAGE_ROOT:-$DATA}" TRAIN_MAXLEN="${TRAIN_MAXLEN:-16384}"
NGPU="${NGPU:-2}" SAVE="${SAVE:-250}" PROCS="${PROCS:-8}" CONC="${CONC:-6}" SAMPLES="${SAMPLES:-8}"
CONTRACT=abc-halo/baseline-sample/signal/configs/signal-v3.yaml
mkdir -p "$OUT"
EXEC=(sudo docker exec -w /workspace -e ABC_RL_PROFILE=render_lite abc-halo)
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }

record() {  # record STEP CMD...: run a command and append its record
    local step="$1" t0 rc=0
    shift
    t0=$(date +%s)
    "$@" || rc=$?
    printf '{"step":"%s","commit":"%s","start":%s,"seconds":%s,"rc":%s}\n' "$step" \
        "$(git rev-parse --short HEAD 2>/dev/null || echo none)" "$t0" "$(( $(date +%s) - t0 ))" "$rc" >> "$OUT/record.jsonl"
    return "$rc"
}

links() {  # IMAGE_ROOT/images/<name> -> <target> for each LINKS entry
    local link
    for link in ${LINKS:-}; do
        mkdir -p "$IMAGE_ROOT/images" && ln -sfn "${link#*=}" "$IMAGE_ROOT/images/${link%%=*}"
    done
}

prep() {  # rows re-rooted to the data mount, split by episode (5 %, seed 0)
    [ -f "$OUT/split/split.json" ] && { log "prep: done already"; return 0; }
    links
    local src dst
    for src in "$ROWS_FILE" ${VAL_FILE:+"$VAL_FILE"}; do
        dst="$OUT/rows.jsonl"
        [ "$src" = "${VAL_FILE:-}" ] && dst="$OUT/val.jsonl"
        python3 - "$src" "$dst" "$TRAIN_MAXLEN" <<'PY' | tee -a "$OUT/run.log"
import collections, json, sys
src, dst, maxlen = sys.argv[1], sys.argv[2], int(sys.argv[3])
kept, dropped = 0, collections.Counter()
with open(dst, "w") as f:
    for line in open(src):
        r = json.loads(line)
        if r["tokens_exact"] + 8 > maxlen:
            dropped[(r.get("mix_tag") or "?", r.get("n_assistant"))] += 1
            continue
        f.write(line)
        kept += 1
print(f"prep: max_length {maxlen}: kept {kept}, dropped {sum(dropped.values())} " + json.dumps({f"{k[0]}:{k[1]}turns": v for k, v in sorted(dropped.items())}))
PY
    done
    # NO_RELOCATE=1: the rows' absolute image paths already exist on this host (the data was copied to the same path).
    if [ "${NO_RELOCATE:-0}" != 1 ]; then
        python3 abc-halo/infra/sft/relocate_rows.py "$OUT/rows.jsonl" "$IMAGE_ROOT"
        [ -n "$VAL_FILE" ] && python3 abc-halo/infra/sft/relocate_rows.py "$OUT/val.jsonl" "$IMAGE_ROOT"
    fi
    cp "$(dirname "$ROWS_FILE")/tokens.json" "$DATA/select.log" "$OUT/" 2>/dev/null || true
    local rows_arg="$OUT/rows.jsonl"
    [ -n "$VAL_FILE" ] && rows_arg="$OUT/rows.jsonl=$OUT/val.jsonl"
    record prep "${EXEC[@]}" python abc-halo/baseline-sample/warmstart/split_rows.py --rows "$rows_arg" \
        --out "$OUT/split" --seed 0 --val-frac 0.05 ${SHUFFLE:+--shuffle}
}

newest() {  # newest complete checkpoint (trainer_state.json is written last) under $1
    local d
    for d in "$1"/checkpoint-*; do
        if [ -f "$d/trainer_state.json" ]; then echo "$d"; fi
    done | sort -t- -k2 -n | tail -1
}

sync_ckpts() {  # copy each complete checkpoint to the bucket once (a spot VM's disk dies with it)
    local d
    while true; do
        for d in "$OUT"/train/checkpoint-*; do
            [ -f "$d/trainer_state.json" ] && [ ! -f "$CKPT/$(basename "$d")/trainer_state.json" ] || continue
            sleep 30   # let the writer finish the directory
            # No directory rename on the bucket mount (rclone left a file behind): copy in place, the completeness
            # marker (trainer_state.json) last.
            sudo mkdir -p "$CKPT/$(basename "$d")" \
                && sudo cp -r $(ls -d "$d"/* | grep -v '/trainer_state.json$') "$CKPT/$(basename "$d")/" \
                && sudo cp "$d/trainer_state.json" "$CKPT/$(basename "$d")/" && log "sync: $(basename "$d") -> bucket"
        done
        sleep 60
    done
}

train() {
    local dir="$OUT/train" cfg="$OUT/train.yaml" resume="" last
    [ -f "$dir/done" ] && { log "train: done already"; return 0; }
    sudo mkdir -p "$dir"
    last=$(newest "$dir")
    if [ -z "$last" ] && [ -n "$(newest "$CKPT")" ]; then
        last=$(newest "$CKPT")
        log "train: restoring $(basename "$last") from the bucket"
        sudo cp -r "$last" "$dir/"
    fi
    last=$(newest "$dir")
    [ -n "$last" ] && resume="--resume_from_checkpoint=$last"
    model_config "$KEY" abc-halo/configs/sft-image-lora.yaml "$cfg" "dataset=$OUT/split/dataset" \
        num_train_epochs=1.0 max_length="$TRAIN_MAXLEN" save_steps="$SAVE" eval_steps="$SAVE" save_only_model=false \
        "gradient_accumulation_steps=$(( 8 / NGPU ))" output_dir="$dir" \
        ${START:+"model_name_or_path=$START" "model_revision=main"} ${LR:+"learning_rate=$LR"}
    log "train: $cfg -> $dir ngpu=$NGPU ${resume:-from scratch}"
    sync_ckpts > /dev/null 2>&1 &
    local syncer=$! sampler rc=0
    nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 2 >> "$dir.gpu.csv" &
    sampler=$!
    record train "${EXEC[@]}" bash -c "torchrun --nproc_per_node=$NGPU scripts/training/sft.py '$cfg' --report_to=none \
        --fsdp_reshard_after_forward=true $resume ${TRAIN_ARGS:-} >> '$dir.log' 2>&1" || rc=$?
    kill "$sampler" 2>/dev/null || true
    sleep 90   # the syncer's last copy
    kill "$syncer" 2>/dev/null || true
    log "train: rc=$rc peak_gpu_mib_per_gpu=$(awk -F, '{gsub(/[^0-9]/,"",$3); if ($3+0 > m[$2+0]) m[$2+0] = $3+0} END {for (g in m) printf "%s:%s ", g, m[g]}' "$dir.gpu.csv")"
    [ "$rc" = 0 ] && sudo touch "$dir/done"
    return "$rc"
}

stress() {  # the 16 longest rows (exact counts) that fit TRAIN_MAXLEN, 1 per rank per optimizer step, the run's
    # settings: peak memory at max_length on NGPU GPUs
    local dir="$OUT/stress-$NGPU-$TRAIN_MAXLEN" cfg="$OUT/stress-$NGPU-$TRAIN_MAXLEN.yaml" sampler rc=0
    [ -f "$dir/done" ] && { log "stress: done already"; return 0; }
    links
    python3 - "$ROWS_FILE" "$OUT/stress.jsonl" "$TRAIN_MAXLEN" <<'PY'
import json, sys
rows = [r for r in map(json.loads, open(sys.argv[1])) if r["tokens_exact"] + 8 <= int(sys.argv[3])]
rows = sorted(rows, key=lambda r: -r["tokens_exact"])[:16]
for i, r in enumerate(rows):
    r["episode"] = f"stress-{i}"
open(sys.argv[2], "w").write("".join(json.dumps(r) + "\n" for r in rows))
print("stress rows tokens", [r["tokens_exact"] for r in rows])
PY
    python3 abc-halo/infra/sft/relocate_rows.py "$OUT/stress.jsonl" "$IMAGE_ROOT"
    sudo rm -rf "$OUT/stress-split"
    record prep-stress "${EXEC[@]}" python abc-halo/baseline-sample/warmstart/split_rows.py --rows "$OUT/stress.jsonl" \
        --out "$OUT/stress-split" --seed 0 --val-frac 0.1
    model_config "$KEY" abc-halo/configs/sft-image-lora.yaml "$cfg" "dataset=$OUT/stress-split/dataset" \
        max_length="$TRAIN_MAXLEN" save_steps=1000 eval_steps=1000 gradient_accumulation_steps=1 output_dir="$dir"
    sudo mkdir -p "$dir"
    nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 2 >> "$dir.gpu.csv" &
    sampler=$!
    record stress "${EXEC[@]}" bash -c "torchrun --nproc_per_node=$NGPU scripts/training/sft.py '$cfg' --report_to=none \
        --fsdp_reshard_after_forward=true --max_steps=6 --eval_strategy=no --save_strategy=no > '$dir.log' 2>&1" || rc=$?
    kill "$sampler" 2>/dev/null || true
    log "stress ngpu=$NGPU max_length=$TRAIN_MAXLEN: rc=$rc peak_gpu_mib_per_gpu=$(awk -F, '{gsub(/[^0-9]/,"",$3); if ($3+0 > m[$2+0]) m[$2+0] = $3+0} END {for (g in m) printf "%s:%s ", g, m[g]}' "$dir.gpu.csv") $(grep -oE "[0-9]+/6 \[[^]]*\]" "$dir.log" | tail -1)"
    [ "$rc" = 0 ] && sudo touch "$dir/done"
    return "$rc"
}

# One server per (GPU, PORT): PORT 8000 is the compose file's default project, others get their own, so two evals
# can share a 2-GPU VM (GPU=1 PORT=8001).
GPU="${GPU:-0}" PORT="${PORT:-8000}"
COMPOSE=(docker compose -f docker-compose.vllm.yml)
[ "$PORT" = 8000 ] || COMPOSE=(docker compose -p "abc-vllm-$PORT" -f docker-compose.vllm.yml)
stop_server() { sudo HALO_SCRATCH="$S" VLLM_PORT="$PORT" "${COMPOSE[@]}" down vllm-server >/dev/null 2>&1 || true; }

ckpt_of() {  # ckpt_of stepN: the checkpoint directory on disk, else from the bucket
    local d="$OUT/train/checkpoint-${1#step}"
    [ -f "$d/adapter_config.json" ] || d="$CKPT/checkpoint-${1#step}"
    echo "$d"
}

local_adapter() {  # local_adapter stepN: the adapter (waiting for training to save it) copied onto local disk
    local ck adapter="$OUT/adapters/$1" t0
    [ -f "$adapter/adapter_model.safetensors" ] && { echo "$adapter"; return 0; }
    t0=$(date +%s)
    # A bucket copy appears file by file: wait for every file the merge or the server reads.
    until ck=$(ckpt_of "$1") && [ -f "$ck/trainer_state.json" ] && [ -f "$ck/adapter_model.safetensors" ] \
        && [ -f "$ck/adapter_config.json" ]; do
        [ $(( $(date +%s) - t0 )) -lt 7200 ] || { echo "no checkpoint $1 after 2 h" >&2; return 1; }
        sleep 60
    done
    sleep 30
    sudo mkdir -p "$adapter" && sudo cp "$ck"/adapter_* "$ck/trainer_state.json" "$adapter/"
    echo "$adapter"
}

merge() {  # merge stepN: the adapter folded into the base (streaming), with the processor beside it
    local merged="$OUT/merged/$1" adapter
    [ -f "$merged/config.json" ] && return 0
    adapter=$(local_adapter "$1")
    record "merge-$1" "${EXEC[@]}" python scripts/after_training/merge_peft_adapters.py --streaming \
        --adapter_dir "$adapter" --output_dir "$merged" --base_revision "$REV"
    "${EXEC[@]}" python -c "import sys; from transformers import AutoProcessor; \
AutoProcessor.from_pretrained('$HUB', revision='$REV').save_pretrained(sys.argv[1])" "$merged"
}

serve() {  # serve NAME: base or a merged checkpoint, Halo's vLLM image on GPU $GPU (DP=N: data parallel), port $PORT
    local name="$1" model="$HUB" rev="--revision $REV" tpl="$S/templates/$(basename "$TEMPLATE")" gpus devices
    if [ "$name" != base ]; then merge "$name"; model="$OUT/merged/$name"; rev=""; fi
    SERVED="$model"
    gpus="${DP:-1}"   # DP=2 crash-looped on Gemma in the compose setup (NCCL 'invalid usage' at worker start)
    devices="$GPU"
    [ "$gpus" -gt 1 ] && devices="$(seq -s, 0 $(( gpus - 1 )))"
    local extra="--chat-template $tpl --max-model-len ${MAXLEN:-32768} --limit-mm-per-prompt.image 24 \
--data-parallel-size $gpus $rev $SERVE" served_args="$S/served-$PORT.args"
    # HUB_TEMPLATE=1: the model's own chat template (the hub's, saved beside a merged checkpoint), as published.
    [ "${HUB_TEMPLATE:-0}" = 1 ] && extra="${extra#--chat-template $tpl }"
    # A running server is reused only if it serves this model with these arguments (e.g. the same context length).
    if curl -sf "localhost:$PORT/v1/models" 2>/dev/null | grep -q "\"id\":\"$model\"" \
        && [ "$(cat "$served_args" 2>/dev/null)" = "$model $devices $extra" ]; then
        return 0
    fi
    mkdir -p "$S/templates" && cp "$TEMPLATE" "$tpl"
    stop_server
    log "serve $name: $model gpus=$devices port=$PORT mem=$MEM args: $extra"
    HALO_SCRATCH="$S" HF_HOME="$S/hf" VLLM_MODEL="$model" VLLM_CUDA_DEVICES="$devices" VLLM_PORT="$PORT" \
    VLLM_GPU_MEM="$MEM" VLLM_TOOL_CALLING_FLAGS= VLLM_REASONING_PARSER="$PARSER" VLLM_EXTRA_ARGS="$extra" \
        sudo -E "${COMPOSE[@]}" up -d vllm-server 2>&1 | tail -1
    local t0
    t0=$(date +%s)
    until curl -sf "localhost:$PORT/health" >/dev/null; do
        sleep 10
        if [ $(( $(date +%s) - t0 )) -gt 2400 ]; then
            sudo HALO_SCRATCH="$S" VLLM_PORT="$PORT" "${COMPOSE[@]}" logs --tail 80 vllm-server > "$OUT/serve-$name.fail.log" 2>&1
            log "serve $name: FAILED"; stop_server; return 1
        fi
    done
    echo "$model $devices $extra" > "$served_args"
    log "serve $name: ready after $(( $(date +%s) - t0 ))s"
}

data() {  # the warm-start study's fixed eval rows (same command and seeds), checked against bigbase's sha256
    [ -s "$OUT/data/full/eval.jsonl" ] || OUT="$OUT" bash abc-halo/baseline-sample/warmstart/run.sh data >/dev/null
    (cd "$OUT/data" && sha256sum -c "$ROOT/abc-halo/baseline-sample/bigbase/rows.sha256")
}

rollouts() {  # rollouts NAME SUITE ROWS; TAG names the result directory (NAME$TAG), MAX_TURNS sets the (silent under
    # c3) turn cap in a copy of the contract, DEPLOY=1 is deployment mode (the success check does not end an episode)
    local tag="$1${TAG:-}" res contract="$CONTRACT" kwargs="{}"
    res="$OUT/eval/$tag/$2"
    grep -q run_done "$res.log" 2>/dev/null && { log "$tag/$2: done already"; return 0; }
    sudo mkdir -p "$OUT/eval/$tag"
    if [ -n "${MAX_TURNS:-}" ]; then
        contract="$OUT/eval/$tag/contract-cap$MAX_TURNS.yaml"
        sed "s/^max_turns: .*/max_turns: $MAX_TURNS/" "$CONTRACT" | sudo tee "$contract" > /dev/null
        grep -q "^max_turns: $MAX_TURNS$" "$contract" || { log "no max_turns in $CONTRACT"; return 1; }
    fi
    [ "${DEPLOY:-0}" = 1 ] && kwargs='{"end_on_success": false}'
    local rows="$3"   # EVAL_ROWS=N: only the suite's first N rows (a small test of the stages)
    if [ -n "${EVAL_ROWS:-}" ]; then rows="$OUT/eval/$tag/$2.rows.jsonl"; head -n "$EVAL_ROWS" "$3" | sudo tee "$rows" > /dev/null; fi
    set -- "$1" "$2" "$rows"
    log "$tag/$2: $(wc -l < "$3") rows x $SAMPLES, unaided, $contract, env_kwargs $kwargs, port $PORT"
    record "eval-$tag-$2" "${EXEC[@]}" bash -c "python abc-halo/baseline-sample/rollouts/rollouts.py \
        --rows '$3' --samples $SAMPLES --model '$SERVED' --contract-model '$HUB' --observation image \
        --training-config $contract --env-kwargs '$kwargs' --base-url http://localhost:$PORT/v1 \
        --processes $PROCS --concurrency $CONC --keep-trajectories 100 --request-timeout 600 --out '$res' > '$res.log' 2>&1"
    log "$tag/$2: $(tail -1 "$res.log")"
}

evaluate() {  # evaluate NAME SUITE...
    local name="$1" s d="$OUT/data"
    shift
    data
    serve "$name"
    for s in "$@"; do
        case "$s" in
        main) rollouts "$name" main "$d/eval/eval.jsonl" ;;
        rungs2) rollouts "$name" rungs2 "$d/rungs2/eval.jsonl" ;;
        full) rollouts "$name" full "$d/full/eval.jsonl" ;;
        *) echo "unknown suite $s"; exit 2 ;;
        esac
    done
}

percept() {  # percept NAME: percept's check-turn probe (states, requests, the swap variants), asked of NAME
    local p="$OUT/percept" P=abc-halo/baseline-sample/percept
    serve "$1"
    OUT="$p" bash "$P/run.sh" states requests
    OUT="$p" MODELS_ASK="$KEY-$1=$SERVED" VARIANTS="${PERCEPT_VARIANTS:-h-full h-prev h-donor q-off}" bash "$P/run.sh" ask score
}

general() {  # general NAME: the general-ability check (abc-halo/general_check) on base or a merged checkpoint, served
    # with the model's own chat template (HUB_TEMPLATE=1 unless set) or ours (HUB_TEMPLATE=0)
    HUB_TEMPLATE="${HUB_TEMPLATE:-1}" serve "$1" || return 1
    local tag="$1-$([ "${HUB_TEMPLATE:-1}" = 1 ] && echo hub || echo ours)"
    log "general $tag"
    record "general-$tag" python3 abc-halo/general_check/run.py run --base-url "http://127.0.0.1:$PORT/v1" \
        --model "$SERVED" --out "$OUT/general/$tag" ${GENERAL_ARGS:-} > "$OUT/general-$tag.log" 2>&1
    log "general $tag: $(tail -1 "$OUT/general-$tag.log")"
}

judged() {  # judged NAME: the manifest's eval command, base or an adapter
    local args=(--model "$HUB" --revision "$REV") tag="$1"
    if [ "$1" != base ]; then
        if [ "${JUDGED_MERGED:-0}" = 1 ]; then
            merge "$1"
            args=(--model "$OUT/merged/$1" --chat-template "$TEMPLATE" --reasoning-parser "$PARSER" --server-args "$SERVE")
            tag="$1-merged"
        else
            args+=(--adapter "$(local_adapter "$1")")
        fi
    fi
    stop_server
    log "judged $tag"
    record "judged-$tag" env HALO_SCRATCH="$S" HF_HOME="$S/hf" ABC_DOCKER="sudo -E docker" \
        "$HOME/.local/bin/uv" run --no-project --python 3.12 python abc-halo/run.py judged-eval "${args[@]}" --seed 1 \
        --server-mem "$MEM" --out "$OUT/judged/$tag" ${JUDGED_ARGS:-} > "$OUT/judged-$tag.log" 2>&1
    log "judged $tag: $(grep '^result' "$OUT/judged-$tag.log" | tail -1)"
}

case "${1:?usage: run.sh prep|train|eval NAME SUITE...|percept NAME|stop}" in
prep) prep ;;
general) shift; for n in "$@"; do general "$n"; done ;;
stress) stress ;;
train) prep; train ;;
eval) shift; evaluate "$@" ;;
merge) merge "$2" ;;
prepare) data; merge "$2" ;;   # before parallel evals on one VM: rows and the merged model, once
percept) percept "$2" ;;
judged) judged "$2" ;;
stop) stop_server ;;
*) echo "unknown step $1"; exit 2 ;;
esac
