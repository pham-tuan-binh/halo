#!/usr/bin/env bash
# Bigger-base smoke test (agent smoke27): does the image LoRA SFT -> merge -> serve -> unaided eval chain run on a new
# base model, what does it need, what does it cost. On a VM from smoke27.sky.yaml, from the checkout root:
#
#   bash abc-halo/experiments/smoke27/run.sh fetch KEY            # pinned weights into $S/hf
#   bash abc-halo/experiments/smoke27/run.sh prep                 # smoke rows (make_rows.py) -> train/test DatasetDicts
#   bash abc-halo/experiments/smoke27/run.sh sft KEY [STEPS]      # LoRA image SFT, STEPS (40) optimizer steps of 8 rows
#   bash abc-halo/experiments/smoke27/run.sh stress KEY [STEPS]   # 2-episode rows (~2x the longest c3 row), batch 1
#       STRESS=stress16 MAXLEN=18432: make_rows.py --stress-est rows of 16.8-17.9k real tokens (the recipe's 16k limit)
#   bash abc-halo/experiments/smoke27/run.sh merge KEY            # last adapter merged into the base (streaming, CPU)
#   bash abc-halo/experiments/smoke27/run.sh eval KEY base|tuned  # serve, 10 reach rows x 4 samples, unaided, contract v3
#   bash abc-halo/experiments/smoke27/run.sh judged KEY [base|tuned]  # python abc-halo/run.py judged-eval for that model
#
# KEY is a row of models.sh (qwen35-9b, qwen38-27b, gemma4-26b): hub id, pinned revision, chat template (trained and
# served), assistant marker, LoRA targets, vLLM reasoning parser. The SFT config is configs/sft-image-lora.yaml with
# that row's keys (models.sh model_config), written to $OUT/<KEY>/train.yaml.
# Environment: OUT (<scratch>/abc-runs/smoke27), CONFIG_APPEND (a YAML line added to the SFT config), NGPU (training GPUs, 1: torchrun FSDP2 above 1, same 8 rows per
# optimizer step), TRAIN_ARGS (extra sft.py overrides), SAMPLES (4), EVAL_ROWS (10).
# Every step appends one line to $OUT/record.jsonl (step, commit, start, seconds, rc); GPU memory is sampled every
# 2 s during training into $OUT/<KEY>/<step>.gpu.csv (nvidia-smi, the whole GPU).
set -euo pipefail
ROOT="$(pwd)"
[ -f "$ROOT/abc-halo/run.py" ] || { echo "run from the checkout root"; exit 2; }
HERE=abc-halo/experiments/smoke27
# shellcheck source=models.sh
source "$HERE/models.sh"
S="$(bash abc-halo/infra/sky/scratch.sh)"
OUT="${OUT:-$S/abc-runs/smoke27}"
CONTRACT=abc-halo/baseline-sample/signal/configs/signal-v3.yaml   # contract c3: every image kept, no turn count
STRESS="${STRESS:-stress}" NGPU="${NGPU:-1}" SAMPLES="${SAMPLES:-4}" EVAL_ROWS="${EVAL_ROWS:-10}" PROCS="${PROCS:-4}" CONC="${CONC:-10}"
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

fetch() {
    model_spec "$1"
    log "fetch $HUB@$REV"
    record "fetch-$1" "${EXEC[@]}" bash -c "hf download $HUB --revision $REV --cache-dir $S/hf/hub --quiet >/dev/null"
    log "fetch $1: $(du -sh "$S/hf/hub/models--${HUB/\//--}" | cut -f1)"
}

prep() {  # the smoke rows from the file mount, re-rooted, split by episode (train/test) and a stress set
    [ -f "$OUT/split/split.json" ] && [ -f "$OUT/$STRESS/split.json" ] && { log "prep: done already"; return 0; }
    sudo mkdir -p "$S/smoke27" && sudo chown "$(id -u)" "$S/smoke27"
    [ -f "$S/smoke27/train.jsonl" ] || cp -r "$HOME/smoke27-rows/." "$S/smoke27/"
    [ -f "$S/smoke27/$STRESS.jsonl" ] || cp "$HOME/smoke27-rows/$STRESS.jsonl" "$S/smoke27/"
    for f in train "$STRESS"; do python3 abc-halo/infra/sft/relocate_rows.py "$S/smoke27/$f.jsonl" "$S/smoke27"; done
    [ -f "$OUT/split/split.json" ] || record prep "${EXEC[@]}" python abc-halo/baseline-sample/warmstart/split_rows.py \
        --rows "$S/smoke27/train.jsonl" --out "$OUT/split" --seed 0 --val-frac 0.05
    [ -f "$OUT/$STRESS/split.json" ] || record "prep-$STRESS" "${EXEC[@]}" python \
        abc-halo/baseline-sample/warmstart/split_rows.py --rows "$S/smoke27/$STRESS.jsonl" --out "$OUT/$STRESS" \
        --seed 0 --val-frac 0.1
}

train() {  # train KEY NAME DATASET STEPS EXTRA...: one Halo SFT run, GPU memory sampled beside it
    local key="$1" name="$2" data="$3" steps="$4"
    shift 4
    local dir="$OUT/$key/$name" cfg="$OUT/$key/$name.yaml"
    [ -f "$dir/done" ] && { log "$key/$name: done already"; return 0; }
    mkdir -p "$OUT/$key"
    model_config "$key" abc-halo/configs/sft-image-lora.yaml "$cfg" "dataset=$data" "$@"
    [ -z "${CONFIG_APPEND:-}" ] || echo "$CONFIG_APPEND" >> "$cfg"   # one YAML line, e.g. a liger_kernel_config map
    stop_server
    log "$key/$name: $cfg -> $dir ($steps steps) ${TRAIN_ARGS:-}"
    local launcher=python
    if [ "$NGPU" -gt 1 ]; then
        launcher="torchrun --nproc_per_node=$NGPU"
        grep -q '^gradient_accumulation_steps: 8$' "$cfg" && \
            sed -i "s/^gradient_accumulation_steps: 8$/gradient_accumulation_steps: $(( 8 / NGPU ))/" "$cfg"
    fi
    nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 2 >> "$dir.gpu.csv" &
    local sampler=$!
    local rc=0
    record "$name-$key" "${EXEC[@]}" bash -c "$launcher scripts/training/sft.py '$cfg' --output_dir='$dir' --report_to=none \
        --max_steps=$steps --save_steps=$steps --eval_steps=$steps ${TRAIN_ARGS:-} > '$dir.log' 2>&1" || rc=$?
    kill "$sampler" 2>/dev/null || true
    log "$key/$name: rc=$rc ngpu=$NGPU peak_gpu_mib_per_gpu=$(awk -F, '{gsub(/[^0-9]/,"",$3); if ($3+0 > m[$2+0]) m[$2+0] = $3+0} END {for (g in m) printf "%s:%s ", g, m[g]}' "$dir.gpu.csv")"
    summarize "$dir" | tee -a "$OUT/run.log"
    [ "$rc" = 0 ] && sudo touch "$dir/done"
    return "$rc"
}

summarize() {  # loss, step times and token counts from the trainer log
    python3 - "$1.log" <<'EOF'
import ast, json, re, sys
logs = [ast.literal_eval(m) for m in re.findall(r"^(\{'loss'.*\})\s*$", open(sys.argv[1]).read(), flags=re.M)]
evals = re.findall(r"'eval_loss': '?([0-9.]+)", open(sys.argv[1]).read())
loss = [round(float(d["loss"]), 4) for d in logs]
out = {"steps_logged": len(loss), "loss_first5": loss[:5], "loss_last5": loss[-5:], "eval_loss": evals}
for key in ("train_runtime", "train_steps_per_second"):
    m = re.search(rf"'{key}': '?([0-9.]+)", open(sys.argv[1]).read())
    out[key] = float(m.group(1)) if m else None
toks = [d.get("num_tokens") for d in logs if "num_tokens" in d]
if toks:
    out["num_tokens_last"] = toks[-1]
print("summary " + json.dumps(out))
EOF
}

stop_server() {
    sudo HALO_SCRATCH="$S" docker compose -f docker-compose.vllm.yml down vllm-server >/dev/null 2>&1 || true
}

last_ckpt() { ls -d "$OUT/$1/sft"/checkpoint-* | sort -t- -k2 -n | tail -1; }

merge() {  # the last SFT adapter folded into the base, with the base's processor beside it
    model_spec "$1"
    local ck merged="$OUT/$1/merged"
    [ -f "$merged/config.json" ] && return 0
    ck=$(last_ckpt "$1")
    log "merge $ck"
    record "merge-$1" "${EXEC[@]}" python scripts/after_training/merge_peft_adapters.py --streaming \
        --adapter_dir "$ck" --output_dir "$merged" --base_revision "$REV"
    "${EXEC[@]}" python -c "import sys; from transformers import AutoProcessor; \
AutoProcessor.from_pretrained('$HUB', revision='$REV').save_pretrained(sys.argv[1])" "$merged"
}

serve() {  # serve KEY base|tuned: Halo's vLLM image; the model's template from a copy on scratch (mounted there)
    model_spec "$1"
    local model="$HUB" rev="--revision $REV" tpl="$S/templates/$(basename "$TEMPLATE")"
    if [ "$2" = tuned ]; then merge "$1"; model="$OUT/$1/merged"; rev=""; fi
    if curl -sf localhost:8000/v1/models 2>/dev/null | grep -q "\"id\":\"$model\""; then SERVED="$model"; return 0; fi
    mkdir -p "$S/templates" && cp "$TEMPLATE" "$tpl"
    stop_server
    local extra="--chat-template $tpl --max-model-len 32768 --limit-mm-per-prompt.image 24 $rev $SERVE ${SERVE_ARGS:-}"
    log "serve $1/$2: $model mem=$MEM parser=${PARSER:-none} args: $extra"
    HALO_SCRATCH="$S" HF_HOME="$S/hf" VLLM_MODEL="$model" VLLM_CUDA_DEVICES=0 VLLM_GPU_MEM="$MEM" \
    VLLM_TOOL_CALLING_FLAGS= VLLM_REASONING_PARSER="$PARSER" VLLM_EXTRA_ARGS="$extra" \
        sudo -E docker compose -f docker-compose.vllm.yml up -d vllm-server 2>&1 | tail -1
    local t0
    t0=$(date +%s)
    until curl -sf localhost:8000/health >/dev/null; do
        sleep 10
        if [ $(( $(date +%s) - t0 )) -gt 2400 ]; then
            sudo docker compose -f docker-compose.vllm.yml logs --tail 80 vllm-server > "$OUT/serve-$1-$2.fail.log" 2>&1
            log "serve $1/$2: FAILED (log: $OUT/serve-$1-$2.fail.log)"; stop_server; return 1
        fi
    done
    sudo docker compose -f docker-compose.vllm.yml logs vllm-server > "$OUT/serve-$1-$2.log" 2>&1 || true
    log "serve $1/$2: ready after $(( $(date +%s) - t0 ))s"
    SERVED="$model"
}

evaldata() {  # the first EVAL_ROWS of the team's fixed reach rows (generator seed 1602, the judged eval's set)
    local d="$OUT/data"
    [ -s "$d/reach10.jsonl" ] && return 0
    record data "${EXEC[@]}" python abc-halo/scripts/make_dataset.py --out "$d/eval" --splits eval \
        --generator-seed 1602 --eval-rows 100 --rung-mix reach_above=0.5,reach=0.5 \
        --eval-perturbation mild --eval-sdk-profile minimal_v2_unaided --screen
    head -n "$EVAL_ROWS" "$d/eval/eval.jsonl" | sudo tee "$d/reach10.jsonl" > /dev/null
}

evaluate() {  # evaluate KEY base|tuned
    local res="$OUT/eval/$1-$2"
    evaldata
    model_spec "$1"
    grep -q run_done "$res.log" 2>/dev/null && { log "eval $1/$2: done already"; return 0; }
    serve "$1" "$2"
    mkdir -p "$OUT/eval"
    log "eval $1/$2: $EVAL_ROWS rows x $SAMPLES, unaided, $CONTRACT"
    record "eval-$1-$2" "${EXEC[@]}" bash -c "python abc-halo/baseline-sample/rollouts/rollouts.py \
        --rows '$OUT/data/reach10.jsonl' --samples $SAMPLES --model '$SERVED' --contract-model '$HUB' \
        --observation image --training-config $CONTRACT --processes $PROCS --concurrency $CONC \
        --keep-trajectories 100 --request-timeout 600 --out '$res' > '$res.log' 2>&1"
    log "eval $1/$2: $(tail -1 "$res.log")"
}

judged() {  # judged KEY [base|tuned]: the manifest's eval command for this model (host side serves it)
    model_spec "$1"
    local adapter=()
    [ "${2:-base}" = tuned ] && adapter=(--adapter "$(last_ckpt "$1")")
    stop_server
    mkdir -p "$S/templates" && cp "$TEMPLATE" "$S/templates/"
    log "judged $1/${2:-base}"
    record "judged-$1-${2:-base}" env HALO_SCRATCH="$S" HF_HOME="$S/hf" ABC_DOCKER="sudo -E docker" \
        "$HOME/.local/bin/uv" run --no-project --python 3.12 python abc-halo/run.py judged-eval --model "$HUB" --revision "$REV" "${adapter[@]}" --seed 1 \
        --server-mem "$MEM" \
        ${JUDGED_ARGS:-} > "$OUT/judged-$1-${2:-base}.log" 2>&1
    log "judged $1/${2:-base}: $(grep '^result' "$OUT/judged-$1-${2:-base}.log" | tail -1)"
}

case "${1:?usage: run.sh fetch|prep|sft|stress|merge|eval|judged ...}" in
fetch) shift; for k in "$@"; do fetch "$k"; done ;;
prep) prep ;;
sft) prep; train "$2" sft "$OUT/split/dataset" "${3:-40}" ;;
stress) prep; train "$2" "$STRESS" "$OUT/$STRESS/dataset" "${3:-6}" gradient_accumulation_steps=1 \
    "max_length=${MAXLEN:-24576}" ;;
merge) merge "$2" ;;
eval) evaluate "$2" "$3" ;;
judged) judged "$2" "${3:-base}" ;;
stop) stop_server ;;
*) echo "unknown step $1"; exit 2 ;;
esac
