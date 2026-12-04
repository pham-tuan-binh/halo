#!/usr/bin/env bash
# Warm-start study (Q7/Q8): LoRA SFT on teacher rows, then closed-loop evals of the base model and of every saved
# adapter on one H100 (warm.sky.yaml: container abc-halo, Halo's vLLM image on the same GPU). From the checkout root:
#
#   bash abc-halo/baseline-sample/warmstart/run.sh prep            # rows -> by-episode split (train/test DatasetDict)
#   bash abc-halo/baseline-sample/warmstart/run.sh data            # eval rows (grpo-pilot's), touch/grasp_lift rows, reset rows
#   bash abc-halo/baseline-sample/warmstart/run.sh train           # Halo SFT, an adapter every third of an epoch
#   bash abc-halo/baseline-sample/warmstart/run.sh model step363 main aided   # serve one model, run suites on it
#   bash abc-halo/baseline-sample/warmstart/run.sh all             # prep, data, train, base + every adapter on main
#
# Models: base, or stepN (checkpoint-N merged into the base). Suites (rows x samples, profile, contract):
#   main    grpo-pilot's fixed eval rows (eval split, generator seed 1602, 100 rows, mild), 8 samples, unaided
#   aided   the same rows, 4 samples, --sdk-profile minimal_v2
#   strong  the same rows, 4 samples, unaided, --perturbation strong
#   rungs2  touch/grasp_lift eval rows (generator seed 1603, 32 rows, mild), 8 samples, unaided
#   resets  resets/rows/study.jsonl near_object (3 bins), stable_grasp and near_goal 2-8 cm, 8 samples, unaided,
#           the resets study's contract (signal-v2-frozen.yaml)
#   probe   first-turn readings: own image vs another scene's image (probe.py)
#
# Environment: OUT (<scratch>/abc-runs/warmstart), ROWS (row files to mix; default the teacher's), CONFIG
# (configs/sft-warmstart-qwen3.5-9b.yaml), PROCS/CONC (rollout processes and episodes per process).
# Every step appends one line to $OUT/record.jsonl (command, commit, start, seconds, exit code).
set -euo pipefail
ROOT="$(pwd)"
[ -f "$ROOT/abc-halo/run.py" ] || { echo "run from the checkout root"; exit 2; }
S="$(bash abc-halo/infra/sky/scratch.sh)"
OUT="${OUT:-$S/abc-runs/warmstart}"
HERE=abc-halo/baseline-sample/warmstart
CONFIG="${CONFIG:-abc-halo/configs/sft-warmstart-qwen3.5-9b.yaml}"
TEACHER="$S/teacher-v2"
ROWS="${ROWS:-$TEACHER/sft/train.jsonl}"
MODEL=Qwen/Qwen3.5-9B
REVISION=c202236235762e1c871ad0ccb60c8ee5ba337b9a
PILOT_CONTRACT=abc-halo/configs/grpo-pilot-9b-reach.yaml
RESET_CONTRACT=abc-halo/baseline-sample/signal/configs/signal-v2-frozen.yaml
PROCS="${PROCS:-8}" CONC="${CONC:-5}"
mkdir -p "$OUT"
EXEC=(sudo docker exec -w /workspace -e ABC_RL_PROFILE=render_lite abc-halo)
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }

record() {  # record STEP CMD...: run a command and append its record
    local step="$1" t0 rc=0
    shift
    t0=$(date +%s)
    "$@" || rc=$?
    python3 -c 'import json,sys; print(json.dumps(dict(zip(["step","commit","start","seconds","rc","cmd"],
        [sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6:]]))))' \
        "$step" "$(git rev-parse HEAD 2>/dev/null || echo none)" "$t0" "$(( $(date +%s) - t0 ))" "$rc" "$@" \
        >> "$OUT/record.jsonl"
    return "$rc"
}

prep() {
    [ -f "$OUT/split/split.json" ] && { log "prep: done already"; return 0; }
    if [ ! -f "$TEACHER/sft/train.jsonl" ]; then
        log "prep: copy teacher rows to $TEACHER"
        mkdir -p "$TEACHER" && cp -r "$HOME/teacher-v2/." "$TEACHER/"
        python3 abc-halo/infra/sft/relocate_rows.py "$TEACHER/sft/train.jsonl" "$TEACHER/sft"
    fi
    # shellcheck disable=SC2086  # ROWS is a list of files
    record prep "${EXEC[@]}" python "$HERE/split_rows.py" --rows $ROWS --out "$OUT/split" --seed 0 --val-frac 0.05
}

data() {
    local d="$OUT/data"
    if [ ! -s "$d/eval/eval.jsonl" ]; then
        # grpo-pilot's fixed eval rows: the same command and generator seed (run.sh in experiments/grpo-pilot).
        record data-eval "${EXEC[@]}" python abc-halo/scripts/make_dataset.py --out "$d/eval" --splits eval \
            --generator-seed 1602 --eval-rows 100 --rung-mix reach_above=0.5,reach=0.5 \
            --eval-perturbation mild --eval-sdk-profile minimal_v2_unaided --screen
    fi
    if [ ! -s "$d/rungs2/eval.jsonl" ]; then
        record data-rungs2 "${EXEC[@]}" python abc-halo/scripts/make_dataset.py --out "$d/rungs2" --splits eval \
            --generator-seed 1603 --eval-rows 32 --rung-mix touch=0.5,grasp_lift=0.5 \
            --eval-perturbation mild --eval-sdk-profile minimal_v2_unaided --screen
    fi
    # The data directory belongs to the container's root user.
    python3 - abc-halo/baseline-sample/resets/rows/study.jsonl <<'EOF' | sudo tee "$d/resets.jsonl" > /dev/null
import json, sys
keep = {"near_object:1-5cm", "near_object:5-10cm", "near_object:10-25cm", "stable_grasp:carry", "near_goal:2-8cm"}
for r in map(json.loads, open(sys.argv[1])):
    if r.get("reset_bin") in keep:
        print(json.dumps(r))
EOF
    wc -l "$d/eval/eval.jsonl" "$d/rungs2/eval.jsonl" "$d/resets.jsonl"
    sha256sum "$d/eval/eval.jsonl" "$d/rungs2/eval.jsonl" "$d/resets.jsonl" | sudo tee "$d/sha256.txt"
}

train() {
    local dir="$OUT/train" cfg="$OUT/train.yaml"
    [ -f "$dir/done" ] && { log "train: done already"; return 0; }
    mkdir -p "$dir"
    python3 - "$CONFIG" "$cfg" "$OUT/split/dataset" <<'EOF'
import re, sys
src, dst, data = sys.argv[1:]
text, n = re.subn(r"^dataset:\n(- .*\n)+", f"dataset:\n- {data}\n", open(src).read(), flags=re.M)
assert n == 1, "config has no dataset list"
open(dst, "w").write(text)
EOF
    stop_server
    log "train: $cfg -> $dir"
    record train "${EXEC[@]}" bash -c "python scripts/training/sft.py '$cfg' --output_dir='$dir' --report_to=none \
        ${TRAIN_ARGS:-} > '$dir.log' 2>&1"
    touch "$dir/done"
    log "train: done"
}

stop_server() { sudo docker compose -f docker-compose.vllm.yml down vllm-server >/dev/null 2>&1 || true; }

serve() {  # serve NAME; sets SERVED
    local name="$1"
    if [ "$name" = base ]; then
        SERVED="$MODEL"
    else
        local step="${name#step}" merged="$OUT/merged/$name"
        SERVED="$merged"
        if [ ! -f "$merged/config.json" ]; then
            stop_server
            log "merge checkpoint-$step"
            record "merge-$name" "${EXEC[@]}" python scripts/after_training/merge_peft_adapters.py --streaming \
                --adapter_dir "$OUT/train/checkpoint-$step" --output_dir "$merged" --base_revision "$REVISION"
            "${EXEC[@]}" python -c "import sys; from transformers import AutoProcessor; \
AutoProcessor.from_pretrained('$MODEL', revision='$REVISION').save_pretrained(sys.argv[1])" "$merged"
        fi
    fi
    if curl -sf localhost:8000/v1/models 2>/dev/null | grep -q "\"id\":\"$SERVED\""; then return 0; fi
    local rev=""
    [ "$name" = base ] && rev="$REVISION"
    record "serve-$name" env REVISION="$rev" GPU=0 TEMPLATE=qwen3.5-native.jinja IMAGES=4 \
        bash abc-halo/infra/sky/serve_halo.sh "$SERVED"
}

rollouts() {  # rollouts NAME SUITE ROWS SAMPLES CONTRACT [extra rollouts.py flags]
    local name="$1" suite="$2" rows="$3" samples="$4" contract="$5" res="$OUT/eval/$1/$2"
    shift 5
    grep -q run_done "$res.log" 2>/dev/null && { log "$name/$suite: done already"; return 0; }
    mkdir -p "$OUT/eval/$name"
    log "$name/$suite: $(wc -l < "$rows") rows x $samples"
    record "eval-$name-$suite" "${EXEC[@]}" bash -c "python abc-halo/baseline-sample/rollouts/rollouts.py \
        --rows '$rows' --samples $samples --model '$SERVED' --contract-model $MODEL --observation image \
        --training-config $contract --processes $PROCS --concurrency $CONC --keep-trajectories 100 \
        --request-timeout 600 --out '$res' $* > '$res.log' 2>&1"
    log "$name/$suite: $(tail -1 "$res.log")"
}

suite() {  # suite NAME SUITE (the model is served)
    local d="$OUT/data"
    case "$2" in
    main) rollouts "$1" main "$d/eval/eval.jsonl" 8 "$PILOT_CONTRACT" ;;
    aided) rollouts "$1" aided "$d/eval/eval.jsonl" 4 "$PILOT_CONTRACT" --sdk-profile minimal_v2 ;;
    strong) rollouts "$1" strong "$d/eval/eval.jsonl" 4 "$PILOT_CONTRACT" --perturbation strong ;;
    rungs2) rollouts "$1" rungs2 "$d/rungs2/eval.jsonl" 8 "$PILOT_CONTRACT" ;;
    resets) rollouts "$1" resets "$d/resets.jsonl" 8 "$RESET_CONTRACT" --sdk-profile minimal_v2_unaided ;;
    probe)
        local res="$OUT/eval/$1/probe"
        [ -f "$res/probe.json" ] && { log "$1/probe: done already"; return 0; }
        record "probe-$1" "${EXEC[@]}" bash -c "python $HERE/probe.py --rows '$d/eval/eval.jsonl' \
            --model '$SERVED' --contract $PILOT_CONTRACT --contract-model $MODEL --out '$res' > '$res.log' 2>&1"
        log "$1/probe: $(tail -1 "$res.log")"
        ;;
    *) echo "unknown suite $2"; exit 2 ;;
    esac
}

model() {  # model NAME SUITE...
    local name="$1"
    shift
    serve "$name"
    for s in "$@"; do suite "$name" "$s"; done
}

case "${1:?usage: run.sh prep|data|train|model NAME SUITE...|all}" in
prep) prep ;;
data) data ;;
train) train ;;
model) shift; model "$@" ;;
stop) stop_server ;;
all)
    prep
    data
    train
    model base main aided
    for c in "$OUT/train"/checkpoint-*; do model "step${c##*-}" main; done
    ;;
*) echo "unknown step $1"; exit 2 ;;
esac
