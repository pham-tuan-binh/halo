#!/usr/bin/env bash
# Close-range reading probe on one H100 (percept.sky.yaml: container abc-halo, Halo's vLLM image on the GPU). From the
# checkout root:
#
#   bash abc-halo/baseline-sample/percept/run.sh states      # probe states + renders (CPU, the simulator)
#   bash abc-halo/baseline-sample/percept/run.sh requests    # every variant as chat messages
#   bash abc-halo/baseline-sample/percept/run.sh serve       # base + every adapter in $ADAPTERS as LoRA modules
#   bash abc-halo/baseline-sample/percept/run.sh ask         # replies of every served model (resumable)
#   bash abc-halo/baseline-sample/percept/run.sh score       # tables (CPU)
#   bash abc-halo/baseline-sample/percept/run.sh probe       # all of the above in order
#   bash abc-halo/baseline-sample/percept/run.sh gen-sub     # teacher-v3's draw with subtraction checks, rows
#   bash abc-halo/baseline-sample/percept/run.sh gen-ctl     # the same draw as it was (determinism control)
#   bash abc-halo/baseline-sample/percept/run.sh subtrain    # arm (b)'s recipe and eval on the gen-sub rows
#
# Environment: OUT (<scratch>/abc-runs/percept), SCENES (64), PER_SCENE (12), W (simulator processes, 22),
# ADAPTERS (name=dir under ~/adapters, space separated; default the two warm starts on the VM), MODELS_ASK (names to
# ask; default base and every adapter), VARIANTS (restrict ask to these). Every step appends one line to
# $OUT/record.jsonl (step, commit, start, seconds, exit code).
set -euo pipefail
ROOT="$(pwd)"
[ -f "$ROOT/abc-halo/run.py" ] || { echo "run from the checkout root"; exit 2; }
S="$(bash abc-halo/infra/sky/scratch.sh)"
OUT="${OUT:-$S/abc-runs/percept}"
HERE=abc-halo/baseline-sample/percept
CONTRACT=abc-halo/configs/grpo-pilot-9b-reach.yaml
MODEL=Qwen/Qwen3.5-9B
REVISION=c202236235762e1c871ad0ccb60c8ee5ba337b9a
ADAPTERS="${ADAPTERS:-a=vm-726 b=v3true-726}"
mkdir -p "$OUT"
EXEC=(sudo docker exec -w /workspace -e ABC_RL_PROFILE=render_lite abc-halo)
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
record() {  # record NAME CMD...: run, then append the step's record
    local name="$1" t0 rc=0
    shift
    t0=$(date +%s)
    "$@" || rc=$?
    printf '{"step":"%s","commit":"%s","start":%s,"seconds":%s,"exit":%s}\n' "$name" \
        "$(git rev-parse --short HEAD 2>/dev/null || echo none)" "$t0" "$(( $(date +%s) - t0 ))" "$rc" >> "$OUT/record.jsonl"
    return $rc
}

states() {
    record states "${EXEC[@]}" bash -c "python $HERE/states.py --out '$OUT/states' --scenes ${SCENES:-64} \
        --per-scene ${PER_SCENE:-12} --workers ${W:-22} --exclude $HERE/used_pairs.json > '$OUT/states.log' 2>&1"
    log "states: $(tail -1 "$OUT/states.log") $(grep -c 'err=None' "$OUT/states.log") scenes ok"
}

requests() {
    record requests "${EXEC[@]}" bash -c "python $HERE/build_requests.py --states '$OUT/states' --contract $CONTRACT \
        > '$OUT/requests.log' 2>&1"
    log "requests: $(tail -1 "$OUT/requests.log")"
}

serve() {
    local lora="" pair
    mkdir -p "$S/adapters"
    for pair in $ADAPTERS; do
        [ -d "$S/adapters/${pair#*=}" ] || cp -r "$HOME/adapters/${pair#*=}" "$S/adapters/"
        lora="$lora ${pair%%=*}=$S/adapters/${pair#*=}"
    done
    record serve env REVISION="$REVISION" GPU=0 TEMPLATE=qwen3.5-native.jinja IMAGES=6 MAX_LEN=32768 \
        LORA="${lora# }" VLLM_ARGS="--max-loras 4 --enable-prefix-caching" \
        bash abc-halo/infra/sky/serve_halo.sh "$MODEL"
}

ask() {
    local models="base=$MODEL" pair
    for pair in $ADAPTERS; do models="$models ${pair%%=*}=${pair%%=*}"; done
    [ -n "${MODELS_ASK:-}" ] && models="$MODELS_ASK"
    record ask "${EXEC[@]}" bash -c "python $HERE/ask.py --requests '$OUT/states/requests.jsonl' --models $models \
        --contract $CONTRACT --out '$OUT/replies.jsonl' ${VARIANTS:+--variants $VARIANTS} > '$OUT/ask.log' 2>&1"
    log "ask: $(tail -1 "$OUT/ask.log")"
}

score() {
    record score "${EXEC[@]}" bash -c "python $HERE/score.py --replies '$OUT/replies.jsonl' --states '$OUT/states' \
        --out '$OUT/probe.json' > '$OUT/score.log' 2>&1"
    log "score: $(tail -1 "$OUT/score.log")"
}

gen() {  # gen sub|ctl: teacher-v3's draw regenerated with subtraction checks (sub) or as it was (ctl); rows for sub
    local which="$1" T=abc-halo/scripts/make_teacher_dataset.py
    local frozen=abc-halo/baseline-sample/signal/configs/signal-v2-frozen.yaml d="$S/abc-runs/v3$1"
    local args="--episodes 1600 --generator-seed 0 --interface minimal_v2 --unaided-share 0.5 --noised-share 0.25 --max-turns 7"
    [ "$which" = sub ] && args="$args --explicit-check-readings"
    record "gen-$which" "${EXEC[@]}" bash -c "python $T generate --out '$d' --workers ${GW:-12} $args > '$OUT/gen-$which.log' 2>&1"
    log "gen-$which: $(tail -1 "$OUT/gen-$which.log")"
    [ "$which" = sub ] || return 0
    record "rows-$which" "${EXEC[@]}" bash -c "python $T report --out '$d' > '$d/report.md'
        python $T check --out '$d' --causal-sample 30 --workers ${GW:-12} > '$OUT/check-$which.log' 2>&1
        python $T rows --out '$d' --grpo-config $frozen > '$OUT/rows-$which.log' 2>&1"
    log "rows-$which: $(grep '^check' "$OUT/check-$which.log") | $(tail -1 "$OUT/rows-$which.log")"
}

subtrain() {  # arm (b)'s recipe on the subtraction rows: true-reading rows, split by episode, 728 steps, main suite
    local sub="$S/abc-runs/percept-sub" W=abc-halo/baseline-sample/warmstart
    mkdir -p "$sub"
    until grep -q "rows-sub:" "$OUT/run.log" 2>/dev/null; do sleep 60; done  # gen-sub runs as a CPU job beside this one
    if [ ! -f "$sub/split/split.json" ]; then
        record select python3 "$W/select_rows.py" --out "$sub/rows.jsonl" --seed 0 \
            --rows "$S/abc-runs/v3sub/sft/train.jsonl" --where reading_source=true
        record split "${EXEC[@]}" python "$W/split_rows.py" --rows "$sub/rows.jsonl" --out "$sub/split" --seed 0 --val-frac 0.05
    fi
    OUT="$sub" TRAIN_ARGS="--max_steps=728" bash "$W/run.sh" data
    OUT="$sub" TRAIN_ARGS="--max_steps=728" bash "$W/run.sh" train
    OUT="$sub" bash "$W/run.sh" model step726 main probe
    log "subtrain: $(tail -1 "$sub/eval/step726/main.log")"
}

for step in "$@"; do
    case "$step" in
    states | requests | serve | ask | score | subtrain) "$step" ;;
    gen-sub | gen-ctl) gen "${step#gen-}" ;;
    probe) states; requests; serve; ask; score ;;
    *) echo "unknown step $step"; exit 2 ;;
    esac
done
