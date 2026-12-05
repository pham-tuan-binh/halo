#!/usr/bin/env bash
# Warm-start study (Q7/Q8): LoRA SFT on teacher rows, then closed-loop evals of the base model and of every saved
# adapter on one H100 (warm.sky.yaml: container abc-halo, Halo's vLLM image on the same GPU). From the checkout root:
#
#   bash abc-halo/baseline-sample/warmstart/run.sh prep            # rows -> by-episode split (train/test DatasetDict)
#   bash abc-halo/baseline-sample/warmstart/run.sh data            # eval rows (grpo-pilot's), touch/grasp_lift rows, reset rows
#   bash abc-halo/baseline-sample/warmstart/run.sh train           # Halo SFT, an adapter every third of an epoch
#   bash abc-halo/baseline-sample/warmstart/run.sh model step363 main aided   # serve one model, run suites on it
#   bash abc-halo/baseline-sample/warmstart/run.sh merge step121 step242      # merge adapters ahead of serving
#   bash abc-halo/baseline-sample/warmstart/run.sh all             # prep, data, train, base + every adapter on main
#   bash abc-halo/baseline-sample/warmstart/run.sh study           # what this study ran, in its order (see the case)
#   OUT=<scratch>/abc-runs/warmstart-mix CONFIG=abc-halo/configs/sft-warmstart-mix-qwen3.5-9b.yaml NGPU=4 \
#     MIX=1 bash abc-halo/baseline-sample/warmstart/run.sh study-mix      # teacher-v2 + traj-v1 grasp prefixes (4 GPUs)
#
# Models: base, or stepN (checkpoint-N merged into the base). Suites (rows x samples, profile, contract):
#   main    grpo-pilot's fixed eval rows (eval split, generator seed 1602, 100 rows, mild), 8 samples, unaided
#   aided   the same rows, 4 samples, --sdk-profile minimal_v2
#   strong  the same rows, 4 samples, unaided, --perturbation strong
#   rungs2  touch/grasp_lift eval rows (generator seed 1603, 32 rows, mild), 8 samples, unaided
#   resets  resets/rows/study.jsonl near_object (3 bins), stable_grasp and near_goal 2-8 cm, 8 samples, unaided,
#           the resets study's contract (signal-v2-frozen.yaml)
#   probe   first-turn readings: own image vs another scene's image (probe.py)
#   full    the five core catalogue tasks (eval split, generator seed 1604, 10 rows each, mild), 8 samples,
#           unaided, signal-v2-frozen.yaml (the contract the traj-v1 rows were built with)
#   (ARM=true|trueperc|mixed|e|c3sub: the teacher-v3 ablation, arm (e) and (b')'s rows under contract v3;
#    CONTRACT_SET=c3 evaluates under signal-v3.yaml, results in <suite>-c3; prep selects that arm's rows into $OUT/rows.jsonl;
#    TRAJ_NAME=traj-v2 adds that recorded-trajectory set, copied from ~/traj-v2, with its own validation split)
#   resets3 resets/rows/study.jsonl near_goal (3 bins), near_object (3 bins), stable_grasp, 8 samples, unaided
#
# Environment: OUT (<scratch>/abc-runs/warmstart), ROWS (row files to mix, each optionally =<val file>; default the
# teacher's), MIX=1 (ROWS = teacher-v2 + traj-v1 with its val, phases probe/approach/check only), CONFIG
# (configs/sft-warmstart-qwen3.5-9b.yaml), NGPU (GPUs: torchrun for training with the same effective batch of 8 rows,
# one vLLM server with data parallelism for evals), PROCS/CONC (rollout processes and episodes per process).
# Every step appends one line to $OUT/record.jsonl (command, commit, start, seconds, exit code).
set -euo pipefail
ROOT="$(pwd)"
[ -f "$ROOT/abc-halo/run.py" ] || { echo "run from the checkout root"; exit 2; }
S="$(bash abc-halo/infra/sky/scratch.sh)"
OUT="${OUT:-$S/abc-runs/warmstart}"
HERE=abc-halo/baseline-sample/warmstart
CONFIG="${CONFIG:-abc-halo/configs/sft-warmstart-qwen3.5-9b.yaml}"
TEACHER="$S/teacher-v2"
KEEP_PHASES=""
if [ "${MIX:-0}" = 1 ]; then
    TRAJ_NAME=traj-v1
    KEEP_PHASES="probe,approach,check"   # carry / hand-over / place cells replay expert key poses: left out
fi
TRAJ="$S/${TRAJ_NAME:-traj-v1}"
if [ "${MIX:-0}" = 1 ]; then
    ROWS="$TEACHER/sft/train.jsonl $TRAJ/train.jsonl=$TRAJ/val.jsonl"
fi
TEACHER3="$S/teacher-v3"
TEACHER4="$S/teacher-v4"
if [ -n "${ARM:-}" ]; then
    ROWS="$OUT/rows.jsonl"
    # TRAJ_NAME=traj-v2 adds a recorded-trajectory set (all of it, its own val split) to the arm's rows
    [ -n "${TRAJ_NAME:-}" ] && ROWS="$ROWS $TRAJ/train.jsonl=$TRAJ/val.jsonl"
fi
ROWS="${ROWS:-$TEACHER/sft/train.jsonl}"
NGPU="${NGPU:-1}"
MODEL=Qwen/Qwen3.5-9B
REVISION=c202236235762e1c871ad0ccb60c8ee5ba337b9a
PILOT_CONTRACT=abc-halo/configs/grpo-pilot-9b-reach.yaml
RESET_CONTRACT=abc-halo/baseline-sample/signal/configs/signal-v2-frozen.yaml
IMAGES="${IMAGES:-4}"
TAG=""
if [ "${CONTRACT_SET:-v2}" = c3 ]; then
    # Rollout contract v3: every image kept in history, no turn count in any model-facing text, the same silent
    # 7-turn cap and 15k-token episodes. Results go to <suite>-c3 so v2 and c3 runs of one model sit side by side.
    PILOT_CONTRACT=abc-halo/baseline-sample/signal/configs/signal-v3.yaml
    RESET_CONTRACT=$PILOT_CONTRACT
    IMAGES=24
    TAG=-c3
fi
TEACHER3SUB="$S/teacher-v3sub-c3"
V5MIX="$S/gemma-warm"   # smoke27's teacher-v5 c3 mix (experiments/gemma-warm/build.sh), from its data bucket
PROCS="${PROCS:-8}" CONC="${CONC:-6}"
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
    if [ -n "${TRAJ_NAME:-}" ] && [ ! -f "$TRAJ/train.jsonl" ]; then
        log "prep: copy $TRAJ_NAME rows to $TRAJ"
        mkdir -p "$TRAJ" && cp -r "$HOME/$TRAJ_NAME/." "$TRAJ/"
        for f in train val; do python3 abc-halo/infra/sft/relocate_rows.py "$TRAJ/$f.jsonl" "$TRAJ"; done
    fi
    if [ -n "${ARM:-}" ]; then
        if [ ! -f "$TEACHER3/train.jsonl" ]; then
            log "prep: copy teacher-v3 rows to $TEACHER3"
            mkdir -p "$TEACHER3" && cp -r "$HOME/teacher-v3/." "$TEACHER3/"
            for f in train perception; do python3 abc-halo/infra/sft/relocate_rows.py "$TEACHER3/$f.jsonl" "$TEACHER3"; done
        fi
        if [ "$ARM" = c3sub ] && [ ! -f "$TEACHER3SUB/train.jsonl" ]; then
            log "prep: copy teacher-v3sub c3 rows to $TEACHER3SUB"
            mkdir -p "$TEACHER3SUB" && cp -r "$HOME/teacher-v3sub-c3/." "$TEACHER3SUB/"
            python3 abc-halo/infra/sft/relocate_rows.py "$TEACHER3SUB/train.jsonl" "$TEACHER3SUB"
        fi
        if [ "$ARM" = v5mix ] && [ ! -f "$V5MIX/train.jsonl" ]; then
            log "prep: copy the teacher-v5 mix from gs://${V5MIX_BUCKET:-abc-gwarm-data-c3-0}"
            gcloud storage rsync -r "gs://${V5MIX_BUCKET:-abc-gwarm-data-c3-0}" "$V5MIX" > "$OUT/gcs.log" 2>&1
            python3 abc-halo/infra/sft/relocate_rows.py "$V5MIX/train.jsonl" "$V5MIX"
        fi
        if [ "$ARM" = e ] && [ ! -f "$TEACHER4/train.jsonl" ]; then
            log "prep: copy teacher-v4 rows to $TEACHER4"
            mkdir -p "$TEACHER4" && cp -r "$HOME/teacher-v4/." "$TEACHER4/"
            python3 abc-halo/infra/sft/relocate_rows.py "$TEACHER4/train.jsonl" "$TEACHER4"
        fi
        # The ablation arms (all teacher-v3, true readings unless noted; held out by episode below).
        local sel=(--rows "$TEACHER3/train.jsonl")
        case "$ARM" in
        true) sel+=(--where reading_source=true) ;;
        trueperc) sel+=(--where reading_source=true --rows "$TEACHER3/perception.jsonl" --sample 3616) ;;
        mixed) ;;
        v5mix)  # the same rows smoke27's Gemma warm start trains on (its selection, seed 0); same split below
            sel=(--rows "$V5MIX/train.jsonl") ;;
        c3sub)  # percept's (b') draw (subtraction check turns), rendered under contract v3: one row per episode
            sel=(--rows "$TEACHER3SUB/train.jsonl" --where reading_source=true) ;;
        e)  # teacher-v4 round 1 without its redacted rows (Halo's image SFT would train "(…)" as output);
            # teacher-v3 true episodes without check/low turns (they state a directly read offset);
            # perception without the offset question: every target and gripper question + 700 of the rest
            sel=(--rows "$TEACHER4/train.jsonl" --where redacted=false
                 --rows "$TEACHER3/train.jsonl" --where reading_source=true --where row_kind=episode
                 --where-not phase=check,low
                 --rows "$TEACHER3/perception.jsonl" --where question=target,grippers
                 --rows "$TEACHER3/perception.jsonl" --where-not question=offset,target,grippers --sample 700) ;;
        *) echo "unknown ARM $ARM"; exit 2 ;;
        esac
        record select python3 "$HERE/select_rows.py" --out "$OUT/rows.jsonl" --seed 0 "${sel[@]}"
    fi
    # shellcheck disable=SC2086  # ROWS is a list of files
    record prep "${EXEC[@]}" python "$HERE/split_rows.py" --rows $ROWS --out "$OUT/split" --seed 0 --val-frac 0.05 \
        ${KEEP_PHASES:+--keep-phases $KEEP_PHASES} ${SPLIT_ARGS:-}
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
    if [ ! -s "$d/full/eval.jsonl" ]; then
        record data-full "${EXEC[@]}" python abc-halo/scripts/make_dataset.py --out "$d/full-all" --splits eval \
            --generator-seed 1604 --eval-rows 60 --rung-mix full=1.0 \
            --eval-perturbation mild --eval-sdk-profile minimal_v2_unaided --screen
        # The five families traj-v1 covers; the first 10 rows of each.
        python3 - "$d/full-all/eval.jsonl" <<'EOF' | sudo tee "$d/full.jsonl" > /dev/null
import json, sys
tasks = ("handover", "bottle_placement", "bottle_throw", "grab_from_clutter", "put_relative")
rows = [r for r in map(json.loads, open(sys.argv[1])) if r["task"] in tasks]
for t in tasks:
    for r in [r for r in rows if r["task"] == t][:10]:
        print(json.dumps(r))
EOF
        sudo mkdir -p "$d/full" && sudo mv "$d/full.jsonl" "$d/full/eval.jsonl"
    fi
    python3 - abc-halo/baseline-sample/resets/rows/study.jsonl <<'EOF' | sudo tee "$d/resets3.jsonl" > /dev/null
import json, sys
for r in map(json.loads, open(sys.argv[1])):
    if r.get("reset_type") in ("near_goal", "near_object", "stable_grasp"):
        print(json.dumps(r))
EOF
    # The data directory belongs to the container's root user.
    python3 - abc-halo/baseline-sample/resets/rows/study.jsonl <<'EOF' | sudo tee "$d/resets.jsonl" > /dev/null
import json, sys
keep = {"near_object:1-5cm", "near_object:5-10cm", "near_object:10-25cm", "stable_grasp:carry", "near_goal:2-8cm"}
for r in map(json.loads, open(sys.argv[1])):
    if r.get("reset_bin") in keep:
        print(json.dumps(r))
EOF
    wc -l "$d/eval/eval.jsonl" "$d/rungs2/eval.jsonl" "$d/full/eval.jsonl" "$d/resets.jsonl" "$d/resets3.jsonl"
    sha256sum "$d/eval/eval.jsonl" "$d/rungs2/eval.jsonl" "$d/full/eval.jsonl" "$d/resets.jsonl" "$d/resets3.jsonl" \
        | sudo tee "$d/sha256.txt"
}

train() {
    local dir="$OUT/train" cfg="$OUT/train.yaml"
    [ -f "$dir/done" ] && { log "train: done already"; return 0; }
    if sudo docker exec abc-halo pgrep -f "[s]cripts/training/sft.py" >/dev/null; then
        log "train: a trainer is running; waiting for $dir/done"
        until [ -f "$dir/done" ]; do sleep 60; done
        return 0
    fi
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
    local launcher="python" extra=""
    if [ "$NGPU" -gt 1 ]; then
        launcher="torchrun --nproc_per_node=$NGPU"
        extra="--gradient_accumulation_steps=$(( 8 / NGPU ))"   # the configs' 8 rows per step on one GPU
    fi
    nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -l 20 > "$OUT/train-gpu-mem.csv" 2>/dev/null &
    local smi=$!
    record train "${EXEC[@]}" bash -c "$launcher scripts/training/sft.py '$cfg' --output_dir='$dir' --report_to=none \
        $extra ${TRAIN_ARGS:-} > '$dir.log' 2>&1"
    kill "$smi" 2>/dev/null || true
    touch "$dir/done"
    log "train: done"
}

stop_server() { sudo HALO_SCRATCH="$S" docker compose -f docker-compose.vllm.yml down vllm-server >/dev/null 2>&1 || true; }

merge() {  # merge stepN: checkpoint-N merged into the base (CPU, streaming), with the processor beside it
    local name="$1" step="${1#step}" merged="$OUT/merged/$1"
    [ -f "$merged/config.json" ] && return 0
    log "merge checkpoint-$step"
    record "merge-$name" "${EXEC[@]}" python scripts/after_training/merge_peft_adapters.py --streaming \
        --adapter_dir "$OUT/train/checkpoint-$step" --output_dir "$merged" --base_revision "$REVISION"
    "${EXEC[@]}" python -c "import sys; from transformers import AutoProcessor; \
AutoProcessor.from_pretrained('$MODEL', revision='$REVISION').save_pretrained(sys.argv[1])" "$merged"
}

serve() {  # serve NAME; sets SERVED
    local name="$1"
    if [ "$name" = base ]; then
        SERVED="$MODEL"
    else
        merge "$name"
        SERVED="$OUT/merged/$name"
    fi
    if curl -sf localhost:8000/v1/models 2>/dev/null | grep -q "\"id\":\"$SERVED\""; then return 0; fi
    local rev=""
    [ "$name" = base ] && rev="$REVISION"
    if [ -n "${SIDE_MEM:-}" ] || [ "$NGPU" -gt 1 ]; then
        record "serve-$name" serve_own "$SERVED" "$rev"
    else
        record "serve-$name" env REVISION="$rev" GPU=0 TEMPLATE=qwen3.5-native.jinja IMAGES="$IMAGES" \
            bash abc-halo/infra/sky/serve_halo.sh "$SERVED"
    fi
}

serve_own() {  # serve_halo.sh's server with flags it does not pass: data parallelism over NGPU GPUs, or a share of
    # one GPU beside the trainer (SIDE_MEM=0.40). Qwen3.5's linear-attention layers take one Mamba cache block per
    # sequence: at 40 % of an H100 there are 616, below vLLM's default max_num_seqs (1024), so that is capped too.
    local model="$1" rev="$2"
    local extra="--chat-template /jinja-templates/qwen3/qwen3.5-native.jinja --max-model-len 32768 \
--limit-mm-per-prompt.image $IMAGES"
    local devices=0 mem="${SIDE_MEM:-0.85}"
    if [ -n "${SIDE_MEM:-}" ]; then
        extra="$extra --max-num-seqs ${SIDE_SEQS:-128}"
    else
        devices=$(seq -s, 0 $(( NGPU - 1 )))
        extra="$extra --data-parallel-size $NGPU"
    fi
    [ -n "$rev" ] && extra="$extra --revision $rev"
    stop_server
    HALO_SCRATCH="$S" HF_HOME="$S/hf" VLLM_MODEL="$model" VLLM_CUDA_DEVICES="$devices" VLLM_TOOL_CALLING_FLAGS= \
    VLLM_REASONING_PARSER=qwen3 VLLM_EXTRA_ARGS="$extra" VLLM_GPU_MEM="$mem" \
        sudo -E docker compose -f docker-compose.vllm.yml up -d vllm-server 2>&1 | tail -1
    local t0
    t0=$(date +%s)
    until curl -sf localhost:8000/health >/dev/null; do
        sleep 5
        if [ $(( $(date +%s) - t0 )) -gt 900 ] || ! sudo docker ps --format '{{.Status}}' | grep -q .; then
            echo "serve failed"; stop_server; return 1
        fi
    done
    echo "served model=$model devices=$devices mem=$mem after=$(( $(date +%s) - t0 ))s"
}

rollouts() {  # rollouts NAME SUITE ROWS SAMPLES CONTRACT [extra rollouts.py flags]
    local name="$1" suite="$2$TAG" rows="$3" samples="$4" contract="$5" res="$OUT/eval/$1/$2$TAG"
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
    resets3) rollouts "$1" resets3 "$d/resets3.jsonl" 8 "$RESET_CONTRACT" --sdk-profile minimal_v2_unaided ;;
    full) rollouts "$1" full "$d/full/eval.jsonl" 8 "$RESET_CONTRACT" ;;
    probe)
        local res="$OUT/eval/$1/probe$TAG"
        [ -f "$res/probe.json" ] && { log "$1/probe: done already"; return 0; }
        record "probe-$1" "${EXEC[@]}" bash -c "python $HERE/probe.py --rows '$d/eval/eval.jsonl' \
            --model '$SERVED' --contract $PILOT_CONTRACT --contract-model $MODEL --out '$res' > '$res.log' 2>&1"
        log "$1/probe: $(tail -1 "$res.log")"
        ;;
    *) echo "unknown suite $2"; exit 2 ;;
    esac
}

swap() {  # percept's check-turn image-swap probe (baseline-sample/percept) under this run's contract, for the
    # adapters in SWAP_ADAPTERS ("name=dir ...", each merged and served alone, as every eval here); the probe states
    # are percept's (states.py, 64 scenes x 12, seed 0, training pairs excluded), regenerated on CPU when missing
    local st="$OUT/swap$TAG" P=abc-halo/baseline-sample/percept pair name merged
    [ -f "$st/probe.json" ] && { log "swap: done already"; return 0; }
    mkdir -p "$st"
    if [ ! -s "$st/states/requests.jsonl" ]; then
        [ -d "$st/states/scenes" ] || record swap-states "${EXEC[@]}" bash -c "python $P/states.py --out '$st/states' \
            --scenes 64 --per-scene 12 --workers ${SW:-16} --exclude $P/used_pairs.json > '$st/states.log' 2>&1"
        record swap-requests "${EXEC[@]}" bash -c "python $P/build_requests.py --states '$st/states' \
            --contract $PILOT_CONTRACT > '$st/requests.log' 2>&1"
        log "swap: $(tail -1 "$st/requests.log")"
    fi
    [ "${SWAP_STATES_ONLY:-0}" = 1 ] && return 0
    for pair in ${SWAP_ADAPTERS:?set SWAP_ADAPTERS}; do
        name="${pair%%=*}"
        [ -s "$st/replies-$name.jsonl" ] && grep -q ask_done "$st/ask-$name.log" 2>/dev/null && continue
        merged="$OUT/merged/swap-$name"
        if [ ! -f "$merged/config.json" ]; then
            stop_server
            record "swap-merge-$name" "${EXEC[@]}" python scripts/after_training/merge_peft_adapters.py --streaming \
                --adapter_dir "${pair#*=}" --output_dir "$merged" --base_revision "$REVISION"
            "${EXEC[@]}" python -c "import sys; from transformers import AutoProcessor; \
AutoProcessor.from_pretrained('$MODEL', revision='$REVISION').save_pretrained(sys.argv[1])" "$merged"
        fi
        stop_server
        record "swap-serve-$name" env GPU=0 TEMPLATE=qwen3.5-native.jinja IMAGES="$IMAGES" \
            bash abc-halo/infra/sky/serve_halo.sh "$merged"
        record "swap-ask-$name" "${EXEC[@]}" bash -c "python $P/ask.py --requests '$st/states/requests.jsonl' \
            --models '$name=$merged' --contract $PILOT_CONTRACT --out '$st/replies-$name.jsonl' > '$st/ask-$name.log' 2>&1"
        stop_server
        sudo rm -rf "$merged"
    done
    cat "$st"/replies-*.jsonl > "$st/replies.jsonl"
    record swap-score "${EXEC[@]}" bash -c "python $P/score.py --replies '$st/replies.jsonl' --states '$st/states' \
        --out '$st/probe.json' > '$st/score.log' 2>&1"
    log "swap: $(tail -1 "$st/score.log")"
}

model() {  # model NAME SUITE...
    local name="$1"
    shift
    serve "$name"
    for s in "$@"; do suite "$name" "$s"; done
    # A merged 9B is ~18 GB and re-merges in about a minute: drop it so a long queue does not fill the disk.
    if [ "$name" != base ] && [ "${KEEP_MERGED:-0}" != 1 ]; then
        stop_server
        sudo rm -rf "$OUT/merged/$name"
    fi
}

mix_evals() {  # the last adapter on everything, every adapter on the reach rows, base on full tasks
    for c in "$OUT/train"/checkpoint-*; do merge "step${c##*-}"; done
    local last
    last=$(ls -d "$OUT/train"/checkpoint-* | sed 's/.*-//' | sort -n | tail -1)
    model "step$last" main full resets3 rungs2 probe
    for c in $(ls -d "$OUT/train"/checkpoint-* | sed 's/.*-//' | sort -n); do model "step$c" main; done
    model base full
}

case "${1:?usage: run.sh prep|data|train|model NAME SUITE...|all}" in
prep) prep ;;
data) data ;;
train) train ;;
model) shift; model "$@" ;;
merge) shift; for m in "$@"; do merge "$m"; done ;;
adopt)  # adopt DIR STEP [SUITE...]: an adapter trained elsewhere (e.g. ~/adapters/bprime-726) as $OUT/train/checkpoint-STEP,
    # then serve and evaluate it like the study's own adapters
    mkdir -p "$OUT/train"
    [ -d "$OUT/train/checkpoint-$3" ] || cp -r "$2" "$OUT/train/checkpoint-$3"
    data
    st="$3"
    shift 3
    model "step$st" "$@"
    ;;
curve)  # loss curves from the last checkpoint's trainer_state.json (the console log may be partial)
    last="$OUT/train/checkpoint-$(ls -d "$OUT/train"/checkpoint-* | sed 's/.*-//' | sort -n | tail -1)"
    python3 - "$last/trainer_state.json" <<'EOF2' | tee "$OUT/curve.json"
import json, sys
h = json.load(open(sys.argv[1]))["log_history"]
train = [(e["step"], round(float(e["loss"]), 4)) for e in h if "loss" in e]
evals = [(e["step"], round(float(e["eval_loss"]), 4), round(float(e["eval_mean_token_accuracy"]), 4)) for e in h if "eval_loss" in e]
every = json.load(open(sys.argv[1]))["save_steps"]
def mean(xs): return round(sum(xs) / len(xs), 4)
print(json.dumps({"train_loss_mean_per_save_interval": [(lo, mean([l for s, l in train if lo < s <= lo + every])) for lo in range(0, max(s for s, _ in train), every)],
                  "train_loss_first": train[:3], "eval": evals}, indent=1))
EOF2
    ;;
stop) stop_server ;;
swap) swap ;;
all)
    prep
    data
    train
    model base main aided
    for c in "$OUT/train"/checkpoint-*; do model "step${c##*-}" main; done
    ;;
study)  # the study's order after train: both epoch ends first, then base, then the other adapters, then extras
    prep
    data
    train
    for c in "$OUT/train"/checkpoint-*; do merge "step${c##*-}"; done
    model step726 main
    model step363 main
    model base main aided probe rungs2 strong
    for s in 121 242 484 605; do model "step$s" main; done
    model step726 aided probe
    model step363 aided probe
    ;;
study-mix)  # the mixed adapter (MIX=1): train, then mix-evals
    prep
    data
    train
    mix_evals
    ;;
arm)  # one teacher-v3 ablation arm (ARM=..., TRAIN_ARGS="--max_steps=728"): train, then the reach rows and the probe
    prep
    data
    train
    # shellcheck disable=SC2086  # EVAL_SUITES is a list of suites
    for st in ${EVAL_STEPS:-726}; do model "step$st" ${EVAL_SUITES:-main probe}; done   # 726 = arm (a)'s step726
    ;;
mix-evals)  # evals of adapters already in $OUT/train (e.g. copied from the training VM): data, then the suites
    data
    mix_evals
    ;;
*) echo "unknown step $1"; exit 2 ;;
esac
