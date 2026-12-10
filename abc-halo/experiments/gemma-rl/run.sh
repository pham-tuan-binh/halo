#!/usr/bin/env bash
# Image GRPO on Gemma-4-26B-A4B after SFT (agent gemma-grpo). On a 4x H100 VM from gemma-rl.sky.yaml (container abc-halo,
# Halo's vLLM image), from the checkout root:
#
#   bash abc-halo/experiments/gemma-rl/run.sh start              # START_CKPT's adapter merged into base Gemma -> $S/merged/$START
#   bash abc-halo/experiments/gemma-rl/run.sh rows               # candidate train rows (train split, unaided) + contamination check
#   bash abc-halo/experiments/gemma-rl/run.sh variance           # the start policy on the probe rows: groups with reward variance
#   bash abc-halo/experiments/gemma-rl/run.sh prep               # start and rows in parallel, then variance (one job)
#   bash abc-halo/experiments/gemma-rl/run.sh pipeline RUN       # start, rows, mix RUN (MIX_CELLS), train RUN: idempotent,
#                                                                # resumes from the bucket (as a managed job's run)
#   bash abc-halo/experiments/gemma-rl/run.sh mix NAME CELLS     # NAME's train rows: CELLS "task_glob=weight,..." (variance.py)
#   bash abc-halo/experiments/gemma-rl/run.sh eval NAME SUITE... # NAME start | RUN:stepN (adapter served as LoRA on the start)
#   bash abc-halo/experiments/gemma-rl/run.sh train RUN ROWS     # 2 trainers + the server on GPU 3; EVAL_STEPS evaluated on GPU 2
#   bash abc-halo/experiments/gemma-rl/run.sh final RUN STEP     # start vs RUN:stepSTEP: standard + deployment cap 20 suites, judged
#
# Environment: START (name, default w1-2678), START_CKPT (its SFT checkpoint dir, default the first warm start's
# step 2678 in the bucket mount), OUT (<scratch>/abc-runs/gemma-rl), CONFIG (configs/grpo-gemma4-rl.yaml), STEPS
# (max_steps), ROW_CAPS ("18000 15500": max_train_row_tokens, the next after an out-of-memory exit), STOP_AT (end the trainer after that checkpoint: a prefix of the schedule), TRAIN_ARGS (--key=value overrides), EVAL_STEPS ("50 100 150 200"), EVAL_SUITES ("main rungs2 full"),
# SAMPLES (8), DEPLOY / MAX_TURNS / TAG (evals, as gemma-warm/run.sh: DEPLOY=1 is deployment mode). Every step appends
# one line to $OUT/record.jsonl (step, commit, start, seconds, rc).
set -euo pipefail
ROOT="$(pwd)"
[ -f "$ROOT/abc-halo/run.py" ] || { echo "run from the checkout root"; exit 2; }
HERE=abc-halo/experiments/gemma-rl
S="$(bash abc-halo/infra/sky/scratch.sh)"
OUT="${OUT:-$S/abc-runs/gemma-rl}"
CONFIG="${CONFIG:-abc-halo/configs/grpo-gemma4-rl.yaml}"
CONTRACT=abc-halo/baseline-sample/signal/configs/signal-v3.yaml
HUB=google/gemma-4-26B-A4B-it REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
TEMPLATE=abc-halo/templates/gemma4-image-nothink.jinja
START="${START:-w1-2678}" START_CKPT="${START_CKPT:-$S/gwckpt/checkpoint-2678}"
MERGED="$S/merged/$START"
RLCKPT="${RLCKPT:-$S/rlckpt}"
SAMPLES="${SAMPLES:-8}" PROCS="${PROCS:-8}" CONC="${CONC:-6}"
# GPU layout: trainer ranks on GPUs 0..TRAINERS-1, the rollout server on SERVER_GPU, evals beside training on EVAL_GPU.
# STEP_GROUPS sets the step to STEP_GROUPS groups of 8 over the ranks (default: the config's per-rank accumulation).
# SERVERS rollout servers on SERVER_GPU.. (ports 8000..); SIDE_EVALS=0 leaves evals to separate jobs (evalpoint).
TRAINERS="${TRAINERS:-2}" SERVER_GPU="${SERVER_GPU:-3}" EVAL_GPU="${EVAL_GPU:-2}" SERVERS="${SERVERS:-1}"
mkdir -p "$OUT"
EXEC=(sudo docker exec -w /workspace -e ABC_RL_PROFILE=render_lite abc-halo)
# The file first, stdout best-effort: a closed log stream (SIGPIPE, exit 141 under pipefail) must not end a run.
trap '' PIPE
log() { local m; m="[$(date -u +%H:%M:%S)] $*"; echo "$m" >> "$OUT/run.log"; echo "$m" 2>/dev/null || true; }

record() {  # record STEP CMD...: run a command and append its record
    local step="$1" t0 rc=0
    shift
    t0=$(date +%s)
    "$@" || rc=$?
    printf '{"step":"%s","commit":"%s","start":%s,"seconds":%s,"rc":%s}\n' "$step" \
        "$(git rev-parse --short HEAD 2>/dev/null || echo none)" "$t0" "$(( $(date +%s) - t0 ))" "$rc" >> "$OUT/record.jsonl"
    return "$rc"
}

start() {  # the SFT adapter folded into base Gemma (streaming), the processor beside it; cached in the bucket
    # (merged/<START>, marker .complete written last) so a recovery or an eval job copies it instead of merging again
    [ -f "$MERGED/config.json" ] && { log "start: $MERGED exists"; return 0; }
    local adapter="$S/adapters/$START" cache="$RLCKPT/merged/$START"
    if [ -f "$cache/.complete" ]; then
        log "start: $MERGED from the bucket cache"
        sudo mkdir -p "$(dirname "$MERGED")" && sudo rm -rf "$MERGED.part" && sudo cp -r "$cache" "$MERGED.part" \
            && sudo rm -f "$MERGED.part/.complete" \
            && sudo mv "$MERGED.part" "$MERGED" && return 0
        log "start: the cache copy failed, merging"
    fi
    sudo mkdir -p "$adapter" && sudo cp "$START_CKPT"/adapter_* "$adapter/"
    log "start: merge $START_CKPT -> $MERGED"
    record "merge-$START" "${EXEC[@]}" python scripts/after_training/merge_peft_adapters.py --streaming \
        --adapter_dir "$adapter" --output_dir "$MERGED" --base_revision "$REV"
    "${EXEC[@]}" python -c "import sys; from transformers import AutoProcessor; \
AutoProcessor.from_pretrained('$HUB', revision='$REV').save_pretrained(sys.argv[1])" "$MERGED"
    ( sudo rm -rf "$cache" && sudo mkdir -p "$(dirname "$cache")" && sudo cp -r "$MERGED" "$cache" \
        && sudo touch "$cache/.complete" && log "start: $MERGED cached in the bucket" ) &
}

rows() {  # the candidate pool (train split, unaided, screened) and its contamination check against eval/held-out
    [ -s "$OUT/pool/train.jsonl" ] && { log "rows: done already"; return 0; }
    if [ -s "$RLCKPT/state/pool${POOL_TAG:-}.jsonl" ]; then  # a relaunch after a preemption: the pool this run drew
        mkdir -p "$OUT/pool" && cp "$RLCKPT/state/pool${POOL_TAG:-}.jsonl" "$OUT/pool/train.jsonl"
        log "rows: pool restored from the bucket"; return 0
    fi
    data
    # make_dataset --screen raises on a put_relative scene it cannot place (grpo-pilot: seed 1621); take the next seed.
    local seed
    for seed in 1641 1642 1643 1644 1645; do
        log "rows: pool, generator seed $seed"
        record "rows-$seed" "${EXEC[@]}" python abc-halo/scripts/make_dataset.py --out "$OUT/pool" --splits train \
            --generator-seed "$seed" --train-rows 2400 --rung-mix "${POOL_MIX:-reach=0.25,touch=0.25,grasp_lift=0.25,full=0.25}" \
            --sdk-profile-mix minimal_v2_unaided=1.0 --screen > "$OUT/rows-$seed.log" 2>&1 && break
        log "rows: seed $seed failed: $(tail -1 "$OUT/rows-$seed.log")"
    done
    [ -s "$OUT/pool/train.jsonl" ] || { log "rows: no seed screened"; return 1; }
    sudo mkdir -p "$RLCKPT/state" && sudo cp "$OUT/pool/train.jsonl" "$RLCKPT/state/pool${POOL_TAG:-}.jsonl"
    record contamination "${EXEC[@]}" python "$HERE/contamination.py" "$OUT/pool/train.jsonl" --work "$OUT/contamination" \
        --fixed "$OUT/data"
}

data() {  # the warm-start study's fixed eval rows (reach 1602, touch/grasp_lift 1603, full 1604), sha256-checked
    [ -s "$OUT/data/full/eval.jsonl" ] || OUT="$OUT" bash abc-halo/baseline-sample/warmstart/run.sh data >/dev/null
    (cd "$OUT/data" && sha256sum -c "$ROOT/abc-halo/baseline-sample/bigbase/rows.sha256")
}

stop_server() {  # stop_server PORT
    local port="$1" compose=(docker compose -f docker-compose.vllm.yml)
    [ "$port" = 8000 ] || compose=(docker compose -p "abc-vllm-$port" -f docker-compose.vllm.yml)
    sudo HALO_SCRATCH="$S" VLLM_PORT="$port" "${compose[@]}" down vllm-server >/dev/null 2>&1 || true
}

serve() {  # serve GPU PORT [LORA "name=dir ..."]: the merged start on GPU, adapters beside it
    local gpu="$1" port="$2" lora="${3:-}" tpl="$S/templates/$(basename "$TEMPLATE")" t0
    local compose=(docker compose -f docker-compose.vllm.yml)
    [ "$port" = 8000 ] || compose=(docker compose -p "abc-vllm-$port" -f docker-compose.vllm.yml)
    # Atomic: several servers start at once, and concurrent cp onto one path fails ("File exists").
    mkdir -p "$S/templates" && cp "$TEMPLATE" "$tpl.$BASHPID" && mv -f "$tpl.$BASHPID" "$tpl"
    local extra="--chat-template $tpl --max-model-len ${MAXLEN:-32768} --limit-mm-per-prompt.image 24 ${SERVE_ARGS:-}"
    [ -n "$lora" ] && extra="$extra --enable-lora --max-lora-rank 64 --max-loras 2 --lora-modules $lora"
    stop_server "$port"
    log "serve GPU $gpu port $port: $MERGED $extra"
    # The GCP image exports NCCL_NET=gIB; the weight-sync group needs the compose file's Socket on both sides.
    HALO_SCRATCH="$S" HF_HOME="$S/hf" VLLM_MODEL="$MERGED" VLLM_CUDA_DEVICES="$gpu" VLLM_PORT="$port" \
    VLLM_GPU_MEM=0.90 VLLM_TOOL_CALLING_FLAGS= VLLM_REASONING_PARSER= VLLM_EXTRA_ARGS="$extra" NCCL_NET=Socket \
        sudo -E "${compose[@]}" up -d vllm-server 2>&1 | tail -1
    t0=$(date +%s)
    until curl -sf "localhost:$port/health" >/dev/null; do
        sleep 10
        if [ $(( $(date +%s) - t0 )) -gt 2400 ]; then
            sudo HALO_SCRATCH="$S" VLLM_PORT="$port" "${compose[@]}" logs --tail 80 vllm-server > "$OUT/serve-$port.fail.log" 2>&1
            log "serve port $port: FAILED"; return 1
        fi
    done
    log "serve port $port: ready after $(( $(date +%s) - t0 ))s"
}

rollouts() {  # rollouts MODEL ROWS RES CONTRACT KWARGS PORT
    local model="$1" rows="$2" res="$3" contract="$4" kwargs="$5" port="$6"
    local saved="$RLCKPT/${EVAL_PREFIX:-eval}/${res#"$OUT"/eval/}"
    if [ ! -f "$res.log" ] && grep -q run_done "$saved.log" 2>/dev/null; then
        sudo mkdir -p "$(dirname "$res")" && sudo cp -r "$saved" "$saved.log" "$(dirname "$res")/"
    fi
    grep -q run_done "$res.log" 2>/dev/null && { log "$res: done already"; return 0; }
    sudo mkdir -p "$(dirname "$res")"
    log "$res: $(wc -l < "$rows") rows x $SAMPLES, $contract, env $kwargs, port $port"
    record "rollouts-$(basename "$(dirname "$res")")-$(basename "$res")" "${EXEC[@]}" bash -c "python \
        abc-halo/baseline-sample/rollouts/rollouts.py --rows '$rows' --samples $SAMPLES --model '$model' \
        --contract-model '$HUB' --observation image --training-config '$contract' --env-kwargs '$kwargs' \
        --base-url http://localhost:$port/v1 --processes $PROCS --concurrency $CONC --keep-trajectories 100 \
        --request-timeout 600 --out '$res' > '$res.log' 2>&1"
    log "$res: $(tail -1 "$res.log")"
    if grep -q run_done "$res.log"; then
        sudo mkdir -p "$(dirname "$saved")" && sudo cp -r "$res" "$res.log" "$(dirname "$saved")/"
    fi
}

variance() {  # the start policy on the probe rows under the training sampling, VAR_GPUS servers (one shard each);
    # the table is saved per start in the bucket and restored from it
    local shard pids=() res="$OUT/variance-$START${POOL_TAG:-}" n="${VAR_GPUS:-4}" saved="$RLCKPT/state/variance-$START${POOL_TAG:-}.json"
    if [ -s "$saved" ]; then cp "$saved" "$OUT/variance-$START${POOL_TAG:-}.json"; log "variance: $START restored"; return 0; fi
    python3 "$HERE/variance.py" probe "$OUT/pool/train.jsonl" --per-cell "${VAR_PER_CELL:-6}" --out "$OUT/probe.jsonl" \
        | tee -a "$OUT/run.log"
    split -n "l/$n" -a 1 -d --additional-suffix=.jsonl "$OUT/probe.jsonl" "$OUT/probe-shard"
    for ((shard = 0; shard < n; shard++)); do serve "$shard" $((8000 + shard)) & pids+=($!); done
    for p in "${pids[@]}"; do wait "$p"; done
    pids=()
    for ((shard = 0; shard < n; shard++)); do
        rollouts "$MERGED" "$OUT/probe-shard$shard.jsonl" "$res/shard$shard" "$CONFIG" "{}" $((8000 + shard)) & pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || true; done
    for ((shard = 0; shard < n; shard++)); do stop_server $((8000 + shard)); done
    python3 "$HERE/variance.py" report "$res" --json "$OUT/variance-$START${POOL_TAG:-}.json" | tee -a "$OUT/run.log"
    sudo mkdir -p "$RLCKPT/state" && sudo cp "$OUT/variance-$START${POOL_TAG:-}.json" "$saved"
}

mix() {  # mix NAME CELLS: NAME's train rows from the pool by cell weights (variance.py), contamination-checked
    local name="$1" cells="$2"
    [ -s "$OUT/probe.jsonl" ] || python3 "$HERE/variance.py" probe "$OUT/pool/train.jsonl" --per-cell "${VAR_PER_CELL:-6}" \
        --out "$OUT/probe.jsonl"
    python3 "$HERE/variance.py" mix "$OUT/pool/train.jsonl" --cells "$cells" --exclude "$OUT/probe.jsonl" \
        --n "${MIX_ROWS:-800}" --out "$OUT/mix/$name/train.jsonl" | tee -a "$OUT/run.log"
    record "contamination-$name" "${EXEC[@]}" python "$HERE/contamination.py" "$OUT/mix/$name/train.jsonl" \
        --work "$OUT/contamination" --fixed "$OUT/data"
}

evaluate() {  # evaluate NAME SUITE...: NAME start, or RUN:stepN (that checkpoint's adapter as a LoRA on the start)
    local name="$1" s model lora="" port="${PORT:-8000}" gpu="${GPU:-0}" contract="${EVAL_CONTRACT:-$CONTRACT}" kwargs="{}" tag
    shift
    data
    model="$MERGED"
    if [ "$name" != start ]; then
        local run="${name%%:*}" step="${name##*:step}"
        # Off the bucket mount onto local disk: the server reads the adapter from the scratch it mounts.
        # Atomic: two eval streams of one checkpoint copy it at once, and concurrent cp onto one path fails.
        if [ ! -f "$S/adapters/$run-$step/adapter_model.safetensors" ]; then
            sudo mkdir -p "$S/adapters/$run-$step.$BASHPID" \
                && sudo cp "$RLCKPT/$run/checkpoint-$step"/adapter_* "$S/adapters/$run-$step.$BASHPID/" \
                && { sudo mv -T "$S/adapters/$run-$step.$BASHPID" "$S/adapters/$run-$step" 2>/dev/null \
                     || sudo rm -rf "$S/adapters/$run-$step.$BASHPID"; }
        fi
        lora="$run-$step=$S/adapters/$run-$step"
        model="$run-$step"
    fi
    tag="$(echo "$name" | tr ':' '-')${TAG:-}"
    # The start is named by what it is, so two starts' evals never share a directory. (The control's start eval,
    # run before this, sits under start-deploy7s16: w1-2678.)
    [ "$name" = start ] && tag="$START${TAG:-}"
    if [ -n "${MAX_TURNS:-}" ]; then
        contract="$OUT/eval/$tag/contract-cap$MAX_TURNS.yaml"
        sudo mkdir -p "$OUT/eval/$tag"
        sed "s/^max_turns: .*/max_turns: $MAX_TURNS/" "$CONTRACT" | sudo tee "$contract" > /dev/null
    fi
    [ "${DEPLOY:-0}" = 1 ] && kwargs='{"end_on_success": false}'
    serve "$gpu" "$port" "$lora"
    local rows dir
    for s in "$@"; do
        case "$s" in main) dir=eval ;; rungs2|full) dir="$s" ;; *) echo "unknown suite $s"; exit 2 ;; esac
        rows="$OUT/data/$dir/eval.jsonl"
        if [ -n "${EVAL_PICK:-}" ]; then  # EVAL_PICK "reach=13,reach_above=12": the suite's first N rows of each rung
            mkdir -p "$OUT/slices"
            python3 -c "
import json, sys
want = dict((k, int(v)) for k, v in (x.split('=') for x in sys.argv[2].split(',')))
for line in open(sys.argv[1]):
    rung = json.loads(line)['task'].rsplit('.', 1)[-1]
    if want.get(rung, 0) > 0:
        want[rung] -= 1
        sys.stdout.write(line)
" "$rows" "$EVAL_PICK" > "$OUT/slices/$dir-pick.jsonl"
            rows="$OUT/slices/$dir-pick.jsonl"
        fi
        if [ -n "${EVAL_ROWS:-}" ]; then  # a slice (smoke tests): the suite's first EVAL_ROWS rows
            mkdir -p "$OUT/slices"   # ours: the data directories are the container's (root)
            head -n "$EVAL_ROWS" "$rows" > "$OUT/slices/$dir-head$EVAL_ROWS.jsonl"
            rows="$OUT/slices/$dir-head$EVAL_ROWS.jsonl"
        fi
        rollouts "$model" "$rows" "$OUT/eval/$tag/$s" "$contract" "$kwargs" "$port"
    done
}

judged() {  # judged NAME GPU PORT: the manifest's eval command (run.py judged-eval, seed 1) on NAME (start, or RUN:stepN
    # as the LoRA "tuned" on the start), through our own server on GPU/PORT; per-item files saved to the bucket
    local name="$1" gpu="$2" port="$3" lora="" args tag
    tag="judged-$(echo "$name" | tr ':' '-')"
    [ "$name" = start ] && tag="judged-$START"
    local jdir="$RLCKPT/${JUDGED_PREFIX:-judged}"
    if [ -f "$jdir/$tag.done" ]; then log "$tag: done already"; return 0; fi
    args=(--model "$MERGED" --chat-template "$TEMPLATE" --reasoning-parser '' --seed 1
          "--base-url=http://127.0.0.1:$port/v1" --out "$OUT/judged/$tag")  # one token: the host wrapper drops --base-url tokens
    if [ "$name" != start ]; then
        local run="${name%%:*}" step="${name##*:step}"
        sudo mkdir -p "$S/adapters/$run-$step" && sudo cp "$RLCKPT/$run/checkpoint-$step"/adapter_* "$S/adapters/$run-$step/"
        lora="tuned=$S/adapters/$run-$step"
        args+=(--adapter "$S/adapters/$run-$step")
    fi
    MAXLEN=65536 serve "$gpu" "$port" "$lora"
    log "$tag: judged-eval ${args[*]}"
    record "$tag" env HALO_SCRATCH="$S" HF_HOME="$S/hf" ABC_DOCKER="sudo -E docker" \
        "$HOME/.local/bin/uv" run --no-project --python 3.12 python abc-halo/run.py judged-eval "${args[@]}" ${JUDGED_ARGS:-} \
        > "$OUT/$tag.log" 2>&1 || true
    log "$tag: $(grep '^result' "$OUT/$tag.log" | tail -1)"
    stop_server "$port"
    if grep -q '^result' "$OUT/$tag.log"; then
        sudo mkdir -p "$jdir" && sudo cp -r "$OUT/judged/$tag" "$OUT/$tag.log" "$jdir/" && sudo touch "$jdir/$tag.done"
    fi
}

final() {  # final RUN STEP: the start against RUN's checkpoint STEP on the fixed rows, standard (detector on, cap 7) and
    # deployment cap 20 (cap 7 comes from the side evals), then the judged eval of both; GPUs 0-3 for the suites, 4-5
    # for the judged evals (one after the other: they share the throwaway episode containers' names), or after the
    # suites on a 4-GPU node
    local name="$1:step$2" pids=()
    data
    if [ "$(nvidia-smi -L | wc -l)" -lt 4 ]; then  # one GPU: everything in turn on GPU 0
        GPU=0 PORT=8000 evaluate start main rungs2 full
        GPU=0 PORT=8000 evaluate "$name" main rungs2 full
        GPU=0 PORT=8000 DEPLOY=1 MAX_TURNS=20 MAXLEN=65536 TAG=-deploy20 evaluate start main rungs2 full
        GPU=0 PORT=8000 DEPLOY=1 MAX_TURNS=20 MAXLEN=65536 TAG=-deploy20 evaluate "$name" main rungs2 full
        stop_server 8000
        judged start 0 8004; judged "$name" 0 8005
        log "final $name: done"
        return 0
    fi
    ( GPU=0 PORT=8000 evaluate start main rungs2 full ) & pids+=($!)
    ( GPU=1 PORT=8001 evaluate "$name" main rungs2 full ) & pids+=($!)
    ( GPU=2 PORT=8002 DEPLOY=1 MAX_TURNS=20 MAXLEN=65536 TAG=-deploy20 evaluate start main rungs2 full ) & pids+=($!)
    ( GPU=3 PORT=8003 DEPLOY=1 MAX_TURNS=20 MAXLEN=65536 TAG=-deploy20 evaluate "$name" main rungs2 full ) & pids+=($!)
    if [ "$(nvidia-smi -L | wc -l)" -ge 6 ]; then
        ( judged start 4 8004; judged "$name" 5 8005 ) & pids+=($!)
        for p in "${pids[@]}"; do wait "$p" || true; done
    else  # 4 GPUs: the judged evals after the suites
        for p in "${pids[@]}"; do wait "$p" || true; done
        for port in 8000 8001 8002 8003; do stop_server "$port"; done
        judged start 0 8004; judged "$name" 1 8005
    fi
    log "final $name: done"
}

newest() {  # newest complete checkpoint (trainer_state.json is written last) under $1
    local d
    for d in "$1"/checkpoint-*; do if [ -f "$d/trainer_state.json" ]; then echo "$d"; fi; done | sort -t- -k2 -n | tail -1
}

prune_ckpts() {  # prune_ckpts BUCKETDIR: keep the newest 3 checkpoints and every tenth step (the evalpoints)
    local d
    for d in $(ls -d "$1"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | head -n -3); do
        [ $(( ${d##*-} % 10 )) = 0 ] || { sudo rm -rf "$d" && log "sync: pruned $(basename "$d")"; }
    done
}

sync_ckpts() {  # sync_ckpts DIR BUCKETDIR: copy each complete checkpoint to the bucket once, its marker last
    local d
    while true; do
        for d in "$1"/checkpoint-*; do
            [ -f "$d/trainer_state.json" ] && [ ! -f "$2/$(basename "$d")/trainer_state.json" ] || continue
            sleep 20
            sudo mkdir -p "$2/$(basename "$d")" \
                && sudo cp -r $(ls -d "$d"/* | grep -v '/trainer_state.json$') "$2/$(basename "$d")/" \
                && sudo cp "$d/trainer_state.json" "$2/$(basename "$d")/" && log "sync: $(basename "$d") -> bucket" \
                && prune_ckpts "$2"
        done
        sleep 30
    done
}

side_evals() {  # side_evals RUN: as each EVAL_STEPS checkpoint reaches the bucket, evaluate it on GPU 2 (port 8002)
    local step
    # EVAL_START=1: the start first, on the same suites and settings (the paired reference)
    [ "${EVAL_START:-0}" = 1 ] && { GPU="$EVAL_GPU" PORT=8002 DEPLOY=1 TAG="${EVAL_TAG:--deploy7}" evaluate start ${EVAL_SUITES:-main rungs2 full} || true; }
    for step in ${EVAL_STEPS:-50 100 150 200}; do
        until [ -f "$RLCKPT/$1/checkpoint-$step/trainer_state.json" ]; do
            [ -f "$OUT/train/$1.trained" ] && return 0
            sleep 60
        done
        GPU="$EVAL_GPU" PORT=8002 DEPLOY=1 TAG="${EVAL_TAG:--deploy7}" evaluate "$1:step$step" ${EVAL_SUITES:-main rungs2 full} || true
    done
}

train() {  # train RUN ROWS
    local run="$1" rows="$2" dir="$OUT/train/$1" cfg="$OUT/train/$1.yaml" resume="" last rc=0
    [ -f "$OUT/train/$run.done" ] && { log "train $run: done already"; return 0; }
    mkdir -p "$OUT/train"   # ours: the run's config is written here; the container writes $dir as root
    sudo mkdir -p "$dir" "$RLCKPT/$run"
    last=$(newest "$dir")
    if [ -z "$last" ] && [ -n "$(newest "$RLCKPT/$run")" ]; then
        last=$(newest "$RLCKPT/$run")
        log "train $run: restoring $(basename "$last") from the bucket"
        sudo cp -r "$last" "$dir/"
    fi
    last=$(newest "$dir")
    [ -n "$last" ] && resume="--resume_from_checkpoint=$last"
    # HF Trainer takes save_steps from the checkpoint's trainer_state.json on a resume, not from --save_steps: write
    # this launch's cadence there.
    local cadence; cadence=$(echo " ${TRAIN_ARGS:-}" | grep -oE -- "--save_steps=[0-9]+" | cut -d= -f2 || true)
    if [ -n "$last" ] && [ -n "$cadence" ]; then
        sudo python3 -c "import json, sys; p = sys.argv[1]; d = json.load(open(p)); d['save_steps'] = int(sys.argv[2]); \
json.dump(d, open(p, 'w'), indent=2)" "$last/trainer_state.json" "$cadence"
    fi
    python3 abc-halo/experiments/grpo-pilot/train_config.py "$CONFIG" "$cfg" --rows "$rows" --trainers "$TRAINERS" \
        ${STEP_GROUPS:+--groups "$STEP_GROUPS"} --servers "$SERVERS"
    local i pids=()
    for ((i = 0; i < SERVERS; i++)); do serve $((SERVER_GPU + i)) $((8000 + i)) & pids+=($!); done
    for i in "${pids[@]}"; do wait "$i"; done
    sync_ckpts "$dir" "$RLCKPT/$run" > /dev/null 2>&1 &
    local syncer=$! sampler evaler
    nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader -lms 5000 >> "$dir.gpu.csv" &
    sampler=$!
    if [ "${SIDE_EVALS:-1}" = 1 ]; then side_evals "$run" >> "$OUT/side-evals-$run.log" 2>&1 & evaler=$!; else evaler=""; fi
    if [ -n "${STOP_AT:-}" ]; then  # a prefix of the schedule: end the trainer once checkpoint STOP_AT is in the bucket
        ( until [ -f "$RLCKPT/$run/checkpoint-$STOP_AT/trainer_state.json" ]; do sleep 30; done
          log "train $run: checkpoint-$STOP_AT in the bucket, stopping (STOP_AT)"
          sudo docker exec abc-halo pkill -f train_abc_grpo.py ) &
    fi
    # The train log and the GPU memory trace go to the bucket every 5 min, so a failed job (its VM gone) stays readable.
    # One folder per launch (each VM's log starts empty), so a recovery does not overwrite the steps logged before it.
    local logs="$RLCKPT/$run/logs/$(date -u +%m%d-%H%M)"
    ( while true; do sudo mkdir -p "$logs" && sudo cp "$dir.log" "$dir.gpu.csv" "$logs/" 2>/dev/null
      sleep 300; done ) &
    local logsync=$! caps=(${ROW_CAPS:-""}) k=0 from
    # ROW_CAPS "18000 15500": max_train_row_tokens, the next one taken after an out-of-memory exit (resuming from the
    # newest checkpoint, with fresh servers); unset: the config's.
    while true; do
        log "train $run: $cfg rows=$rows start=$MERGED ${resume:-fresh} ${TRAIN_ARGS:-} ${caps[k]:+row cap ${caps[k]}}"
        from=$(stat -c %s "$dir.log" 2>/dev/null || echo 0) rc=0
        # shellcheck disable=SC2086  # TRAIN_ARGS is a list of --key=value flags
        record "train-$run" sudo docker exec -w /workspace -e ABC_RL_PROFILE=render_lite -e CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((TRAINERS - 1)))" \
            -e DIST_NCCL_TIMEOUT_MINUTES=60 -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket \
            -e "NCCL_SOCKET_IFNAME=^docker,veth" -e NCCL_DEBUG=WARN abc-halo \
            torchrun --nproc_per_node="$TRAINERS" abc-halo/train_abc_grpo.py "$cfg" --output_dir="$dir" \
            --model_name_or_path="$MERGED" --fsdp_reshard_after_forward=true ${STEPS:+--max_steps=$STEPS} $resume \
            ${TRAIN_ARGS:-} ${caps[k]:+--max_train_row_tokens=${caps[k]}} >> "$dir.log" 2>&1 || rc=$?
        [ "$rc" != 0 ] && [ $((k + 1)) -lt ${#caps[@]} ] && tail -c +"$((from + 1))" "$dir.log" | grep -ac OutOfMemoryError > /dev/null \
            || break
        k=$((k + 1))
        sudo docker exec abc-halo pkill -f train_abc_grpo.py 2>/dev/null || true
        log "train $run: out of memory; row cap ${caps[k]} from $(basename "$(newest "$dir")" 2>/dev/null || echo the start)"
        sleep 60   # the syncer's copy of a checkpoint just written
        last=$(newest "$dir") resume=""
        if [ -n "$last" ]; then
            resume="--resume_from_checkpoint=$last"
        else  # a fresh start needs an empty output_dir: the failed attempt's completions are kept beside it
            sudo rm -rf "$dir.oom-${caps[k - 1]}" && sudo mv "$dir" "$dir.oom-${caps[k - 1]}" && sudo mkdir -p "$dir"
        fi
        pids=()
        for ((i = 0; i < SERVERS; i++)); do serve $((SERVER_GPU + i)) $((8000 + i)) & pids+=($!); done
        for i in "${pids[@]}"; do wait "$i"; done
    done
    kill "$sampler" 2>/dev/null || true
    sleep 60   # the syncer's last copy
    kill "$syncer" "$logsync" 2>/dev/null || true
    sudo cp "$dir.log" "$dir.gpu.csv" "$logs/" 2>/dev/null || true
    [ "$rc" = 0 ] && sudo touch "$OUT/train/$run.done"
    log "train $run: exit $rc; peak MiB per GPU $(awk -F, '{gsub(/[^0-9]/,"",$3); if ($3+0 > m[$2+0]) m[$2+0] = $3+0} END {for (g in m) printf "%s:%s ", g, m[g]}' "$dir.gpu.csv")"
    sudo docker exec abc-halo pkill -f train_abc_grpo.py 2>/dev/null || true
    touch "$OUT/train/$run.trained"   # side_evals: no further checkpoint will come
    [ -z "$evaler" ] || wait "$evaler" 2>/dev/null || true
    return "$rc"
}

case "${1:?usage: run.sh start|rows|variance|mix NAME CELLS|eval NAME SUITE...|train RUN ROWS|stop PORT}" in
start) start ;;
pipeline)  # pipeline RUN: everything RUN needs, idempotent (a managed job reruns it after a preemption); MIX_CELLS
    # and MIX_ROWS name the mix, the other knobs as for train
    start & a=$!; rows & b=$!; wait "$a"; wait "$b"
    cells="${MIX_CELLS:?MIX_CELLS}"
    saved_cells="$RLCKPT/state/cells-$2.txt"   # the mix a run trained on, so a recovery trains on the same one
    if [ -s "$saved_cells" ]; then
        cells=$(cat "$saved_cells"); log "mix $2: cells restored from the bucket"
    elif [ "${cells#@}" != "$cells" ]; then  # MIX_CELLS=@<file>: a recorded mix (long12's: results/long12-cells.txt)
        cells=$(tr -d '\n' < "${cells#@}"); log "mix $2: cells from ${MIX_CELLS#@}"
    elif [ "$cells" = auto ]; then  # weights = this start's share of groups with reward variance, measured first;
        # MIX_CAP_SHARE_MAX drops cap-truncated tasks, MIX_OVERRIDE_WAIT holds for a reviewed ~/cells.override
        variance
        cells=$(python3 "$HERE/variance.py" cells "$OUT/variance-$START${POOL_TAG:-}.json")
        log "mix $2: cells from the variance of $START: $cells"
    fi
    sudo mkdir -p "$RLCKPT/state" && echo "$cells" | sudo tee "$saved_cells" > /dev/null
    mix "$2" "$cells"
    train "$2" "$OUT/mix/$2/train.jsonl" ;;
prep) start & a=$!; rows & b=$!; wait "$a"; wait "$b"; variance ;;
rows) rows ;;
variance) variance ;;
mix) mix "$2" "$3" ;;
data) data ;;
eval) shift; evaluate "$@" ;;
final) start; final "$2" "$3" ;;
memprobe)  # memory_probe.py on GPU 0 (one rank's activation memory against row length), result to the bucket
    "${EXEC[@]}" python "$HERE/memory_probe.py" --lengths ${PROBE_LENGTHS:-8000 15000 20000 25000 30000 35000 41000} \
        --out "$OUT/memprobe.json" 2>&1 | grep -vE "Warning|warn" | tee -a "$OUT/memprobe.log" | tail -12
    sudo mkdir -p "$RLCKPT/state" && sudo cp "$OUT/memprobe.json" "$OUT/memprobe.log" "$RLCKPT/state/" ;;
finaleval20)  # finaleval20 RUN:stepN: one checkpoint at deployment cap 20, T 0.7, the three fixed suites on 2 GPUs,
    # balanced by the start's measured times (main + rungs2 ~102 min on GPU 0, full ~126 min on GPU 1); the start's
    # episodes come from its evalpoint (one-3980-deploy20)
    shift; start; data
    until [ -f "$RLCKPT/${1%%:*}/checkpoint-${1##*:step}/trainer_state.json" ]; do sleep 60; done
    ( GPU=0 PORT=8000 DEPLOY=1 MAX_TURNS=20 MAXLEN=65536 TAG=-deploy20 evaluate "$1" main rungs2 ) & a=$!
    ( GPU=1 PORT=8001 DEPLOY=1 MAX_TURNS=20 MAXLEN=65536 TAG=-deploy20 evaluate "$1" full ) & b=$!
    wait "$a" || true; wait "$b" || true ;;
quickeval)  # quickeval RUN:stepN: one checkpoint at deployment cap 20, T 0.7, on a subset of the fixed rows that the
    # start's evalpoint (job 9) also ran: the first 13 reach and 12 reach_above rows of main (200 episodes) on GPU 0, the
    # 15 grasp_lift rows of rungs2 (120) on GPU 1; paired with the start by evaltable.py
    shift; start; data
    until [ -f "$RLCKPT/${1%%:*}/checkpoint-${1##*:step}/trainer_state.json" ]; do sleep 60; done
    ( GPU=0 PORT=8000 DEPLOY=1 MAX_TURNS=20 MAXLEN=65536 TAG=-deploy20 EVAL_PICK="reach=13,reach_above=12" \
        evaluate "$1" main ) & a=$!
    ( GPU=1 PORT=8001 DEPLOY=1 MAX_TURNS=20 MAXLEN=65536 TAG=-deploy20 EVAL_PICK="grasp_lift=15" evaluate "$1" rungs2 ) & b=$!
    wait "$a" || true; wait "$b" || true ;;
evalpoint)  # evalpoint NAME...: the mid-run paired evals on a separate 1-2 GPU job (start, or RUN:stepN once that
    # checkpoint is in the bucket): deployment cap 7, T 0.7, the three fixed suites; with 2 GPUs main runs beside the rest
    shift; start; data   # the rows once, before two evaluate streams could both build them
    for name in "$@"; do
        if [ "$name" != start ]; then
            until [ -f "$RLCKPT/${name%%:*}/checkpoint-${name##*:step}/trainer_state.json" ]; do sleep 60; done
        fi
        # Deployment cap 7 (the training contract) and cap 20 (the evaluation contract: the one start's full-task
        # episodes run out of turns at 7), main (reach, what the judges score) first in each.
        if [ "$(nvidia-smi -L | wc -l)" -ge 2 ]; then
            ( GPU=0 PORT=8000 DEPLOY=1 TAG=-deploy7 evaluate "$name" main rungs2 full ) & a=$!
            ( GPU=1 PORT=8001 DEPLOY=1 MAX_TURNS=20 MAXLEN=65536 TAG=-deploy20 evaluate "$name" main rungs2 full ) & b=$!
            wait "$a" || true; wait "$b" || true
        else
            GPU=0 PORT=8000 DEPLOY=1 TAG=-deploy7 evaluate "$name" main rungs2 full || true
            GPU=0 PORT=8000 DEPLOY=1 MAX_TURNS=20 MAXLEN=65536 TAG=-deploy20 evaluate "$name" main rungs2 full || true
        fi
    done ;;
dryfinal)  # final on the control's step 40, 2-row slices and 2 judged items a split, under dryrun/ prefixes in the bucket
    start
    EVAL_ROWS=2 SAMPLES=2 JUDGED_ARGS="--rows 2" EVAL_PREFIX=dryrun/eval JUDGED_PREFIX=dryrun/judged final ctl 40
    for d in "$OUT"/eval/*/; do log "dryfinal $(basename "$d"): $(for f in "$d"*.log; do printf '%s ' "$(basename "$f" .log)=$(grep -c run_done "$f")"; done)"; done
    for f in "$OUT"/judged-*.log; do log "dryfinal $(basename "$f" .log): $(grep '^result' "$f" | tail -1)"; done ;;
b200smoke)  # B200 check under its own bucket prefix (rlckpt/b200smoke): memory_probe.py on GPU 0 at 15.5k/26k/35k, then
    # the long run's checkpoint-5 (copied in beforehand) resumed on 6 ranks + 2 servers for one step of the cap-12 config
    # at the 15.5k row cap, from the long run's pool and cells (read only)
    start & a=$!; rows & b=$!
    "${EXEC[@]}" python "$HERE/memory_probe.py" --lengths 15500 26000 35000 --out "$OUT/memprobe-b200.json" 2>&1 \
        | grep -vE "Warning|warn" | tee -a "$OUT/memprobe-b200.log" | tail -6
    sudo mkdir -p "$S/rlckpt/b200smoke" && sudo cp "$OUT/memprobe-b200.json" "$OUT/memprobe-b200.log" "$S/rlckpt/b200smoke/"
    wait "$a"; wait "$b"
    cells=$(cat "$RLCKPT/state/cells-$2.txt")
    ( export RLCKPT="$S/rlckpt/b200smoke"
      MIX_ROWS=72 mix b200smoke "$cells" \
      && STOP_AT=6 ROW_CAPS=15500 TRAIN_ARGS="--save_steps=1 --rollout_actor_budget=96" \
         train b200smoke "$OUT/mix/b200smoke/train.jsonl" ) || log "b200smoke: train part ended non-zero"
    log "b200smoke: done" ;;
smoke8)  # the long run's untested parts on 8x, small: variance (1 row a task, 8 servers) and auto mix weights, 3 steps
    # on 6 ranks, a side eval and final on 2-row slices (judged on 2 items a split), under their own bucket prefix; beside
    # final, the control's start and step 40 on the same rungs2 rows at the training sampling (T 1.0), 16 samples
    start & a=$!; rows & b=$!; wait "$a"; wait "$b"
    ( export RLCKPT="$S/rlckpt/smoke8" VAR_PER_CELL=1 VAR_GPUS=8 START=w1-2678
      variance && cells=$(python3 "$HERE/variance.py" cells "$OUT/variance-$START${POOL_TAG:-}.json") && log "smoke8 cells: $cells" \
      && MIX_ROWS=48 mix smoke8 "$cells" \
      && TRAINERS=6 SERVER_GPU=6 EVAL_GPU=7 STEP_GROUPS=12 STEPS=3 EVAL_STEPS=3 EVAL_SUITES=rungs2 EVAL_ROWS=2 SAMPLES=2 \
         TRAIN_ARGS="--save_steps=1 --rollout_actor_budget=96" train smoke8 "$OUT/mix/smoke8/train.jsonl" ) || log "smoke8: train part failed"
    for port in 8000 8001 8002 8003 8004 8005 8006 8007; do stop_server "$port"; done   # every GPU free first
    ( export RLCKPT="$S/rlckpt/smoke8" EVAL_ROWS=2 SAMPLES=2 JUDGED_ARGS="--rows 2"; final smoke8 3 ) & c=$!
    ( GPU=6 PORT=8006 EVAL_CONTRACT="$CONFIG" TAG=-t1s16 SAMPLES=16 evaluate start rungs2 ) & d=$!
    ( GPU=7 PORT=8007 EVAL_CONTRACT="$CONFIG" TAG=-t1s16 SAMPLES=16 evaluate ctl:step40 rungs2 ) & e=$!
    wait "$c" || true; wait "$d" || true; wait "$e" || true
    log "smoke8: done" ;;
train) train "$2" "$3" ;;
stop) stop_server "${2:-8000}" ;;
*) echo "unknown step $1"; exit 2 ;;
esac
