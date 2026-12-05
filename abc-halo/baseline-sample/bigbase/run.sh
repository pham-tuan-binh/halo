#!/usr/bin/env bash
# Bigger base models, closed loop, on today's interface (minimal_v2_unaided, 7 turns, T 0.7, thinking off), on the
# exact rows the warm-start study scored base Qwen3.5-9B and its adapters on. Inference only; nothing is trained.
# On a VM from bigbase.sky.yaml (one H100) or bigbase8.sky.yaml (8x H100). From the checkout root:
#
#   bash abc-halo/baseline-sample/bigbase/run.sh data                     # the warm-start rows (same seeds, sha256 checked)
#   bash abc-halo/baseline-sample/bigbase/run.sh fetch gemma4-26b ...      # download pinned weights into $S/hf
#   bash abc-halo/baseline-sample/bigbase/run.sh model gemma4-26b main rungs2 full   # serve one model, run suites
#   bash abc-halo/baseline-sample/bigbase/run.sh percept gemma4-26b        # percept's check-turn image-swap probe
#
# Suites (rows x samples, contract), exactly warmstart/run.sh's:
#   main    reach_above + reach, generator seed 1602, 100 rows, mild, 8 samples, grpo-pilot-9b-reach.yaml contract
#   rungs2  touch + grasp_lift, generator seed 1603, 32 rows, 8 samples, same contract
#   full    five core tasks, generator seed 1604, 42 rows, 8 samples, signal-v2-frozen.yaml contract
#   main-c3 the main rows under contract v3 (signal-v3.yaml: every turn keeps its images, no turn count shown)
# The server allows 24 images per prompt (v3's max_prompt_images); v2 requests carry at most 4.
# Every row runs with sdk_profile minimal_v2_unaided (the rows carry it). Models (MODEL KEY -> hub id @ revision,
# engine image, template, parser) are the table in spec() below. Each served model gets the rollout contract with
# model_name_or_path replaced by its own hub id (rollouts.py --contract-model), as the earlier OpenRouter study did.
#
# Environment: OUT (<scratch>/abc-runs/bigbase), PROCS/CONC (rollout processes / episodes per process; 8/6 on
# 26 vCPU), SAMPLES (8). Every step appends one line to $OUT/record.jsonl (step, commit, start, seconds, rc).
set -euo pipefail
ROOT="$(pwd)"
[ -f "$ROOT/abc-halo/run.py" ] || { echo "run from the checkout root"; exit 2; }
S="$(bash abc-halo/infra/sky/scratch.sh)"
OUT="${OUT:-$S/abc-runs/bigbase}"
HERE=abc-halo/baseline-sample/bigbase
PILOT_CONTRACT=abc-halo/configs/grpo-pilot-9b-reach.yaml
RESET_CONTRACT=abc-halo/baseline-sample/signal/configs/signal-v2-frozen.yaml
C3_CONTRACT=abc-halo/baseline-sample/signal/configs/signal-v3.yaml   # contract v3: all images kept, no turn counts
PROCS="${PROCS:-8}" CONC="${CONC:-6}" SAMPLES="${SAMPLES:-8}"
INKLING_IMAGE=halo:vllm-0.1.dev25249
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

spec() {  # spec KEY: sets HUB REV IMAGE TEMPLATE PARSER TP MEM MAXLEN EXTRA
    IMAGE="" SHIM="" TEMPLATE="" PARSER="" TP=1 MEM=0.85 MAXLEN=32768 EXTRA=""
    case "$1" in
    qwen35-9b)   HUB=Qwen/Qwen3.5-9B;            REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a
                 TEMPLATE=qwen3/qwen3.5-native.jinja; PARSER=qwen3 ;;   # the reference's own serve (warmstart run.sh)
    gemma4-26b)  HUB=google/gemma-4-26B-A4B-it;  REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52; MEM=0.90 ;;
    qwen38-27b)  HUB=Qwen/Qwen3.8-27B;           REV=37561816e66b5b9153b1b64c10968c18c1e6f4a0; PARSER=qwen3; MEM=0.92; EXTRA="--max-num-seqs 128" ;;
    qwen36-35b)  HUB=Qwen/Qwen3.6-35B-A3B;       REV=345d467b117d1fd5eda9b879a5988de9ae5f47a7; PARSER=qwen3; MEM=0.95; EXTRA="--max-num-seqs 128" ;;
    qwen36-35b-fp8) HUB=Qwen/Qwen3.6-35B-A3B-FP8; REV=c653bba46dfa06e9658dcc0b0dc87fe4685f14a2; PARSER=qwen3; MEM=0.90; EXTRA="--max-num-seqs 128" ;;
    inkling2-mini) HUB=thinkingmachines/Inkling-2-Mini; REV=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
                 SHIM=1 ;;   # no engine registers Inkling2LoopForConditionalGeneration: hf_shim.py (transformers)
    flash-next)  HUB=Qwen/Qwen3.8-Flash-Next;    REV=812d96e10a0dd82b69d749e68693698cf6c36daa; PARSER=qwen3; TP=8; MEM=0.90; EXTRA="--max-num-seqs 256" ;;
    flash-next-fp8) HUB=Qwen/Qwen3.8-Flash-Next-FP8; REV=7fb48d708ca6cd8eeed8f4db0433be18af96984f; PARSER=qwen3; TP=8; MEM=0.90; EXTRA="--max-num-seqs 256" ;;
    inkling2-small) HUB=thinkingmachines/Inkling-2-Small; REV=885d78bfca61a7e9a498e33cfa7ad35850533b8c
                 IMAGE=$INKLING_IMAGE; PARSER=inkling; TP=8; MEM=0.90; EXTRA="--quantization inkling2" ;;
    *) echo "unknown model key $1"; exit 2 ;;
    esac
    # Qwen3.5-family linear-attention layers take one Mamba cache block per sequence: vLLM's default max_num_seqs
    # (1024) exceeds what one H100 holds beside 27-35B weights, so those models cap it at 128 (48 episodes run at once).
    # Overrides for a second attempt, recorded in the run log: MEM_OVERRIDE, MAXLEN_OVERRIDE, EXTRA_OVERRIDE
    MEM="${MEM_OVERRIDE:-$MEM}" MAXLEN="${MAXLEN_OVERRIDE:-$MAXLEN}" EXTRA="${EXTRA_OVERRIDE:-$EXTRA}"
}

data() {  # the warm-start study's rows, generated by its own command, checked against its recorded sha256
    OUT="$OUT" bash abc-halo/baseline-sample/warmstart/run.sh data >/dev/null
    (cd "$OUT/data" && sha256sum -c "$ROOT/$HERE/rows.sha256")
}

fetch() {  # fetch KEY...: pinned snapshots into $S/hf (the server's HF_HOME); the Inkling image too
    local k
    for k in "$@"; do
        spec "$k"
        [ -n "$IMAGE" ] && ! sudo docker image inspect "$IMAGE" >/dev/null 2>&1 && \
            record "pull-$k" bash -c "sudo docker pull public.ecr.aws/whitecircle/$IMAGE && \
                sudo docker tag public.ecr.aws/whitecircle/$IMAGE $IMAGE"
        log "fetch $HUB@$REV"
        record "fetch-$k" "${EXEC[@]}" bash -c "hf download $HUB --revision $REV \
            --cache-dir $S/hf/hub --quiet >/dev/null"
        log "fetch $k: $(du -sh "$S/hf/hub/models--${HUB/\//--}" | cut -f1)"
    done
}

stop_server() {
    sudo HALO_SCRATCH="$S" docker compose -f docker-compose.vllm.yml down vllm-server >/dev/null 2>&1 || true
    sudo docker exec abc-halo pkill -f "[h]f_shim.py" 2>/dev/null || true
    sudo docker rm -f bigbase-vllm >/dev/null 2>&1 || true
    sleep 5
}

serve_shim() {  # the transformers shim inside the abc-halo container, same port and health route as vLLM
    stop_server
    log "serve $1: $HUB@$REV via hf_shim.py (transformers), batch ${SHIM_BATCH:-8}"
    sudo docker exec -d abc-halo bash -c "cd /workspace && python $HERE/hf_shim.py --model $HUB --revision $REV \
        --port 8000 --batch ${SHIM_BATCH:-8} > $OUT/serve-$1.log 2>&1"
    local t0
    t0=$(date +%s)
    until curl -sf localhost:8000/health >/dev/null; do
        sleep 10
        if [ $(( $(date +%s) - t0 )) -gt 1800 ] || ! sudo docker exec abc-halo pgrep -f "[h]f_shim.py" >/dev/null; then
            log "serve $1: FAILED (log: $OUT/serve-$1.log)"; cp "$OUT/serve-$1.log" "$OUT/serve-$1.fail.log"; return 1
        fi
    done
    log "serve $1: ready after $(( $(date +%s) - t0 ))s"
}

wait_health() {  # wait_health NAME CONTAINER: until /health, or the container exits, or SERVE_TIMEOUT
    local t0
    t0=$(date +%s)
    until curl -sf localhost:8000/health >/dev/null; do
        sleep 10
        if [ "$(sudo docker inspect -f '{{.State.Running}}' "$2" 2>/dev/null)" != true ] || \
           [ $(( $(date +%s) - t0 )) -gt "${SERVE_TIMEOUT:-2400}" ]; then
            sudo docker logs "$2" > "$OUT/serve-$1.fail.log" 2>&1 || true
            log "serve $1: FAILED after $(( $(date +%s) - t0 ))s (log: $OUT/serve-$1.fail.log)"
            stop_server
            return 1
        fi
    done
    sudo docker logs "$2" > "$OUT/serve-$1.log" 2>&1 || true
    log "serve $1: ready after $(( $(date +%s) - t0 ))s"
}

serve_docker() {  # serve_docker NAME MODEL ARGS...: Halo's vLLM image by docker run with compose's serving flags,
    # for TP > 1, where the NCCL environment must be set beyond compose's fixed list ($OUT/nccl.env from `nccl`)
    local name="$1" model="$2" nccl_env="" wt=1 e
    shift 2
    [ -f "$OUT/nccl.env" ] && . "$OUT/nccl.env"   # NCCL_ENV="K=V ..." WEIGHT_TRANSFER=0|1
    nccl_env="${NCCL_ENV-NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_P2P_LEVEL=NVL NCCL_SOCKET_IFNAME=^docker,veth}"
    wt="${WEIGHT_TRANSFER:-1}"
    stop_server
    local envs=(-e "CUDA_VISIBLE_DEVICES=$(seq -s, 0 $(( TP - 1 )))" -e VLLM_SERVER_DEV_MODE=1
                -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 -e NCCL_DEBUG=WARN)
    for e in $nccl_env; do envs+=(-e "$e"); done
    local args=(--port 8000 --tensor-parallel-size "$TP" --gpu-memory-utilization "$MEM" --dtype auto
                --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs
                --enable-prefix-caching)
    [ "$wt" = 1 ] && args+=(--weight-transfer-config '{"backend": "nccl"}')
    [ -n "$PARSER" ] && args+=(--reasoning-parser "$PARSER")
    log "serve $name: docker run ${IMAGE:-halo:vllm-0.32.0} $model tp=$TP nccl_env='$nccl_env' weight_transfer=$wt $*"
    sudo docker run -d --name bigbase-vllm --gpus all --ipc host --network host "${envs[@]}" \
        -v "$S/hf:/root/.cache/huggingface" -v "$ROOT/jinja-templates:/jinja-templates:ro" -v "$S:$S" \
        "${IMAGE:-halo:vllm-0.32.0}" "$model" "${args[@]}" "$@" >/dev/null
    wait_health "$name" bigbase-vllm
}

nccl_probe() {  # which NCCL setting lets vLLM start at TP=8 on this node: a tiny model, first passing config kept
    local cfgs=(
        "default|NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_P2P_LEVEL=NVL NCCL_SOCKET_IFNAME=^docker,veth|1"
        "no-weight-transfer|NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_P2P_LEVEL=NVL NCCL_SOCKET_IFNAME=^docker,veth|0"
        "no-nvls|NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_P2P_LEVEL=NVL NCCL_SOCKET_IFNAME=^docker,veth NCCL_NVLS_ENABLE=0|0"
        "lo|NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_SOCKET_IFNAME=lo NCCL_NVLS_ENABLE=0|0"
        "nccl-auto|NCCL_NVLS_ENABLE=0|0"
    )
    local c name env wt
    rm -f "$OUT/nccl.env"
    for c in "${cfgs[@]}"; do
        IFS='|' read -r name env wt <<< "$c"
        IMAGE="" TP=${PROBE_TP:-8} MEM=0.5 PARSER=""
        NCCL_ENV="$env" WEIGHT_TRANSFER="$wt" SERVE_TIMEOUT=600 \
            serve_docker "nccl-$name" Qwen/Qwen3-0.6B --max-model-len 4096 && ok=1 || ok=0
        echo "{\"config\":\"$name\",\"env\":\"$env\",\"weight_transfer\":$wt,\"tp\":${PROBE_TP:-8},\"ok\":$ok}" >> "$OUT/nccl-probe.jsonl"
        if [ "$ok" = 1 ]; then
            printf 'NCCL_ENV="%s"\nWEIGHT_TRANSFER=%s\n' "$env" "$wt" > "$OUT/nccl.env"
            log "nccl: $name passes at tp=${PROBE_TP:-8}"
            stop_server
            return 0
        fi
    done
    log "nccl: no configuration starts vLLM at tp=${PROBE_TP:-8}"
    return 1
}

serve() {  # serve KEY: Halo's vLLM image (or the Inkling 2 build) through docker-compose.vllm.yml, port 8000
    spec "$1"
    if curl -sf localhost:8000/v1/models 2>/dev/null | grep -q "\"id\":\"$HUB\""; then return 0; fi
    if [ -n "$SHIM" ]; then serve_shim "$1"; return; fi
    local extra="--max-model-len $MAXLEN --limit-mm-per-prompt.image 24 --revision $REV $EXTRA"
    [ -n "$TEMPLATE" ] && extra="$extra --chat-template /jinja-templates/$TEMPLATE"
    if [ "$TP" -gt 1 ]; then
        # shellcheck disable=SC2086  # extra is a list of flags
        serve_docker "$1" "$HUB" $extra
        return
    fi
    stop_server
    log "serve $1: $HUB@$REV image=${IMAGE:-halo:vllm-0.32.0} tp=$TP mem=$MEM args: $extra"
    HALO_SCRATCH="$S" HF_HOME="$S/hf" VLLM_IMAGE="${IMAGE:-halo:vllm-0.32.0}" VLLM_MODEL="$HUB" VLLM_TP="$TP" \
    VLLM_CUDA_DEVICES="$(seq -s, 0 $(( TP - 1 )))" VLLM_GPU_MEM="$MEM" VLLM_TOOL_CALLING_FLAGS= \
    VLLM_REASONING_PARSER="$PARSER" VLLM_EXTRA_ARGS="$extra" \
        sudo -E docker compose -f docker-compose.vllm.yml up -d vllm-server 2>&1 | tail -1
    local t0
    t0=$(date +%s)
    until curl -sf localhost:8000/health >/dev/null; do
        sleep 10
        local cid restarts
        cid=$(sudo HALO_SCRATCH="$S" docker compose -f docker-compose.vllm.yml ps -aq vllm-server 2>/dev/null | head -1)
        restarts=$(sudo docker inspect -f '{{.RestartCount}}' "$cid" 2>/dev/null || echo 0)
        # compose restarts a crashed server forever: one restart means the load itself failed
        if [ "${restarts:-0}" -ge 1 ] || [ $(( $(date +%s) - t0 )) -gt "${SERVE_TIMEOUT:-2400}" ]; then
            sudo HALO_SCRATCH="$S" docker compose -f docker-compose.vllm.yml logs vllm-server > "$OUT/serve-$1.fail.log" 2>&1
            log "serve $1: FAILED after $(( $(date +%s) - t0 ))s (log: $OUT/serve-$1.fail.log)"
            stop_server
            return 1
        fi
    done
    sudo HALO_SCRATCH="$S" docker compose -f docker-compose.vllm.yml logs vllm-server > "$OUT/serve-$1.log" 2>&1 || true
    log "serve $1: ready after $(( $(date +%s) - t0 ))s"
}

smoke() {  # smoke KEY: one image request through the served template, thinking off (does the template take images?)
    spec "$1"
    record "smoke-$1" "${EXEC[@]}" python "$HERE/smoke.py" --model "$HUB" --out "$OUT/smoke-$1.json"
}

rollouts() {  # rollouts KEY SUITE ROWS CONTRACT
    local key="$1" suite="$2" rows="$3" contract="$4" res="$OUT/eval/$1/$2"
    spec "$key"
    grep -q run_done "$res.log" 2>/dev/null && { log "$key/$suite: done already"; return 0; }
    mkdir -p "$OUT/eval/$key"
    log "$key/$suite: $(wc -l < "$rows") rows x $SAMPLES"
    record "eval-$key-$suite" "${EXEC[@]}" bash -c "python abc-halo/baseline-sample/rollouts/rollouts.py \
        --rows '$rows' --samples $SAMPLES --model '$HUB' --contract-model '$HUB' --observation image \
        --training-config $contract --processes $PROCS --concurrency $CONC --keep-trajectories 100 \
        --request-timeout 600 --out '$res' > '$res.log' 2>&1"
    log "$key/$suite: $(tail -1 "$res.log")"
}

suite() {  # suite KEY SUITE (the model is served)
    local d="$OUT/data"
    case "$2" in
    main) rollouts "$1" main "$d/eval/eval.jsonl" "$PILOT_CONTRACT" ;;
    rungs2) rollouts "$1" rungs2 "$d/rungs2/eval.jsonl" "$PILOT_CONTRACT" ;;
    full) rollouts "$1" full "$d/full/eval.jsonl" "$RESET_CONTRACT" ;;
    main-c3) rollouts "$1" main-c3 "$d/eval/eval.jsonl" "$C3_CONTRACT" ;;
    main-sub)  # every 5th main row (20 rows; SAMPLES sets the group size): for a model served too slowly for the rest
        awk 'NR % 5 == 1' "$d/eval/eval.jsonl" > "$OUT/main-sub.jsonl"
        rollouts "$1" main-sub "$OUT/main-sub.jsonl" "$PILOT_CONTRACT" ;;
    *) echo "unknown suite $2"; exit 2 ;;
    esac
}

model() {  # model KEY SUITE...
    local key="$1"
    shift
    serve "$key" || return 1
    smoke "$key" || true
    for s in "$@"; do suite "$key" "$s"; done
}

percept() {  # percept KEY: percept's probe states/requests (deterministic), the swap variants asked of KEY, scored
    spec "$1"
    local p="$OUT/percept" P=abc-halo/baseline-sample/percept
    serve "$1"
    OUT="$p" bash "$P/run.sh" states requests
    OUT="$p" MODELS_ASK="$1=$HUB" VARIANTS="${PERCEPT_VARIANTS:-h-full h-prev h-donor h-grip h-grip-prev h-tgt q-off q-grip q-tgt}" bash "$P/run.sh" ask score
}

batch() {  # batch KEY...: rows, then each model on every suite in turn while the later models' weights download
    local k dpid
    data > "$OUT/data-bg.log" 2>&1 &   # rows build on CPU while the first model downloads
    dpid=$!
    fetch "$1"
    wait "$dpid" || { log "batch: data failed (see $OUT/data-bg.log)"; return 1; }
    ( for k in "${@:2}"; do fetch "$k"; touch "$OUT/fetched-$k"; done ) > "$OUT/fetch-bg.log" 2>&1 &
    touch "$OUT/fetched-$1"
    for k in "$@"; do
        until [ -f "$OUT/fetched-$k" ]; do sleep 30; done
        if ! model "$k" ${SUITES:-main rungs2 full}; then
            log "batch: $k could not be served (see $OUT/serve-$k.fail.log)"
            # A bf16 release that does not serve gets its official FP8 release next (recorded as its own key)
            case "$k" in qwen36-35b | flash-next)
                fetch "$k-fp8" && model "$k-fp8" ${SUITES:-main rungs2 full} || true ;;
            esac
        fi
    done
    wait
    stop_server
}

case "${1:?usage: run.sh data|fetch KEY...|batch KEY...|model KEY SUITE...|percept KEY|stop}" in
data) data ;;
batch) shift; batch "$@" ;;
fetch) shift; fetch "$@" ;;
serve) serve "$2" ;;
smoke) smoke "$2" ;;
model) shift; model "$@" ;;
percept) percept "$2" ;;
nccl) nccl_probe ;;
then) shift; for step in "$@"; do bash "$0" ${step//+/ }; done ;;   # then "percept+gemma4-26b" "batch+k1+k2": in order
stop) stop_server ;;
*) echo "unknown step $1"; exit 2 ;;
esac
