#!/usr/bin/env bash
# Image GRPO smoke on Gemma-4-26B-A4B (agent gemma-grpo): does environmental GRPO train on abc_code image rows, do the
# images reach the model, does the weight sync reach the server, what memory, step time and GPU layout does it need.
# On a 4x H100 VM from gemma-grpo.sky.yaml (container abc-halo, Halo's vLLM image), from the checkout root:
#
#   bash abc-halo/experiments/gemma-grpo/run.sh fetch      # pinned weights into $S/hf
#   bash abc-halo/experiments/gemma-grpo/run.sh data       # 48 train rows (reach_above / reach, aided and unaided)
#   bash abc-halo/experiments/gemma-grpo/run.sh tests      # the CPU tests of the patch and the conventions, in the image
#   bash abc-halo/experiments/gemma-grpo/run.sh probe      # serve on GPU 3; image_probe.py on GPU 0
#   bash abc-halo/experiments/gemma-grpo/run.sh train N    # N trainer GPUs (0..N-1, torchrun, ZeRO-3 above 1) + the
#                                                          # server on GPU 3; STEPS (3) steps of the config
#
# Config configs/grpo-gemma4-image-smoke.yaml (contract v3); TRAIN_ARGS adds --key=value overrides. While training,
# GPU memory is sampled every 2 s into $OUT/<run>.gpu.csv and the served log-probs every 10 s into
# $OUT/<run>.sync.jsonl (sync_watch.py). Every step appends one line to $OUT/record.jsonl (step, commit, start,
# seconds, rc).
set -euo pipefail
ROOT="$(pwd)"
[ -f "$ROOT/abc-halo/run.py" ] || { echo "run from the checkout root"; exit 2; }
HERE=abc-halo/experiments/gemma-grpo
S="$(bash abc-halo/infra/sky/scratch.sh)"
OUT="${OUT:-$S/abc-runs/gemma-grpo}"
CONFIG=abc-halo/configs/grpo-gemma4-image-smoke.yaml
HUB=google/gemma-4-26B-A4B-it REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
TEMPLATE=abc-halo/templates/gemma4-image-nothink.jinja
SERVER_GPU="${SERVER_GPU:-3}" STEPS="${STEPS:-3}"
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
    log "fetch $HUB@$REV"
    record fetch "${EXEC[@]}" bash -c "hf download $HUB --revision $REV --cache-dir $S/hf/hub --quiet >/dev/null"
}

data() {
    [ -s "$OUT/data/train.jsonl" ] && { log "data: done already"; return 0; }
    log "data: 48 train rows, generator seed 1631"
    record data "${EXEC[@]}" python abc-halo/scripts/make_dataset.py --out "$OUT/data" --splits train \
        --generator-seed 1631 --train-rows 48 --rung-mix reach_above=0.5,reach=0.5 \
        --sdk-profile-mix minimal_v2=0.5,minimal_v2_unaided=0.5 --screen
}

tests() {
    log "tests: patch CPU tests and conventions in the image"
    record tests-patch "${EXEC[@]}" python -m pytest -m cpu -q -p no:cacheprovider tests/cpu/grpo/test_env_image_rows.py \
        tests/cpu/environments/test_image_observations.py > "$OUT/tests-patch.log" 2>&1 || true
    record tests-conventions "${EXEC[@]}" python -m pytest -m cpu -q -p no:cacheprovider tests/cpu/conventions \
        > "$OUT/tests-conventions.log" 2>&1 || true
    log "tests: patch $(tail -1 "$OUT/tests-patch.log"); conventions $(tail -1 "$OUT/tests-conventions.log")"
}

stop_server() {
    sudo HALO_SCRATCH="$S" docker compose -f docker-compose.vllm.yml down vllm-server >/dev/null 2>&1 || true
}

serve() {  # Halo's vLLM image on SERVER_GPU, port 8000, the model's template from a copy on scratch (mounted there)
    local tpl="$S/templates/$(basename "$TEMPLATE")" t0
    mkdir -p "$S/templates" && cp "$TEMPLATE" "$tpl"
    stop_server
    local extra="--chat-template $tpl --max-model-len 32768 --limit-mm-per-prompt.image 24 --revision $REV"
    log "serve $HUB on GPU $SERVER_GPU: $extra"
    # The GCP image exports NCCL_NET=gIB; sudo -E would carry it past the compose's Socket default, and a server on
    # another NCCL transport than the trainer's refuses the weight-sync group ("invalid usage").
    HALO_SCRATCH="$S" HF_HOME="$S/hf" VLLM_MODEL="$HUB" VLLM_CUDA_DEVICES="$SERVER_GPU" VLLM_GPU_MEM=0.90 \
    VLLM_TOOL_CALLING_FLAGS= VLLM_REASONING_PARSER= VLLM_EXTRA_ARGS="$extra" NCCL_NET=Socket \
        sudo -E docker compose -f docker-compose.vllm.yml up -d vllm-server 2>&1 | tail -1
    t0=$(date +%s)
    until curl -sf localhost:8000/health >/dev/null; do
        sleep 5
        if [ $(( $(date +%s) - t0 )) -gt 1200 ]; then
            sudo docker compose -f docker-compose.vllm.yml logs --tail 80 vllm-server > "$OUT/serve.fail.log" 2>&1
            log "serve: FAILED (log: $OUT/serve.fail.log)"; return 1
        fi
    done
    log "serve: ready after $(( $(date +%s) - t0 ))s"
}

probe() {
    data
    curl -sf localhost:8000/health >/dev/null || serve
    log "probe: image_probe.py on GPU 0, 8 rows"
    record probe sudo docker exec -w /workspace -e CUDA_VISIBLE_DEVICES=0 abc-halo \
        python "$HERE/image_probe.py" --config "$CONFIG" --rows "$OUT/data/train.jsonl" --n 8 \
        --out "$OUT/probe.json" > "$OUT/probe.log" 2>&1
    log "probe: $(tail -1 "$OUT/probe.log")"
}

train() {  # train N
    local n="${1:?train N}" run="train-$1" gpus cfg sampler watcher rc=0
    run="${RUN:-$run}"
    local dir="$OUT/$run" done_flag="$OUT/$run.done"
    cfg="$OUT/$run.yaml"
    data
    python3 abc-halo/experiments/grpo-pilot/train_config.py "$CONFIG" "$cfg" --rows "$OUT/data/train.jsonl" \
        --trainers "$n" --groups 2
    curl -sf localhost:8000/health >/dev/null || serve
    gpus=$(seq -s, 0 $((n - 1)))
    local layout=""; [ "$n" -gt 1 ] && layout="--fsdp_reshard_after_forward=true"
    rm -f "$done_flag"
    nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader -lms 2000 > "$OUT/$run.gpu.csv" &
    sampler=$!
    python3 "$HERE/sync_watch.py" --out "$OUT/$run.sync.jsonl" --until "$done_flag" &
    watcher=$!
    log "train $run: gpus $gpus, server GPU $SERVER_GPU, $STEPS steps $layout ${TRAIN_ARGS:-}"
    # shellcheck disable=SC2086  # layout and TRAIN_ARGS are lists of --key=value flags
    record "$run" sudo docker exec -w /workspace -e ABC_RL_PROFILE=render_lite -e CUDA_VISIBLE_DEVICES="$gpus" \
        -e DIST_NCCL_TIMEOUT_MINUTES=60 -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket \
        -e "NCCL_SOCKET_IFNAME=^docker,veth" -e NCCL_DEBUG=WARN abc-halo \
        torchrun --nproc_per_node="$n" abc-halo/train_abc_grpo.py "$cfg" --output_dir="$dir" --max_steps="$STEPS" \
        $layout ${TRAIN_ARGS:-} > "$dir.log" 2>&1 || rc=$?
    touch "$done_flag"
    kill "$sampler" 2>/dev/null || true
    wait "$watcher" 2>/dev/null || true
    log "train $run: exit $rc; peak MiB per GPU: $(python3 - "$OUT/$run.gpu.csv" <<'PY'
import collections, sys
peak = collections.defaultdict(int)
for line in open(sys.argv[1]):
    _, gpu, used = [x.strip() for x in line.split(",")]
    peak[gpu] = max(peak[gpu], int(used.split()[0]))
print(dict(sorted(peak.items())))
PY
)"
    # A trainer left hung by an OOM holds its GPUs: clear it before the next layout.
    sudo docker exec abc-halo pkill -f train_abc_grpo.py 2>/dev/null || true
    return "$rc"
}

case "${1:?usage: run.sh fetch|data|tests|probe|train N|serve|stop}" in
fetch) fetch ;;
data) data ;;
tests) tests ;;
probe) probe ;;
train) train "${2:-1}" ;;
serve) serve ;;
stop) stop_server ;;
*) echo "unknown step $1"; exit 2 ;;
esac
