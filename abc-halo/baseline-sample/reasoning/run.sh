#!/usr/bin/env bash
# Reasoning OFF vs ON, paired: the same model, rows, seeds, contract (v3, unaided) and caps; only the reasoning switch
# differs. On a VM from reasoning.sky.yaml (1x H100), from the checkout root:
#
#   bash abc-halo/baseline-sample/reasoning/run.sh all gemma4-26b         # everything below for one model, in order
#   bash abc-halo/baseline-sample/reasoning/run.sh contracts              # off.yaml / on.yaml from signal-v3.yaml
#   bash abc-halo/baseline-sample/reasoning/run.sh probe gemma4-26b on    # percept's check-turn probe, one mode
#   bash abc-halo/baseline-sample/reasoning/run.sh loop gemma4-26b on main rungs2   # closed loop, one mode
#   bash abc-halo/baseline-sample/reasoning/run.sh adapter                # smoke27's Gemma step2678, merged: probe off/on
#
# Contracts (contracts()): both = signal-v3.yaml (all images kept, no turn count, T 0.7, 7 turns, unaided rows) with
# the caps raised so reasoning is not cut: rollout_max_tokens 1536 -> 8192 a turn, rollout_max_episode_tokens
# 15000 -> 48000; served context 65,536. on = off + rollout_thinking: true, environment_kwargs.reasoning_effort: medium
# (Halo sends it as the request's top-level level; the server sets the template's enable_thinking from it; Halo
# refuses enable_thinking in rollout_chat_template_kwargs) and rollout_chat_template_kwargs {preserve_thinking: false}
# (no reasoning is carried between turns, carry_reasoning off; Halo's advice for such runs).
# Models: experiments/smoke27/models.sh's rows (the templates the team trains and serves with): Gemma serves
# abc-halo/templates/gemma4-image-nothink.jinja with no reasoning parser when off (smoke27's eval setup exactly) and
# vLLM's gemma4 parser when on; Qwen3.8-27B serves qwen3.5-native.jinja with the qwen3 parser in both modes.
# Rows: the warm-start rows (warmstart/run.sh data; sha256 = bigbase/rows.sha256): main = reach seed 1602 x 100,
# rungs2 = touch/grasp_lift seed 1603 x 32; SAMPLES (8) per row. Probe: percept's states (states.py, 64 scenes x 12,
# seed 0, training pairs excluded) and requests (build_requests.py under signal-v3.yaml), as warmstart's `swap`;
# VARIANTS (h-full h-donor h-prev h-redact q-off).
# Every step appends {step, commit, start, seconds, rc} to $OUT/record.jsonl.
set -euo pipefail
ROOT="$(pwd)"
[ -f "$ROOT/abc-halo/run.py" ] || { echo "run from the checkout root"; exit 2; }
S="$(bash abc-halo/infra/sky/scratch.sh)"
OUT="${OUT:-$S/abc-runs/reasoning}"
HERE=abc-halo/baseline-sample/reasoning
P=abc-halo/baseline-sample/percept
BASE_CONTRACT=abc-halo/baseline-sample/signal/configs/signal-v3.yaml
PROCS="${PROCS:-8}" CONC="${CONC:-6}" SAMPLES="${SAMPLES:-8}"
VARIANTS="${VARIANTS:-h-full h-donor h-prev h-redact q-off}"
MAXLEN="${MAXLEN:-65536}"
# shellcheck source=../../experiments/smoke27/models.sh
source abc-halo/experiments/smoke27/models.sh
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

contracts() {
    mkdir -p "$OUT/contracts"
    python3 - "$BASE_CONTRACT" "$OUT/contracts" <<'PY'
import re, sys
src, out = sys.argv[1:]
text = open(src).read()
def sub(t, key, value):
    t, n = re.subn(rf"^{key}:.*$", f"{key}: {value}", t, flags=re.M)
    assert n == 1, key
    return t
off = sub(text, "rollout_max_tokens", "8192   # reasoning study: raised from 1536 so reasoning is not cut")
off = sub(off, "rollout_max_episode_tokens", "48000   # reasoning study: raised from 15000")
on = sub(off, "rollout_thinking", "true   # reasoning study: ON")
on, n = re.subn(r"^environment_kwargs:\n", "environment_kwargs:\n  reasoning_effort: medium   # reasoning study: the "
                "level the request carries; the server turns thinking on from it\n", on, flags=re.M)
assert n == 1
on += "rollout_chat_template_kwargs: {preserve_thinking: false}   # reasoning study: no reasoning carried\n"
open(f"{out}/off.yaml", "w").write(off)
open(f"{out}/on.yaml", "w").write(on)
PY
    diff "$OUT/contracts/off.yaml" "$OUT/contracts/on.yaml" || true
}

data() {  # the warm-start rows, checked against bigbase's recorded sha256
    OUT="$OUT" bash abc-halo/baseline-sample/warmstart/run.sh data >/dev/null
    (cd "$OUT/data" && sha256sum -c "$ROOT/abc-halo/baseline-sample/bigbase/rows.sha256")
}

states() {  # percept's probe states and requests under contract v3, as warmstart's `swap` builds them
    local st="$OUT/probe/states"
    [ -s "$st/requests.jsonl" ] && return 0
    mkdir -p "$OUT/probe"
    [ -d "$st/scenes" ] || record states "${EXEC[@]}" bash -c "python $P/states.py --out '$st' --scenes 64 \
        --per-scene 12 --workers ${SW:-16} --exclude $P/used_pairs.json > '$OUT/probe/states.log' 2>&1"
    record requests "${EXEC[@]}" bash -c "python $P/build_requests.py --states '$st' --contract $BASE_CONTRACT \
        > '$OUT/probe/requests.log' 2>&1"
    log "states: $(tail -1 "$OUT/probe/requests.log")"
}

stop_server() { sudo HALO_SCRATCH="$S" docker compose -f docker-compose.vllm.yml down vllm-server >/dev/null 2>&1 || true; }

serve() {  # serve KEY MODE [MODEL_PATH]: Halo's vLLM image on GPU 0, the model row's template; Gemma's parser by mode
    local key="$1" mode="$2" model="${3:-}" parser rev tpl t0 cid restarts
    model_spec "$key"
    parser="$PARSER"
    [ "$key" = gemma4-26b ] && [ "$mode" = on ] && parser=gemma4
    rev="--revision $REV"
    [ -n "$model" ] && rev="" || model="$HUB"
    SERVED="$model"
    tpl="$S/templates/$(basename "$TEMPLATE")"
    mkdir -p "$S/templates" && cp "$TEMPLATE" "$tpl"
    if [ "$(cat "$OUT/serving" 2>/dev/null)" = "$model|$parser" ] && curl -sf localhost:8000/health >/dev/null; then
        return 0
    fi
    stop_server
    log "serve $key/$mode: $model parser='${parser}' template=$TEMPLATE"
    HALO_SCRATCH="$S" HF_HOME="$S/hf" VLLM_MODEL="$model" VLLM_CUDA_DEVICES=0 VLLM_GPU_MEM="$MEM" \
    VLLM_TOOL_CALLING_FLAGS= VLLM_REASONING_PARSER="$parser" \
    VLLM_EXTRA_ARGS="--chat-template $tpl --max-model-len $MAXLEN --limit-mm-per-prompt.image 24 $rev $SERVE" \
        sudo -E docker compose -f docker-compose.vllm.yml up -d vllm-server 2>&1 | tail -1
    t0=$(date +%s)
    until curl -sf localhost:8000/health >/dev/null; do
        sleep 10
        cid=$(sudo HALO_SCRATCH="$S" docker compose -f docker-compose.vllm.yml ps -aq vllm-server 2>/dev/null | head -1)
        restarts=$(sudo docker inspect -f '{{.RestartCount}}' "$cid" 2>/dev/null || echo 0)
        # compose restarts a crashed server forever: one restart means the load itself failed
        if [ "${restarts:-0}" -ge 1 ] || [ $(( $(date +%s) - t0 )) -gt 2400 ]; then
            sudo HALO_SCRATCH="$S" docker compose -f docker-compose.vllm.yml logs vllm-server > "$OUT/serve-$key-$mode.fail.log" 2>&1
            log "serve $key/$mode: FAILED (log: $OUT/serve-$key-$mode.fail.log)"
            stop_server
            return 1
        fi
    done
    echo "$model|$parser" > "$OUT/serving"
    log "serve $key/$mode: ready after $(( $(date +%s) - t0 ))s"
}

ask() {  # ask NAME MODE OUTFILE [extra probe_ask flags]: the served model answers the probe requests under MODE
    local name="$1" mode="$2" out="$3"
    shift 3
    record "ask-$name-$mode" "${EXEC[@]}" bash -c "python $HERE/probe_ask.py --requests '$OUT/probe/states/requests.jsonl' \
        --model '$name-$mode=$SERVED' --contract '$OUT/contracts/$mode.yaml' --out '$out' $* \
        >> '$OUT/probe/ask-$name-$mode.log' 2>&1"
    log "ask $name/$mode: $(tail -1 "$OUT/probe/ask-$name-$mode.log")"
}

smoke() {  # smoke NAME MODE: three probe requests; shows whether reasoning comes back apart from the content
    local f="$OUT/probe/smoke-$1-$2.jsonl"
    rm -f "$f"
    ask "$1" "$2" "$f" --variants q-off --concurrency 3 --limit 3 || true
    python3 - "$f" <<'PY' | tee -a "$OUT/run.log"
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    print("smoke", r["model"], "finish", r.get("finish_reason"), "tokens", r.get("completion_tokens"),
          "| content:", repr((r.get("reply") or "")[:160]), "| reasoning:", repr((r.get("reasoning") or "")[:160]),
          "| error:", r.get("error"))
PY
}

probe() {  # probe KEY MODE [NAME MODEL_PATH]
    local key="$1" mode="$2" name="${3:-$1}" model="${4:-}"
    states
    serve "$key" "$mode" "$model"
    smoke "$name" "$mode"
    # shellcheck disable=SC2086  # VARIANTS is a list
    ask "$name" "$mode" "$OUT/probe/replies-$name-$mode.jsonl" --variants $VARIANTS
}

loop() {  # loop KEY MODE SUITE...: closed-loop rollouts, rollouts.py under the MODE contract
    local key="$1" mode="$2" suite rows res
    shift 2
    model_spec "$key"
    serve "$key" "$mode"
    for suite in "$@"; do
        case "$suite" in
        main) rows="$OUT/data/eval/eval.jsonl" ;;
        rungs2) rows="$OUT/data/rungs2/eval.jsonl" ;;
        *) echo "unknown suite $suite"; exit 2 ;;
        esac
        res="$OUT/eval/$key-$mode/$suite"
        grep -q run_done "$res.log" 2>/dev/null && { log "$key-$mode/$suite: done already"; continue; }
        mkdir -p "$OUT/eval/$key-$mode"
        log "$key-$mode/$suite: $(wc -l < "$rows") rows x $SAMPLES"
        record "eval-$key-$mode-$suite" "${EXEC[@]}" bash -c "python abc-halo/baseline-sample/rollouts/rollouts.py \
            --rows '$rows' --samples $SAMPLES --model '$SERVED' --contract-model '$HUB' --observation image \
            --training-config '$OUT/contracts/$mode.yaml' --processes $PROCS --concurrency $CONC \
            --keep-trajectories 100 --request-timeout 1800 --out '$res' > '$res.log' 2>&1"
        log "$key-$mode/$suite: $(tail -1 "$res.log")"
    done
}

score() {  # percept's scorer over every reply file of the probe
    cat "$OUT"/probe/replies-*-o*.jsonl > "$OUT/probe/replies.jsonl"
    record score "${EXEC[@]}" bash -c "python $P/score.py --replies '$OUT/probe/replies.jsonl' --states '$OUT/probe/states' \
        --out '$OUT/probe/probe.json' > '$OUT/probe/score.log' 2>&1"
    log "score: $(tail -1 "$OUT/probe/score.log")"
}

tokens() {  # tokens KEY: reasoning length in the model's tokens, every run and reply file of KEY
    model_spec "$1"
    local eps reps family="${1%%[0-9.]*}"   # gemma / qwen: the replies this tokenizer counts (step2678 is Gemma)
    eps=$(ls "$OUT"/eval/"$1"-*/*/episodes.jsonl 2>/dev/null | tr '\n' ' ')
    reps=$(ls "$OUT"/probe/replies-"$family"*-o*.jsonl 2>/dev/null | tr '\n' ' ')
    record "tokens-$1" "${EXEC[@]}" python "$HERE/count_tokens.py" --tokenizer "$HUB" --revision "$REV" \
        --episodes $eps --replies $reps --out "$OUT/tokens-$1.json" > /dev/null
}

adapter() {  # smoke27's Gemma step2678 (trained with reasoning off): merged by gemma-warm's own merge, probe off/on
    local gw="$OUT/gw"
    model_spec gemma4-26b
    if [ ! -f "$gw/merged/step2678/config.json" ]; then
        mkdir -p "$gw/adapters/step2678" && cp -r "$HOME/adapters/step2678/." "$gw/adapters/step2678/"
        stop_server
        record merge-step2678 env OUT="$gw" bash abc-halo/experiments/gemma-warm/run.sh merge step2678
    fi
    # gemma-warm's merge writes the processor after the weights; make sure it is there (the server needs it)
    if [ ! -f "$gw/merged/step2678/processor_config.json" ] && [ ! -f "$gw/merged/step2678/preprocessor_config.json" ]; then
        "${EXEC[@]}" python -c "import sys; from transformers import AutoProcessor; \
AutoProcessor.from_pretrained('$HUB', revision='$REV').save_pretrained(sys.argv[1])" "$gw/merged/step2678"
    fi
    # The swap pair only (h-full vs h-donor): ON replies run ~1,500-2,000 tokens, all five variants would take > 1 h
    VARIANTS="${ADAPTER_VARIANTS:-h-full h-donor}" probe gemma4-26b off gemma-step2678 "$gw/merged/step2678"
    VARIANTS="${ADAPTER_VARIANTS:-h-full h-donor}" probe gemma4-26b on gemma-step2678 "$gw/merged/step2678"
}

all() {  # all KEY: contracts, rows, probe off/on, closed loop off/on, token counts
    local key="$1"
    contracts
    data
    probe "$key" off
    loop "$key" off main rungs2
    probe "$key" on
    loop "$key" on main rungs2
    tokens "$key"
}

case "${1:?usage: run.sh all KEY | contracts | data | states | probe KEY MODE | loop KEY MODE SUITE... | adapter | score | tokens KEY}" in
contracts) contracts ;;
data) data ;;
states) states ;;
probe) shift; probe "$@" ;;
loop) shift; loop "$@" ;;
adapter) adapter ;;
score) score ;;
tokens) tokens "$2" ;;
all) all "$2" ;;
then) shift; for step in "$@"; do bash "$0" ${step//+/ }; done ;;   # then "all+gemma4-26b" "adapter": in order
stop) stop_server ;;
*) echo "unknown step $1"; exit 2 ;;
esac
