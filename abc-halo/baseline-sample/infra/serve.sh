#!/usr/bin/env bash
# Serve one candidate model with stock vLLM on the abc-pilot VM (1x L4 24 GB), port 8000, and wait until it answers.
#
#   bash baseline-sample/infra/serve.sh Qwen/Qwen3.5-4B          # bf16
#   bash baseline-sample/infra/serve.sh Qwen/Qwen3.5-9B fp8      # 9B bf16 (19.3 GB) leaves no KV room on 24 GB
#
# The Hub chat template renders our text conversations byte-identically to the training template
# (jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja, checked on Qwen3.5-2B/4B/9B with thinking off) and,
# unlike it, renders image parts, so one server serves both observation modes.
# Log: ~/vllm-<model>.log. Stops any server already on the port first.
set -euo pipefail

MODEL="$1"
QUANT="${2:-none}"
PORT="${PORT:-8000}"
GPU="${GPU:-0}"                # CUDA device for this server; a second model goes on GPU=1 PORT=8001
MEM="${MEM:-0.92}"             # gpu-memory-utilization; leave room when simulators render by EGL on this GPU
MAX_LEN="${MAX_LEN:-32768}"
LOG="$HOME/vllm-$(echo "$MODEL" | tr '/' '_')-$PORT.log"

pkill -f -- "--port $PORT" || true
while curl -s "localhost:$PORT/v1/models" >/dev/null 2>&1; do sleep 2; done

ARGS=(--host 127.0.0.1 --port "$PORT" --served-model-name "$MODEL" --max-model-len "$MAX_LEN"
      --gpu-memory-utilization "$MEM" --enable-prefix-caching
      --limit-mm-per-prompt '{"image": 8, "video": 0}')
case "$MODEL" in Qwen/Qwen3.5*) ARGS+=(--reasoning-parser qwen3) ;; esac
if [ "$QUANT" = "fp8" ]; then ARGS+=(--quantization fp8); fi

CUDA_VISIBLE_DEVICES="$GPU" nohup ~/vllm-env/bin/vllm serve "$MODEL" "${ARGS[@]}" > "$LOG" 2>&1 &
for _ in $(seq 1 180); do
    if curl -s "localhost:$PORT/v1/models" | grep -q "$MODEL"; then
        echo "served model=$MODEL quant=$QUANT log=$LOG"
        exit 0
    fi
    if ! pgrep -f -- "--port $PORT" >/dev/null; then tail -40 "$LOG"; exit 1; fi
    sleep 5
done
echo "timeout waiting for $MODEL"; tail -40 "$LOG"; exit 1
