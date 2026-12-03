#!/usr/bin/env bash
# Serve one model with stock vLLM (~/vllm-env, host_setup.sh gpu) on 127.0.0.1:$PORT and wait until it answers.
#
#   bash abc-halo/infra/sky/serve_vllm.sh Qwen/Qwen3.5-2B
#   REVISION=c2022362... bash abc-halo/infra/sky/serve_vllm.sh Qwen/Qwen3.5-9B fp8         # 9B on a 24 GB L4
#   LORA="abc-tuned=<hf-repo-or-path>" bash abc-halo/infra/sky/serve_vllm.sh Qwen/Qwen3.5-9B
#
# The Hub chat template renders our text conversations byte-identically to the training template
# (jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja, thinking off) and also renders image parts.
# Log: ~/vllm-<port>.log. Stops a server already on the port first.
set -euo pipefail
MODEL="$1"
QUANT="${2:-none}"
PORT="${PORT:-8000}"
GPU="${GPU:-0}"
MEM="${MEM:-0.85}"            # leave room when simulators render by EGL on the same GPU
MAX_LEN="${MAX_LEN:-32768}"
LOG="$HOME/vllm-$PORT.log"

pkill -f -- "--port $PORT" || true
while curl -s "localhost:$PORT/v1/models" >/dev/null 2>&1; do sleep 2; done

ARGS=(--host 127.0.0.1 --port "$PORT" --served-model-name "$MODEL" --max-model-len "$MAX_LEN"
      --gpu-memory-utilization "$MEM" --enable-prefix-caching
      --limit-mm-per-prompt '{"image": 8, "video": 0}')
[ -n "${REVISION:-}" ] && ARGS+=(--revision "$REVISION")
case "$MODEL" in Qwen/Qwen3.5*) ARGS+=(--reasoning-parser qwen3) ;; esac
[ "$QUANT" = fp8 ] && ARGS+=(--quantization fp8)
if [ -n "${LORA:-}" ]; then
    ARGS+=(--enable-lora --max-lora-rank "${LORA_RANK:-32}" --lora-modules "$LORA")
fi

CUDA_VISIBLE_DEVICES="$GPU" nohup "$HOME/vllm-env/bin/vllm" serve "$MODEL" "${ARGS[@]}" > "$LOG" 2>&1 &
for _ in $(seq 1 240); do
    if curl -s "localhost:$PORT/v1/models" | grep -q "$MODEL"; then
        echo "served model=$MODEL revision=${REVISION:-main} quant=$QUANT lora=${LORA:-none} url=http://127.0.0.1:$PORT/v1 log=$LOG"
        exit 0
    fi
    if ! pgrep -f -- "--port $PORT" >/dev/null; then tail -40 "$LOG"; exit 1; fi
    sleep 5
done
echo "timeout waiting for $MODEL"; tail -40 "$LOG"; exit 1
