#!/usr/bin/env bash
# (Re)start Halo's own vLLM server (halo:vllm-0.32.0 through docker-compose.vllm.yml) on GPU $GPU, port 8000,
# and wait for /health. This is the server GRPO trains against (weight sync needs it).
#
#   bash abc-halo/infra/sky/serve_halo.sh Qwen/Qwen3.5-9B                       # text template
#   TEMPLATE=qwen3.5-native.jinja IMAGES=6 bash abc-halo/infra/sky/serve_halo.sh Qwen/Qwen3.5-9B   # image mode
#   LORA="abc-tuned=/path/in/scratch" bash abc-halo/infra/sky/serve_halo.sh Qwen/Qwen3.5-9B
#   VLLM_GPU_MEM=0.40 VLLM_ARGS="--max-num-seqs 128" bash abc-halo/infra/sky/serve_halo.sh Qwen/Qwen3.5-9B
#       # beside a trainer on one GPU: Qwen3.5's linear-attention layers need one Mamba cache block per
#       # sequence, so a small memory share also needs fewer sequences
#
# qwen3.5-reasoning-effort.jinja refuses image parts (400 "Unexpected item type in content"):
# image observations need qwen3.5-native.jinja.
set -euo pipefail
MODEL="$1"
S="$(bash abc-halo/infra/sky/scratch.sh)"
TEMPLATE="${TEMPLATE:-qwen3.5-reasoning-effort.jinja}"
case "$TEMPLATE" in */*) ;; *) TEMPLATE="qwen3/$TEMPLATE" ;; esac
EXTRA="--chat-template /jinja-templates/$TEMPLATE --max-model-len ${MAX_LEN:-32768} --limit-mm-per-prompt.image ${IMAGES:-2}"
[ -n "${REVISION:-}" ] && EXTRA="$EXTRA --revision $REVISION"
[ -n "${LORA:-}" ] && EXTRA="$EXTRA --enable-lora --max-lora-rank ${LORA_RANK:-32} --lora-modules $LORA"
[ -n "${VLLM_ARGS:-}" ] && EXTRA="$EXTRA $VLLM_ARGS"
export HALO_SCRATCH="$S" HF_HOME="$S/hf"
sudo -E docker compose -f docker-compose.vllm.yml down vllm-server >/dev/null 2>&1 || true
VLLM_MODEL="$MODEL" VLLM_CUDA_DEVICES="${GPU:-1}" VLLM_GPU_MEM="${VLLM_GPU_MEM:-0.85}" VLLM_TOOL_CALLING_FLAGS= \
VLLM_REASONING_PARSER="${VLLM_REASONING_PARSER:-qwen3}" VLLM_EXTRA_ARGS="$EXTRA" \
  sudo -E docker compose -f docker-compose.vllm.yml up -d vllm-server 2>&1 | tail -1
T0=$(date +%s)
until curl -sf localhost:8000/health >/dev/null; do
    sleep 3
    if [ $(( $(date +%s) - T0 )) -gt 900 ]; then
        echo "timeout"; sudo docker compose -f docker-compose.vllm.yml logs --tail 40 vllm-server; exit 1
    fi
done
echo "served model=$MODEL template=$TEMPLATE after=$(( $(date +%s) - T0 ))s url=http://127.0.0.1:8000/v1"
