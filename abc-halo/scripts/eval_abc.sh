#!/usr/bin/env bash
# Score one served model on fresh ABC-Sim eval items, in one command. Run from the Halo checkout root after
# `bash abc-halo/scripts/install_runtime.sh`, with the model behind an OpenAI-compatible endpoint (vLLM):
#
#   bash abc-halo/scripts/eval_abc.sh http://localhost:8000/v1 Qwen/Qwen3.5-4B            # base model
#   bash abc-halo/scripts/eval_abc.sh http://localhost:8000/v1 <tuned-model> 7 100         # generator seed 7, 100 rows
#
# Writes <out>/data/eval.jsonl (screened, seeds 10000-19999) and <out>/results.json, outside the repository.
# The score is the mean settled improvement over the reset state; success@1 is the native success flag.
set -euo pipefail

BASE_URL="$1"
MODEL="$2"
GENERATOR_SEED="${3:-0}"
ROWS="${4:-100}"
OUT="${ABC_EVAL_OUT:-/tmp/abc-eval-seed${GENERATOR_SEED}}"
OBSERVATION="${ABC_OBSERVATION:-text}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"

"$PYTHON" "$HERE/scripts/make_dataset.py" --out "$OUT/data" --splits eval \
    --eval-rows "$ROWS" --generator-seed "$GENERATOR_SEED" --screen
# The training config fixes the rollout contract (thinking off, token caps, temperature) for base and tuned alike.
"$PYTHON" "$HERE/eval_abc.py" --training_config "${ABC_TRAINING_CONFIG:-$HERE/configs/grpo-abc-text.yaml}" \
    --dataset "$OUT/data/eval.jsonl" \
    --context_fields task seed perturbation sdk_profile max_physics_steps --group_by task \
    --base_url "$BASE_URL" --model "$MODEL" --num_examples 0 --num_samples 1 \
    --env_kwargs "{\"observation\": \"$OBSERVATION\"}" --max_workers "${ABC_EVAL_WORKERS:-4}" \
    --output_path "$OUT/results.json" --save_trajectories "$OUT/trajectories.jsonl"
echo "results=$OUT/results.json"
