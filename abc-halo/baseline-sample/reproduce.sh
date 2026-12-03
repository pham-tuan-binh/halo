#!/usr/bin/env bash
# Reproduce one model's row of scores.md: pointing probe, closed-loop rollouts (text and image), score table.
# Run from abc-halo/ on a host with the simulator (ABC_ROOT) and Halo importable (PY, default ~/halo-env/bin/python):
#
#   bash baseline-sample/reproduce.sh Qwen/Qwen3.5-2B                  # served locally by vLLM on :8000 (infra/serve.sh)
#   OPENROUTER=1 bash baseline-sample/reproduce.sh qwen/qwen3.5-9b      # OpenRouter; needs OPENROUTER_API_KEY in the env
#
# Writes probe/results/<model>/, rollouts/results/<run>/ and regenerates scores.json / scores.md.
# Defaults are the study's: 197 probe scenes (seeds 40000+), rollout rows core3 (6 groups of 8, seeds 50000+, mild).
set -euo pipefail

MODEL="$1"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-$HOME/halo-env/bin/python}"
WORK="${WORK:-$HOME/baseline-work}"
SLUG="$(echo "$MODEL" | tr '/' '_')"
export ABC_ROOT="${ABC_ROOT:-$HOME/abc}" MUJOCO_GL="${MUJOCO_GL:-egl}"
# CPU rendering: simulators beside a vLLM server must not share its GPU memory (see README, Q4).
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}"
export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
mkdir -p "$WORK/rows"

[ -f "$WORK/scenes/scenes.jsonl" ] || "$PY" "$HERE/probe/probe_scenes.py" --out "$WORK/scenes" --processes 16
[ -f "$WORK/rows/core3.jsonl" ] || "$PY" "$HERE/rollouts/make_rows.py" --screen --groups 2 \
    --tasks handover.reach_above grab_from_clutter.reach handover --out "$WORK/rows/core3.jsonl"

if [ "${OPENROUTER:-0}" = "1" ]; then
    "$PY" "$HERE/probe/probe_query.py" --openrouter --scenes "$WORK/scenes" --model "$MODEL" \
        --sizes 640x480 320x240 --concurrency 12 --out "$HERE/probe/results/$SLUG"
    for obs in text image; do
        bash "$HERE/openrouter/rollouts.sh" "$MODEL" "$WORK/rows/core3.jsonl" "$obs" "$HERE/rollouts/results/core3-$obs-$SLUG" \
            --samples 8 --processes 8 --concurrency 4
    done
else
    "$PY" "$HERE/probe/probe_query.py" --scenes "$WORK/scenes" --model "$MODEL" --concurrency 64 \
        --out "$HERE/probe/results/$SLUG"
    for obs in text image; do
        "$PY" "$HERE/rollouts/rollouts.py" --rows "$WORK/rows/core3.jsonl" --samples 8 --model "$MODEL" \
            --observation "$obs" --request-timeout 1200 --processes 8 --concurrency 4 \
            --out "$HERE/rollouts/results/core3-$obs-$SLUG"
    done
fi
python3 "$HERE/scores.py"
