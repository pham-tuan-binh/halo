#!/usr/bin/env bash
# Run the reset-state study on a GPU VM (infra/sky/gpu.sky.yaml; Qwen3.5-9B served on :8000 by
# infra/sky/serve_vllm.sh or baseline-sample/infra/serve.sh),
# the frozen rollout contract (signal-v2-frozen.yaml: T=0.7, 7 turns, 15k-token episodes),
# groups of 8 on baseline-sample/resets/rows/<rows>.jsonl, in one SDK profile.
#
#   bash baseline-sample/resets/run_study.sh minimal_v2 study            # aided (painted fingers, marker_position)
#   CODE=~/code bash baseline-sample/resets/run_study.sh minimal_v2_unaided study   # unaided (deployment profile)
#
# Writes ~/resets-<profile>-<rows>/ (episodes.*.jsonl, trajectories.*.jsonl, run.json) and its log.
set -euo pipefail

PROFILE="$1"
ROWS="$2"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-$HOME/halo-env/bin/python}"
OUT="$HOME/resets-$PROFILE-$ROWS"
# As signal's runs on the same VM shape: EGL on the H100, render_lite (smaller shadow maps).
export ABC_ROOT="${ABC_ROOT:-$HOME/abc}" MUJOCO_GL=egl ABC_RL_PROFILE=render_lite
# CODE=<dir> runs against a snapshot of packages/ in <dir>, so a sync cannot change a run in flight.
if [ -n "${CODE:-}" ]; then
    export PYTHONPATH="$CODE/packages/abc-harness/src:$CODE/packages/abc-rl/src:$CODE/packages/abc-halo-env/src${PYTHONPATH:+:$PYTHONPATH}"
fi

"$PY" "$HERE/../rollouts/rollouts.py" --rows "$HERE/rows/$ROWS.jsonl" --sdk-profile "$PROFILE" \
    --training-config "$HERE/../signal/configs/signal-v2-frozen.yaml" --samples 8 \
    --model Qwen/Qwen3.5-9B --base-url http://localhost:8000/v1 --observation image --request-timeout 1200 \
    --processes "${PROCESSES:-8}" --concurrency "${CONCURRENCY:-4}" --keep-trajectories 100 \
    --out "$OUT" > "$OUT.log" 2>&1
echo "done $OUT"
