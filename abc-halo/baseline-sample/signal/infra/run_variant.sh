#!/usr/bin/env bash
# One measured variant of the signal study on the abc-signal VM: GRPO-shaped groups of 8 against the
# served Qwen3.5-9B, simulators on the same VM (EGL, render_lite), results under ~/runs/<name>.
#
#   bash baseline-sample/signal/infra/run_variant.sh v2a baseline-sample/signal/configs/signal-v2.yaml ~/runs/iter20.jsonl
#
# Extra arguments go to rollouts.py (e.g. --sdk-profile minimal). Expect ~/runs/<name>/episodes.jsonl.
# CODE=<dir> runs against a snapshot of packages/ in <dir> (rsync'd beforehand), so a later sync
# of the working copy cannot change a run in flight.
set -euo pipefail
NAME="$1"; CONFIG="$2"; ROWS="$3"; shift 3
cd ~/sky_workdir/abc-halo
export ABC_ROOT=~/abc MUJOCO_GL=egl ABC_RL_PROFILE=render_lite
if [ -n "${CODE:-}" ]; then
    export PYTHONPATH="$CODE/packages/abc-harness/src:$CODE/packages/abc-rl/src:$CODE/packages/abc-halo-env/src${PYTHONPATH:+:$PYTHONPATH}"
fi
~/halo-env/bin/python baseline-sample/rollouts/rollouts.py --rows "$ROWS" --samples 8 \
    --model Qwen/Qwen3.5-9B --base-url http://localhost:8000/v1 --observation image \
    --training-config "$CONFIG" --processes "${PROCESSES:-8}" --concurrency "${CONCURRENCY:-4}" \
    --keep-trajectories 2 --out ~/runs/"$NAME" "$@" > ~/runs/"$NAME".log 2>&1
echo "done name=$NAME"
