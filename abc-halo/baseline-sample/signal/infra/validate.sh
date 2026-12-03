#!/usr/bin/env bash
# The signal study's validation stage in one command: fresh train-split rung rows, the frozen
# contract in the aided (minimal_v2) and unaided (minimal_v2_unaided) profile on the same
# groups, and the summary table. Needs the simulator, Halo's eval loop and a vLLM server for the
# model on :8000; on a VM from abc-halo/infra/sky/gpu.sky.yaml:
#
#   sky launch -c abc-gpu abc-halo/infra/sky/gpu.sky.yaml --infra gcp -y --gpus H100:1 --env TARGET=setup
#   ssh abc-gpu 'cd sky_workdir && REVISION=c202236235762e1c871ad0ccb60c8ee5ba337b9a \
#       bash abc-halo/infra/sky/serve_vllm.sh Qwen/Qwen3.5-9B && bash abc-halo/baseline-sample/signal/infra/validate.sh ~/signal-val'
#
#   bash baseline-sample/signal/infra/validate.sh OUT_DIR [GENERATOR_SEED] [GROUPS_PER_FAMILY]
#
# Defaults reproduce the README numbers: generator seed 202, 6 groups per family and rung
# (60 groups x 8 episodes per profile). Measured on one H100 (vLLM at 0.85) + 26 vCPU spot VM:
# 950 s for one profile with the VM to itself (1,767 s while sharing the server), ~$3 for both
# at the $3.22/h SkyPilot reported.
# Expect OUT_DIR/{rows.jsonl, aided/, unaided/, summary.md, pins.json}. Finished runs are skipped.
set -euo pipefail

OUT="$(realpath -m "$1")"; SEED="${2:-202}"; PER="${3:-6}"
HERE="$(cd "$(dirname "$0")/../../.." && pwd)"        # abc-halo/
if [ -x "$HERE/.venv-halo/bin/python" ]; then PY="${PYTHON:-$HERE/.venv-halo/bin/python}"; else PY="${PYTHON:-$HOME/halo-env/bin/python}"; fi
MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
CONFIG="$HERE/baseline-sample/signal/configs/signal-v2-frozen.yaml"
ABC_ROOT="${ABC_ROOT:-$(cd "$HERE" && python3 -c 'import sys; sys.path.insert(0, "."); from pipeline.stages import abc_root; print(abc_root())')}"
export ABC_ROOT MUJOCO_GL="${MUJOCO_GL:-egl}" ABC_RL_PROFILE="${ABC_RL_PROFILE:-render_lite}"
mkdir -p "$OUT"
cd "$HERE"

if [ ! -s "$OUT/rows.jsonl" ]; then
    "$PY" scripts/make_dataset.py --out "$OUT/dataset" --splits train --rung-mix reach_above=0.5,reach=0.5 \
        --train-rows 140 --screen --sdk-profile minimal_v2 --generator-seed "$SEED"
    "$PY" baseline-sample/signal/pick_rows.py "$OUT/dataset/train.jsonl" --per-family "$PER" \
        --exclude baseline-sample/signal/rows/iter20.jsonl --out "$OUT/rows.jsonl"
fi

for profile in minimal_v2 minimal_v2_unaided; do
    run="$OUT/$([ "$profile" = minimal_v2 ] && echo aided || echo unaided)"
    if grep -q run_done "$run.log" 2>/dev/null; then continue; fi
    "$PY" baseline-sample/rollouts/rollouts.py --rows "$OUT/rows.jsonl" --samples 8 --model "$MODEL" \
        --base-url "${BASE_URL:-http://localhost:8000/v1}" --observation image --training-config "$CONFIG" \
        --sdk-profile "$profile" --processes "${PROCESSES:-8}" --concurrency "${CONCURRENCY:-4}" \
        --keep-trajectories 100 --out "$run" > "$run.log" 2>&1
done

"$PY" baseline-sample/signal/summarize.py "$OUT/aided" "$OUT/unaided" --json "$OUT/summary.json" > "$OUT/summary.md"
"$PY" - "$OUT/pins.json" "$MODEL" "$SEED" <<'EOF'
import json, subprocess, sys, urllib.request
out, model, seed = sys.argv[1:]
def run(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None
try:
    served = json.loads(urllib.request.urlopen("http://localhost:8000/version", timeout=5).read())
except Exception:
    served = None
json.dump({"model": model, "generator_seed": int(seed), "repo_commit": run("git", "rev-parse", "HEAD"),
           "abc_commit": run("git", "-C", __import__("os").environ["ABC_ROOT"], "rev-parse", "HEAD"),
           "vllm": served}, open(out, "w"), indent=1)
EOF
cat "$OUT/summary.md"
