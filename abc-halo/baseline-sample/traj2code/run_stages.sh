#!/usr/bin/env bash
# Run make_traj_dataset.py stages in order on a set-up host (traj.sky.yaml's run). From the checkout root:
#   OUT=traj-v1 STAGES="fetch chunk verify perturb check rows report" WORKERS=40 bash abc-halo/baseline-sample/traj2code/run_stages.sh
# Simulator stages run in abc-halo/.venv (ABC_ROOT from `run.py setup`); rows needs Halo (.venv-halo).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" LP_NUM_THREADS="${LP_NUM_THREADS:-1}" MUJOCO_GL="${MUJOCO_GL:-egl}"
OUT_DIR="$HOME/abc-runs/${OUT:?set OUT}"
mkdir -p "$OUT_DIR"
if [ -z "${ABC_ROOT:-}" ]; then
    # run.py setup fetches the pinned fork into a per-commit directory.
    ABC_ROOT="$(ls -d "$HOME"/.cache/abc-halo/abc-* 2>/dev/null | head -1)"
    export ABC_ROOT
fi
echo "ABC_ROOT=$ABC_ROOT"
SIM_PY=abc-halo/.venv/bin/python
HALO_PY=abc-halo/.venv-halo/bin/python
# shellcheck disable=SC2206
EXTRA=(${ARGS:-})
for STAGE in ${STAGES:?set STAGES}; do
    echo "stage=$STAGE start $(date -u +%FT%TZ)"
    case "$STAGE" in
    fetch) $SIM_PY abc-halo/scripts/make_traj_dataset.py fetch --out "$OUT_DIR" --tasks "${TASKS}" ;;
    chunk) $SIM_PY abc-halo/scripts/make_traj_dataset.py chunk --out "$OUT_DIR" --tasks "${TASKS}" --workers "${WORKERS}" "${EXTRA[@]}" ${CHUNK_ARGS:-} ;;
    verify) $SIM_PY abc-halo/scripts/make_traj_dataset.py verify --out "$OUT_DIR" --tasks "${TASKS}" --workers "${WORKERS}" "${EXTRA[@]}" ${VERIFY_ARGS:-} ;;
    perturb) $SIM_PY abc-halo/scripts/make_traj_dataset.py perturb --out "$OUT_DIR" --tasks "${TASKS}" --workers "${WORKERS}" "${EXTRA[@]}" ${PERTURB_ARGS:-} ;;
    check) $SIM_PY abc-halo/scripts/make_traj_dataset.py check --out "$OUT_DIR" --tasks "${TASKS}" ${CHECK_ARGS:-} ;;
    report) $SIM_PY abc-halo/scripts/make_traj_dataset.py report --out "$OUT_DIR" ;;
    rows) $HALO_PY abc-halo/scripts/make_traj_dataset.py rows --out "$OUT_DIR" --grpo-config "${GRPO_CONFIG}" ;;
    *) echo "unknown stage $STAGE"; exit 2 ;;
    esac
    echo "stage=$STAGE done $(date -u +%FT%TZ)"
done
