#!/usr/bin/env bash
# The one-version training set from one config (dataset/README.md). From the checkout root:
#
#   bash abc-halo/dataset/generate.sh abc-halo/dataset/teacher.yaml OUT              # all stages
#   N=500 bash abc-halo/dataset/generate.sh abc-halo/dataset/teacher.yaml OUT        # the first 500 episodes
#   STAGE=select bash abc-halo/dataset/generate.sh CONFIG OUT                        # rerun one stage
#   STAGE=play SHARD=2/8 bash abc-halo/dataset/generate.sh CONFIG OUT                # machine 2 of 8; then merge
#       # the OUTs (episodes.jsonl lines, episodes/ folders) and run STAGE=check, select, rows on one machine
set -euo pipefail
[ -f abc-halo/run.py ] || { echo "run from the checkout root"; exit 2; }
CONFIG=$(realpath "${1:?config.yaml}")
OUT=$(realpath -m "${2:?output directory}")
SIM=${ABC_PY:-abc-halo/.venv/bin/python}
PY=${HALO_PY:-abc-halo/.venv-halo/bin/python}   # reads YAML; carries the same simulator as .venv
case "$PY" in /*) ;; *) PY="$PWD/$PY" ;; esac   # absolute, not resolved: the venv's python is a symlink
export ABC_ROOT=${ABC_ROOT:-$($SIM -c "import sys; sys.path.insert(0, 'abc-halo'); from pipeline.stages import abc_root; print(abc_root())")}
export LP_NUM_THREADS=1
if [ -z "${MUJOCO_GL:-}" ]; then
    MUJOCO_GL=$($SIM -c "from abc_halo.runtime import select_gl_backend as s; print(s())")
    export MUJOCO_GL PYOPENGL_PLATFORM=$MUJOCO_GL
fi
cd abc-halo
exec "$PY" -m dataset.generate "$CONFIG" "$OUT" --stage "${STAGE:-all}" ${N:+--n "$N"} ${W:+--workers "$W"} \
    --shard "${SHARD:-0/1}"
