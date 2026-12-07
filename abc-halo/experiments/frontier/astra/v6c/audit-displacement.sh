#!/usr/bin/env bash
# From abc-halo/ after the stage-1 build. Requires ABC-Sim and CPU OSMesa.
set -euo pipefail
scripts=experiments/frontier/astra/v6c
export ABC_ROOT="${ABC_ROOT:-$(realpath ../../.abc-fast)}"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1
export LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
osmesa_dir=runs/frontier-astra/gl/unpack/usr/lib/x86_64-linux-gnu
if [[ -d "$osmesa_dir" ]]; then
    export LD_LIBRARY_PATH="$(realpath "$osmesa_dir")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
.venv/bin/python "$scripts/native_displacement.py"
.venv/bin/python "$scripts/student_displacement.py"
.venv/bin/python "$scripts/displacement.py" --workers "${DISPLACEMENT_WORKERS:-6}" \
    --output runs/frontier-astra/v6c/stage1/displacement-pinned.jsonl
.venv/bin/python "$scripts/summarize_displacement.py"
