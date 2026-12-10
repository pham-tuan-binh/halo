#!/usr/bin/env bash
# teacher-v3's draw with subtraction checks (percept's (b') data, `gen-sub`), regenerated at the commit percept ran
# it (ca278c92), then rendered twice by this checkout: under signal-v2-frozen.yaml, to compare with percept's rows
# message for message, and under contract v3 (`-c3`: every image kept, no turn count, one row per episode).
# From the checkout root of a CPU host set up by host_setup.sh cpu:
#
#   git -C <local checkout> archive ca278c92 abc-halo/packages abc-halo/scripts | ssh abc-teacher 'mkdir -p ~/v3sub-src && tar -x -C ~/v3sub-src'
#   sky exec abc-teacher --name v3sub-c3 'cd ~/sky_workdir && bash abc-halo/infra/sft/teacher_v3sub_c3.sh'
set -euo pipefail
OUT=${OUT:-$HOME/abc-runs/teacher-v3sub}
SRC=${SRC:-$HOME/v3sub-src/abc-halo}   # git archive of ca278c92
W=${W:-$(( $(nproc --all) - 2 ))}
SIM=${ABC_PY:-abc-halo/.venv/bin/python}
HALO=${HALO_PY:-abc-halo/.venv-halo/bin/python}
T=abc-halo/scripts/make_teacher_dataset.py
C=abc-halo/baseline-sample/signal/configs
ABC_ROOT=${ABC_ROOT:-$($SIM -c "import sys; sys.path.insert(0, 'abc-halo'); from pipeline.stages import abc_root; print(abc_root())")}
export ABC_ROOT LP_NUM_THREADS=1
if [ -z "${MUJOCO_GL:-}" ]; then
    MUJOCO_GL=$($SIM -c "from abc_halo.runtime import select_gl_backend as s; print(s())")
    export MUJOCO_GL PYOPENGL_PLATFORM=$MUJOCO_GL
fi
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/stages.log"; }
OLD_PATH="$SRC/packages/abc-rl/src:$SRC/packages/abc-harness/src:$SRC/packages/abc-halo-env/src"
log "start out=$OUT src=$SRC w=$W rev=$(git rev-parse --short HEAD 2>/dev/null || echo none)"
PYTHONPATH="$OLD_PATH" $SIM -c "import abc_rl, sys; assert abc_rl.__file__.startswith('$SRC'), abc_rl.__file__"
PYTHONPATH="$OLD_PATH" $SIM "$SRC/scripts/make_teacher_dataset.py" generate --out "$OUT" --workers "$W" \
    --episodes 1600 --generator-seed 0 --interface minimal_v2 --unaided-share 0.5 --noised-share 0.25 \
    --max-turns 7 --explicit-check-readings > "$OUT/generate.log" 2>&1
log "$(tail -1 "$OUT/generate.log")"
$SIM $T report --out "$OUT" > "$OUT/report.md"
$SIM $T check --out "$OUT" --causal-sample 30 --workers "$W" > "$OUT/check.log" 2>&1
log "$(grep '^check' "$OUT/check.log")"
$HALO $T rows --out "$OUT" --grpo-config $C/signal-v2-frozen.yaml --workers "$W" > "$OUT/rows-v2.log" 2>&1
mv "$OUT/sft" "$OUT/sft-v2"
log "v2 $(tail -1 "$OUT/rows-v2.log")"
$HALO $T rows --out "$OUT" --grpo-config $C/signal-v3.yaml --workers "$W" --full-episode-rows \
    --require-seen-images > "$OUT/rows-c3.log" 2>&1
mv "$OUT/sft" "$OUT/sft-c3"
log "c3 $(tail -1 "$OUT/rows-c3.log")"
log "done"
