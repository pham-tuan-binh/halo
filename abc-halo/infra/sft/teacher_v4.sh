#!/usr/bin/env bash
# teacher-v4, one DAgger round, on a GPU host set up by abc-halo/infra/sky/host_setup.sh gpu, from the checkout root:
#
#   sky launch -c abc-teacher abc-halo/infra/sky/gpu.sky.yaml --infra gcp --gpus H100:1 --cpus 24+ --use-spot \
#       -i 20 --down -y --env TARGET=setup
#   rsync -a <adapter dir>/ abc-teacher:student-adapter/          # the student to roll out (PEFT LoRA)
#   sky exec abc-teacher --name teacher-v4 --env ADAPTER=/home/gcpuser/student-adapter \
#       --env STUDENT_ID=warmstart-v3-true/checkpoint-726 'cd ~/sky_workdir && bash abc-halo/infra/sft/teacher_v4.sh'
#
# rollout student -> select states -> teacher from states -> checks -> rows. Each stage is resumable.
# Outputs under $OUT: rows.jsonl, student/{episodes.jsonl,states/}, select.json, starts.jsonl, episodes/,
# episodes.jsonl, report.md, checks.json, sft/{train.jsonl,images/,manifest.json,README.md}, stages.log.
set -euo pipefail
OUT=${OUT:-$HOME/abc-runs/teacher-v4}
ADAPTER=${ADAPTER:?set ADAPTER to the student LoRA directory}
STUDENT_ID=${STUDENT_ID:-student}     # recorded in every row (student_adapter)
ROUND=${ROUND:-1}                     # DAgger round
ROWS=${ROWS:-600}                     # train rows the student is rolled out on
SAMPLES=${SAMPLES:-2}                 # student episodes per row
RUNG_MIX=${RUNG_MIX:-reach_above=0.3,reach=0.3,touch=0.2,grasp_lift=0.2}
PER_BIN=${PER_BIN:-900}               # selected states per distance bin
W_STUDENT=${W_STUDENT:-20}            # concurrent student episodes
W=${W:-$(( $(nproc --all) - 2 ))}     # teacher simulators
[ "$W" -ge 1 ] || W=1
SEED=${SEED:-0}
REDACT=${REDACT:-0.2}                 # history redaction of earlier coordinates
CHECK_VIEW=${CHECK_VIEW:-top}         # top | wrist | crop
CONTRACT=${CONTRACT:-abc-halo/baseline-sample/signal/configs/signal-v2-frozen.yaml}
MODEL=Qwen/Qwen3.5-9B
REVISION=${REVISION:-c202236235762e1c871ad0ccb60c8ee5ba337b9a}
SIM=${ABC_PY:-abc-halo/.venv/bin/python}
HALO=${HALO_PY:-abc-halo/.venv-halo/bin/python}
T=abc-halo/scripts/make_teacher_dataset.py
ABC_ROOT=${ABC_ROOT:-$($SIM -c "import sys; sys.path.insert(0, 'abc-halo'); from pipeline.stages import abc_root; print(abc_root())")}
export ABC_ROOT LP_NUM_THREADS=1
if [ -z "${MUJOCO_GL:-}" ]; then
    MUJOCO_GL=$($SIM -c "from abc_halo.runtime import select_gl_backend as s; print(s())")
    export MUJOCO_GL PYOPENGL_PLATFORM=$MUJOCO_GL
fi
# Many simulators share the serving GPU: the light render profile keeps their EGL canvases small.
export ABC_RL_PROFILE=${ABC_RL_PROFILE:-render_lite}
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/stages.log"; }
log "start out=$OUT student=$STUDENT_ID round=$ROUND rows=$ROWS samples=$SAMPLES per_bin=$PER_BIN w=$W gl=$MUJOCO_GL rev=$(git rev-parse --short HEAD 2>/dev/null || echo none)"

# 1. train rows (rung tasks, unaided) for the student
if [ ! -f "$OUT/rows.jsonl" ]; then
    $SIM abc-halo/scripts/make_dataset.py --out "$OUT/rows" --splits train --train-rows "$ROWS" \
        --generator-seed "$SEED" --rung-mix "$RUNG_MIX" --sdk-profile minimal_v2_unaided > "$OUT/rows.log" 2>&1
    cp "$OUT/rows/train.jsonl" "$OUT/rows.jsonl"
fi

# 2. serve the student and roll it out, snapshotting every turn
if [ ! -f "$OUT/student/.done" ]; then
    LORA="student=$ADAPTER" REVISION="$REVISION" MEM=${MEM:-0.80} bash abc-halo/infra/sky/serve_vllm.sh "$MODEL"
    $HALO $T student --out "$OUT" --rows "$OUT/rows.jsonl" --grpo-config "$CONTRACT" --model student --student-id "$STUDENT_ID" \
        --samples "$SAMPLES" --workers "$W_STUDENT" > "$OUT/student.log" 2>&1
    pkill -f -- "--port ${PORT:-8000}" || true
    echo "$STUDENT_ID" > "$OUT/student/.done"
fi
log "$(tail -1 "$OUT/student.log")"

# 3. stratified states, then the teacher from each of them
$SIM $T select --out "$OUT" --per-bin "$PER_BIN" --seed "$SEED" > "$OUT/select.log" 2>&1
log "$(tail -1 "$OUT/select.log")"
$SIM $T generate --out "$OUT" --starts "$OUT/starts.jsonl" --round "$ROUND" --check-view "$CHECK_VIEW" \
    --interface minimal_v2 --max-turns 7 --workers "$W" > "$OUT/generate.log" 2>&1
$SIM $T report --out "$OUT" > "$OUT/report.md"
$SIM $T check --out "$OUT" --causal-sample "${CAUSAL:-60}" --workers "$W" > "$OUT/check.log" 2>&1
log "$(grep '^check' "$OUT/check.log")"

# 4. rows through the rollout contract, earlier coordinates redacted in a share of rows
$HALO $T rows --out "$OUT" --grpo-config "$CONTRACT" --history-redaction "$REDACT" > "$OUT/rows-sft.log" 2>&1
log "$(tail -1 "$OUT/rows-sft.log")"
log "done"
