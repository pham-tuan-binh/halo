#!/usr/bin/env bash
# teacher-v5, from the checkout root of a host set up by abc-halo/infra/sky/host_setup.sh. Two stages:
#
#   STAGE=scratch  many-vCPU CPU host: from-scratch teacher episodes up the whole ladder
#   sky launch -c abc-teacher abc-halo/infra/sky/cpu.sky.yaml --infra gcp --cpus 88+ --use-spot \
#       -i 20 --down -y --env TARGET=setup
#   sky exec abc-teacher --name v5-scratch --env STAGE=scratch 'cd ~/sky_workdir && bash abc-halo/infra/sft/teacher_v5.sh'
#
#   STAGE=starts   any host: the teacher from an existing starts.jsonl (STARTS) of a student stage, e.g. the
#   same states in target_mode carried for an ablation against the student stage's reread episodes
#
#   STAGE=student  GPU host: serve any student (MODEL [+ REVISION] [+ LORA adapter dir]), roll it out
#   with snapshots, select states (close range and nudged weighted up), the teacher from each state
#   sky launch -c abc-teacher-gpu abc-halo/infra/sky/gpu.sky.yaml --infra gcp --gpus H100:1 --cpus 24+ \
#       --use-spot -i 20 --down -y --env TARGET=setup
#   rsync -a <adapter dir>/ abc-teacher-gpu:student-adapter/
#   sky exec abc-teacher-gpu --name v5-student --env STAGE=student --env MODEL=Qwen/Qwen3.5-9B \
#       --env ADAPTER=/home/gcpuser/student-adapter --env STUDENT_ID=warmstart-v3-true/checkpoint-726 \
#       'cd ~/sky_workdir && bash abc-halo/infra/sft/teacher_v5.sh'
#
# Every episode: true readings, absolute gripper and target readings at each check with the offset
# subtracted in code and the map refitted (offset_mode: subtract), the target kept from an earlier
# view when the gripper hides it, no history redaction. Rows go through the rollout contract
# (CONTRACT, v3: every image kept, no turn count; one row per episode, and no trained turn may read an image
# the row lacks), so nothing in them depends on the model that will train on them.
# Outputs under $OUT: episodes/, episodes.jsonl, report.md, checks.json, contamination.json,
# sft/{train.jsonl,perception.jsonl,images/,manifest.json,README.md}, stages.log. Each stage resumes.
set -euo pipefail
STAGE=${STAGE:?set STAGE to scratch or student}
OUT=${OUT:-$HOME/abc-runs/teacher-v5-$STAGE}
SEED=${SEED:-505}                     # generator seed (v3 used 0-3, v4 0)
CHECK_VIEW=${CHECK_VIEW:-top}
CARRIED=${CARRIED:-0}                 # share of episodes whose checks carry a static target's reading
BIG_MISS=${BIG_MISS:-0}               # share of from-scratch episodes with a 30-50 % first move
PERCEPTION_KINDS=${PERCEPTION_KINDS:-target,object,grippers,half,angle,held,moved,absent}
CONTRACT=${CONTRACT:-abc-halo/baseline-sample/signal/configs/signal-v3.yaml}  # every image kept, no turn count
W=${W:-$(( $(nproc --all) - 2 ))}     # teacher simulators
[ "$W" -ge 1 ] || W=1
SIM=${ABC_PY:-abc-halo/.venv/bin/python}
HALO=${HALO_PY:-abc-halo/.venv-halo/bin/python}
T=abc-halo/scripts/make_teacher_dataset.py
V5=(--interface minimal_v2 --max-turns 7 --explicit-check-readings --keep-occluded-target --hidden-turns
    --dataset teacher-v5 --check-view "$CHECK_VIEW" --carried-share "$CARRIED" --big-miss-share "$BIG_MISS")
ABC_ROOT=${ABC_ROOT:-$($SIM -c "import sys; sys.path.insert(0, 'abc-halo'); from pipeline.stages import abc_root; print(abc_root())")}
export ABC_ROOT LP_NUM_THREADS=1
if [ -z "${MUJOCO_GL:-}" ]; then
    MUJOCO_GL=$($SIM -c "from abc_halo.runtime import select_gl_backend as s; print(s())")
    export MUJOCO_GL PYOPENGL_PLATFORM=$MUJOCO_GL
fi
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/stages.log"; }
log "start stage=$STAGE out=$OUT seed=$SEED w=$W gl=$MUJOCO_GL rev=$(git rev-parse --short HEAD 2>/dev/null || echo none)"

if [ "$STAGE" = scratch ]; then
    EPISODES=${EPISODES:-10000}
    RUNGS=${RUNGS:-reach_above=0.08,reach=0.12,touch=0.2,grasp_lift=0.25,carry_to=0.22,full=0.13}
    PERTURBATIONS=${PERTURBATIONS:-mild=0.5,strong=0.5}
    UNAIDED=${UNAIDED:-0.8}           # aided share <= 0.25
    if [ ! -f "$OUT/episodes.jsonl" ] || [ "$(wc -l < "$OUT/episodes.jsonl")" -lt "$EPISODES" ]; then
        $SIM $T generate --out "$OUT" --episodes "$EPISODES" --workers "$W" --generator-seed "$SEED" \
            --unaided-share "$UNAIDED" --noised-share 0 --rungs "$RUNGS" --perturbations "$PERTURBATIONS" \
            "${V5[@]}" > "$OUT/generate.log" 2>&1
    fi
elif [ "$STAGE" = student ]; then
    MODEL=${MODEL:?set MODEL to the served base model, e.g. Qwen/Qwen3.5-9B}
    ADAPTER=${ADAPTER:-}              # PEFT LoRA directory; empty serves MODEL itself
    STUDENT_ID=${STUDENT_ID:-$MODEL}  # recorded in every row (student_adapter)
    ROUND=${ROUND:-1}
    ROWS=${ROWS:-1000}                # train rows the student is rolled out on
    SAMPLES=${SAMPLES:-2}
    RUNG_MIX=${RUNG_MIX:-reach_above=0.15,reach=0.15,touch=0.25,grasp_lift=0.25,carry_to=0.2}
    PER_BIN=${PER_BIN:-1100}
    BIN_WEIGHT=${BIN_WEIGHT:-0.5-2cm=3,2-5cm=1.5}
    W_STUDENT=${W_STUDENT:-20}
    export ABC_RL_PROFILE=${ABC_RL_PROFILE:-render_lite}  # simulators share the serving GPU
    if [ ! -f "$OUT/rows.jsonl" ]; then
        $SIM abc-halo/scripts/make_dataset.py --out "$OUT/rows" --splits train --train-rows "$ROWS" \
            --generator-seed "$SEED" --rung-mix "$RUNG_MIX" --sdk-profile minimal_v2_unaided > "$OUT/rows.log" 2>&1
        cp "$OUT/rows/train.jsonl" "$OUT/rows.jsonl"
    fi
    if [ ! -f "$OUT/student/.done" ]; then
        SERVED=$MODEL
        if [ -n "$ADAPTER" ]; then
            SERVED=student
            LORA="student=$ADAPTER" REVISION="${REVISION:-}" MEM=${MEM:-0.80} bash abc-halo/infra/sky/serve_vllm.sh "$MODEL"
        else
            REVISION="${REVISION:-}" MEM=${MEM:-0.80} bash abc-halo/infra/sky/serve_vllm.sh "$MODEL"
        fi
        $HALO $T student --out "$OUT" --rows "$OUT/rows.jsonl" --grpo-config "$CONTRACT" --model "$SERVED" \
            --student-id "$STUDENT_ID" --samples "$SAMPLES" --workers "$W_STUDENT" > "$OUT/student.log" 2>&1
        pkill -f -- "--port ${PORT:-8000}" || true
        echo "$STUDENT_ID" > "$OUT/student/.done"
    fi
    log "$(tail -1 "$OUT/student.log")"
    $SIM $T select --out "$OUT" --per-bin "$PER_BIN" --bin-weight "$BIN_WEIGHT" --nudged-first \
        --seed "$SEED" > "$OUT/select.log" 2>&1
    log "$(tail -1 "$OUT/select.log")"
    $SIM $T generate --out "$OUT" --starts "$OUT/starts.jsonl" --round "$ROUND" --workers "$W" \
        "${V5[@]}" > "$OUT/generate.log" 2>&1
elif [ "$STAGE" = starts ]; then
    STARTS=${STARTS:?set STARTS to a starts.jsonl written by select}
    $SIM $T generate --out "$OUT" --starts "$STARTS" --round "${ROUND:-1}" --workers "$W" \
        "${V5[@]}" > "$OUT/generate.log" 2>&1
else
    echo "STAGE must be scratch, student or starts, got $STAGE" >&2; exit 2
fi
log "$(tail -1 "$OUT/generate.log")"

# checks, rows (no redaction), perception rows without offset questions, contamination
$SIM $T report --out "$OUT" > "$OUT/report.md"
$SIM $T check --out "$OUT" --causal-sample "${CAUSAL:-80}" --workers "$W" > "$OUT/check.log" 2>&1
log "$(grep '^check' "$OUT/check.log")"
$HALO $T rows --out "$OUT" --grpo-config "$CONTRACT" --history-redaction 0 --workers "${W_ROWS:-$W}" \
    --full-episode-rows --require-seen-images > "$OUT/rows-sft.log" 2>&1
log "$(tail -1 "$OUT/rows-sft.log")"
$HALO $T perception --out "$OUT" --grpo-config "$CONTRACT" --kinds "$PERCEPTION_KINDS" --workers "${W_ROWS:-$W}" > "$OUT/perception.log" 2>&1
log "$(tail -1 "$OUT/perception.log")"
$SIM $T contamination --out "$OUT" > "$OUT/contamination.log" 2>&1
log "$(tail -1 "$OUT/contamination.log")"
log "done"
