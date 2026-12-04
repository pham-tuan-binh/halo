#!/usr/bin/env bash
# teacher-v3 end to end on a CPU host set up by abc-halo/infra/sky/host_setup.sh cpu, from the checkout root:
#
#   sky launch -c abc-teacher abc-halo/infra/sky/cpu.sky.yaml --infra gcp --cpus 48+ --memory 180+ -i 30 --down -y \
#       --env TARGET=setup
#   sky exec abc-teacher --name teacher-v3 'bash abc-halo/infra/sft/teacher_v3.sh'
#
# Stages (each resumable: finished work is skipped on a rerun), outputs under $OUT:
#   1. reset states on train seeds (make_reset_states.py, one process per seed chunk)
#   2. render those states with per-image truth (make_teacher_dataset.py states)
#   3. teacher episodes, half unaided, a tagged share with noised readings (generate), report, check
#   4. episode rows and perception rows through the frozen rollout contract (rows, perception)
#   5. label check of one row of each kind (infra/sft/inspect_labels.py)
set -euo pipefail
OUT=${OUT:-$HOME/abc-runs/teacher-v3}
N=${N:-1600}                         # teacher episodes
# Simulator processes. `nproc --all`: a SkyPilot job's affinity mask can make plain nproc report 1.
W=${W:-$(( $(nproc --all) - 4 ))}
[ "$W" -ge 1 ] || W=1
SEED=${SEED:-0}                      # generator seed
UNAIDED=${UNAIDED:-0.5}              # share of minimal_v2_unaided episodes / states
NOISED=${NOISED:-0.25}               # share of episodes with noised readings (tagged)
MAX_TURNS=${MAX_TURNS:-7}
STATE_SEEDS=${STATE_SEEDS:-0-199}    # train seeds for reset states
STATE_TASKS=${STATE_TASKS:-"handover bottle_throw bottle_placement grab_from_clutter put_relative"}
CONTRACT=${CONTRACT:-abc-halo/baseline-sample/signal/configs/signal-v2-frozen.yaml}
SIM=${ABC_PY:-abc-halo/.venv/bin/python}
HALO=${HALO_PY:-abc-halo/.venv-halo/bin/python}
T=abc-halo/scripts/make_teacher_dataset.py
# The ABC checkout the pipeline uses (ABC_ROOT, abc-halo/.abc, or the fetch default under ~/.cache).
ABC_ROOT=${ABC_ROOT:-$($SIM -c "import sys; sys.path.insert(0, 'abc-halo'); from pipeline.stages import abc_root; print(abc_root())")}
export ABC_ROOT LP_NUM_THREADS=1
if [ -z "${MUJOCO_GL:-}" ]; then
    MUJOCO_GL=$($SIM -c "from abc_halo.runtime import select_gl_backend as s; print(s())")
    export MUJOCO_GL PYOPENGL_PLATFORM=$MUJOCO_GL
fi
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/stages.log"; }
log "start out=$OUT n=$N workers=$W seed=$SEED unaided=$UNAIDED noised=$NOISED gl=$MUJOCO_GL rev=$(git rev-parse --short HEAD 2>/dev/null || echo none)"

# 1. reset states: seed chunks in parallel, one process each, mild and strong alternating.
mkdir -p "$OUT/reset-states"
lo=${STATE_SEEDS%-*}; hi=${STATE_SEEDS#*-}; step=$(( (hi - lo + W) / W ))
for ((i = 0; lo + i * step <= hi; i++)); do
    a=$(( lo + i * step )); b=$(( a + step - 1 < hi ? a + step - 1 : hi ))
    pert=$([ $(( i % 2 )) = 0 ] && echo mild || echo strong)
    d="$OUT/reset-states/chunk-$a-$b"
    [ -f "$d/rows.jsonl" ] && continue
    # shellcheck disable=SC2086  # STATE_TASKS is a list
    $SIM abc-halo/scripts/make_reset_states.py --out "$d" --tasks $STATE_TASKS --seeds "$a-$b" \
        --types near_object stable_grasp near_goal --per-type 1 --perturbation "$pert" --processes 1 \
        > "$d.log" 2>&1 &
done
wait
log "reset states rows=$(cat "$OUT"/reset-states/*/rows.jsonl 2>/dev/null | wc -l)"

# 2. render the states with what they show
$SIM $T states --out "$OUT" --rows "$OUT"/reset-states/*/rows.jsonl --interface minimal_v2 \
    --unaided-share "$UNAIDED" --workers "$W" --seed "$SEED" > "$OUT/states.log" 2>&1
log "$(tail -1 "$OUT/states.log")"

# 3. teacher episodes, report, checks
$SIM $T generate --out "$OUT" --episodes "$N" --workers "$W" --generator-seed "$SEED" --interface minimal_v2 \
    --unaided-share "$UNAIDED" --noised-share "$NOISED" --max-turns "$MAX_TURNS" > "$OUT/generate.log" 2>&1
$SIM $T report --out "$OUT" > "$OUT/report.md"
$SIM $T check --out "$OUT" --causal-sample "${CAUSAL:-60}" --workers "$W" > "$OUT/check.log" 2>&1
log "$(grep '^check' "$OUT/check.log")"

# 4. rows through the frozen rollout contract
$HALO $T rows --out "$OUT" --grpo-config "$CONTRACT" > "$OUT/rows.log" 2>&1
$HALO $T perception --out "$OUT" --grpo-config "$CONTRACT" --per-turn "${PER_TURN:-2}" --seed "$SEED" \
    > "$OUT/perception.log" 2>&1
log "$(tail -1 "$OUT/rows.log")"
log "$(tail -1 "$OUT/perception.log")"

# 5. labels: trained tokens are the replies only (needs torchvision for the Qwen processor; the CPU Halo
#    venv of host_setup.sh has none, so this step may be skipped here and run where it is installed)
for f in train perception; do
    $HALO abc-halo/infra/sft/inspect_labels.py "$OUT/sft/$f.jsonl" 0 > "$OUT/labels-$f.log" 2>&1 \
        && log "$f $(grep -E '^row=|labels_' "$OUT/labels-$f.log" | tr '\n' ' ')" \
        || log "$f label check skipped: $(tail -1 "$OUT/labels-$f.log")"
done
log "done"
