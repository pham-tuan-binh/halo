#!/usr/bin/env bash
# teacher-v6: stops from evidence, hold-when-there, a training-only execution offset, more full tasks, longer
# episodes. Contract v3 rows only (every image kept, no turn count, one row per episode, no trained reading of an
# image the row lacks). From the checkout root of a CPU host set up by abc-halo/infra/sky/host_setup.sh cpu:
#
#   sky launch -c abc-teacher abc-halo/infra/sky/cpu.sky.yaml --infra gcp --cpus 96+ --memory 180+ --use-spot \
#       -i 20 --down -y --env TARGET=setup
#   sky exec abc-teacher --name v6 --env STAGES="scratch goal bottle student traj tokens" \
#       'cd ~/sky_workdir && bash abc-halo/infra/sft/teacher_v6.sh'
#
# Stages (each resumable, each under $ROOT/<stage>/):
#   scratch  from-scratch episodes, every rung and the full put_relative / grab_from_clutter tasks
#   goal     reach starts at the goal (hold: verify and done, no move) and 3.5-7 cm off it (near: correct, then done)
#   bottle   full bottle_placement / bottle_throw from mid-task starts (every bottle but one already in the bin)
#   student  the teacher from student states (STARTS, a select starts.jsonl, e.g. teacher-v5's)
#   traj     traj-v2's full-task episodes (TRAJ_SRC + TRAJ_LIST) replayed with the detector off, then a verify turn
#   rerender rows again from the traces of RENDER_STAGES (pulled from BUCKET without the old rows)
#   tokens   exact token lengths of every stage's rows under MODEL / REVISION / TEMPLATE (needs the processor files)
# Every teacher episode runs with no success detector (end_on_success false), a silent cap of MAX_TURNS, and the
# stop decided in a cell from the readings of the last image. Outputs: <stage>/{episodes.jsonl,report.md,checks.json,
# contamination.json,sft-c3/{train.jsonl,images/,manifest.json}}, $ROOT/tokens.json, $ROOT/stages.log; with BUCKET
# (gs://...) every finished stage is also copied there. IMAGE_SIZE=640x480 counts tokens without the image files.
set -euo pipefail
ROOT=${ROOT:-$HOME/abc-runs/teacher-v6}
STAGES=${STAGES:-scratch goal bottle student traj tokens}
SEED=${SEED:-606}
MAX_TURNS=${MAX_TURNS:-20}
OFFSETS=${OFFSETS:-0=0.2,0.005=0.3,0.01=0.35,0.015=0.15}   # execution-offset sigma (m) per episode
CONTRACT=${CONTRACT:-abc-halo/baseline-sample/signal/configs/signal-v3.yaml}
MODEL=${MODEL:-google/gemma-4-26B-A4B-it}
REVISION=${REVISION:-4d7ae4984b7db7de8f8457170b3f1a419ee76d52}
TEMPLATE=${TEMPLATE:-abc-halo/templates/gemma4-image-nothink.jinja}
W=${W:-$(( $(nproc --all) - 2 ))}
[ "$W" -ge 1 ] || W=1
# Start generators build in-process simulators (several GB each): 94 at once ran the VM out of memory, and
# bottle scenes need ~6 GB per simulator, so the bottle and traj stages run fewer workers too.
W_START=${W_START:-16}
SIM=${ABC_PY:-abc-halo/.venv/bin/python}
HALO=${HALO_PY:-abc-halo/.venv-halo/bin/python}
T=abc-halo/scripts/make_teacher_dataset.py
V6=(--interface minimal_v2 --max-turns "$MAX_TURNS" --explicit-check-readings --keep-occluded-target --hidden-turns
    --verify-stop --offset-mix "$OFFSETS" --carried-share 0.5 --dataset teacher-v6)
# Extra generate flags, e.g. teacher-v6b's V6_EXTRA="--verify-reread-target --first-read-error-share 0.35".
read -ra _extra <<< "${V6_EXTRA:-}"
V6+=("${_extra[@]}")
ABC_ROOT=${ABC_ROOT:-$($SIM -c "import sys; sys.path.insert(0, 'abc-halo'); from pipeline.stages import abc_root; print(abc_root())")}
export ABC_ROOT LP_NUM_THREADS=1
if [ -z "${MUJOCO_GL:-}" ]; then
    MUJOCO_GL=$($SIM -c "from abc_halo.runtime import select_gl_backend as s; print(s())")
    export MUJOCO_GL PYOPENGL_PLATFORM=$MUJOCO_GL
fi
mkdir -p "$ROOT"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ROOT/stages.log"; }
log "start stages='$STAGES' root=$ROOT seed=$SEED w=$W max_turns=$MAX_TURNS offsets=$OFFSETS rev=$(git rev-parse --short HEAD 2>/dev/null || echo none)"

finish() {  # finish OUT: report, checks, c3 rows, contamination
    local out="$1"
    $SIM $T report --out "$out" > "$out/report.md"
    log "$(basename "$out") $(grep -E '^outcomes|^stop precision|^execution offsets' "$out/report.md" | tr '\n' ' ')"
    $SIM $T check --out "$out" --causal-sample "${CAUSAL:-60}" --workers "$W" > "$out/check.log" 2>&1 || true
    log "$(basename "$out") $(grep '^check' "$out/check.log")"
    rm -rf "$out/sft"
    $HALO $T rows --out "$out" --grpo-config "$CONTRACT" --history-redaction 0 --workers "$W" \
        --full-episode-rows ${REQUIRE_SEEN---require-seen-images} --failure-share "${FAILURE_SHARE:-0.08}" > "$out/rows-c3.log" 2>&1
    rm -rf "$out/sft-c3" && mv "$out/sft" "$out/sft-c3"
    log "$(basename "$out") $(tail -1 "$out/rows-c3.log" | cut -c1-300)"
    $SIM $T contamination --out "$out" > "$out/contamination.log" 2>&1
    log "$(basename "$out") $(tail -1 "$out/contamination.log")"
    if [ -n "${BUCKET:-}" ]; then  # a spot VM can go at any time: keep each finished stage
        # RSYNC_X (a gsutil -x regex, e.g. 'episodes/.*') keeps per-episode traces on the host.
        gsutil -m -q rsync -r ${RSYNC_X:+-x "$RSYNC_X"} "$out" "$BUCKET/$(basename "$out")" 2>/dev/null \
            && log "$(basename "$out") uploaded to $BUCKET"
    fi
}

for stage in $STAGES; do
    case "$stage" in
    scratch)
        out="$ROOT/scratch"
        $SIM $T generate --out "$out" --episodes "${N_SCRATCH:-12000}" --workers "$W" --generator-seed "$SEED" \
            --unaided-share "${UNAIDED:-0.8}" --noised-share 0 --perturbations mild=0.5,strong=0.5 \
            --rungs "${RUNGS:-reach_above=0.1,reach=0.12,touch=0.13,grasp_lift=0.17,carry_to=0.2,full=0.28}" \
            "${V6[@]}" > "$out.generate.log" 2>&1
        finish "$out" ;;
    goal)
        out="$ROOT/goal"
        mkdir -p "$out"
        [ -s "$out/starts.jsonl" ] || $SIM $T goal-starts --out "$out/starts.jsonl" --n "${N_GOAL:-3000}" \
            --generator-seed "$((SEED + 1))" --workers "$W_START" > "$out/goal-starts.log" 2>&1
        log "goal $(tail -1 "$out/goal-starts.log")"
        $SIM $T generate --out "$out" --starts "$out/starts.jsonl" --workers "$W" --generator-seed "$((SEED + 1))" \
            "${V6[@]}" > "$out.generate.log" 2>&1
        finish "$out" ;;
    bottle)
        out="$ROOT/bottle"
        mkdir -p "$out"
        [ -s "$out/starts.jsonl" ] || $SIM $T midtask-starts --out "$out/starts.jsonl" --n "${N_BOTTLE:-3000}" \
            --generator-seed "$((SEED + 3))" --workers "$W_START" > "$out/midtask-starts.log" 2>&1
        log "bottle $(tail -1 "$out/midtask-starts.log")"
        $SIM $T generate --out "$out" --starts "$out/starts.jsonl" --workers "${W_BOTTLE:-40}" \
            --generator-seed "$((SEED + 3))" "${V6[@]}" > "$out.generate.log" 2>&1
        finish "$out" ;;
    student)
        out="$ROOT/student"
        STARTS=${STARTS:?set STARTS to a select starts.jsonl}
        $SIM $T generate --out "$out" --starts "$STARTS" --round "${ROUND:-1}" --workers "$W" \
            --generator-seed "$((SEED + 2))" "${V6[@]}" > "$out.generate.log" 2>&1
        finish "$out" ;;
    traj)
        out="$ROOT/traj"
        TRAJ_SRC=${TRAJ_SRC:?set TRAJ_SRC to the extracted traj-v2 kept episodes}
        TRAJ_LIST=${TRAJ_LIST:?set TRAJ_LIST to traj-v2 kept_dirs.txt}
        $SIM $T replay --out "$out" --src "$TRAJ_SRC" --list "$TRAJ_LIST" --workers "${W_TRAJ:-64}" \
            > "$out.replay.log" 2>&1
        finish "$out" ;;
    rerender)  # rows again from the traces (RENDER_STAGES), pulled from BUCKET when absent here
        for st in ${RENDER_STAGES:-scratch goal bottle student traj}; do
            out="$ROOT/$st"
            if [ -n "${BUCKET:-}" ]; then
                mkdir -p "$out"
                gsutil -m -q rsync -r -x '^sft.*' "$BUCKET/$st" "$out" 2>/dev/null
            fi
            rm -rf "$out/sft"
            $HALO $T rows --out "$out" --grpo-config "$CONTRACT" --history-redaction 0 --workers "$W" \
                --full-episode-rows ${REQUIRE_SEEN---require-seen-images} --failure-share "${FAILURE_SHARE:-0.08}" > "$out/rows-c3.log" 2>&1
            rm -rf "$out/sft-c3" && mv "$out/sft" "$out/sft-c3"
            log "$st $(tail -1 "$out/rows-c3.log" | cut -c1-300)"
            if [ -n "${BUCKET:-}" ]; then
                gsutil -m -q rsync -r -d "$out/sft-c3" "$BUCKET/$st/sft-c3" 2>/dev/null && log "$st rows uploaded"
            fi
        done ;;
    tokens)
        files=$(ls "$ROOT"/*/sft-c3/train.jsonl)
        $HALO abc-halo/infra/sft/count_tokens.py --rows $files --out "$ROOT/tokens.json" --model "$MODEL" \
            --revision "$REVISION" --template "$TEMPLATE" ${IMAGE_SIZE:+--image-size "$IMAGE_SIZE"} > "$ROOT/tokens.log" 2>&1
        log "$(tail -1 "$ROOT/tokens.log" | cut -c1-600)" ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
    esac
done
log "done"
