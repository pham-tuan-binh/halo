#!/usr/bin/env bash
# selfwin stage 1a on a CPU VM (draw.sky.yaml's run), from the checkout root: the scene draw at generator seed $GEN_SEED
# (make_dataset.py, train split, screened) and scenes.py's exclusion check against the inputs in $ROOT/inputs and the
# earlier scene files named in ALSO; writes $ROOT/scenes/$NAME.jsonl, $NAME-exclusions.json and the raw draw.
set -euo pipefail
: "${ROOT:?}" "${GEN_SEED:?}" "${ROWS:?}" "${NAME:?}"
export PATH="$HOME/.local/bin:$PATH"
W="$HOME/selfwin-draw"
mkdir -p "$W"
cd abc-halo
gcloud storage cp -r "$ROOT/inputs/excl" "$ROOT/inputs/judged-items" "$W/" --quiet
also=()
for f in ${ALSO:-}; do gcloud storage cp "$ROOT/scenes/$f.jsonl" "$W/$f.jsonl" --quiet; also+=("$W/$f.jsonl"); done
ABC_ROOT="$(.venv/bin/python -c 'from pipeline.stages import abc_root; print(abc_root())')"
t0=$(date +%s)
ABC_ROOT="$ABC_ROOT" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=1 .venv/bin/python dataset/scripts/make_dataset.py \
    --out "$W/draw" --splits train --generator-seed "$GEN_SEED" --train-rows "$ROWS" \
    --rung-mix reach_above=0.35,reach=0.35,touch=0.1,grasp_lift=0.1,carry_to=0.1 --train-mix mild=1.0 \
    --sdk-profile minimal_v2_unaided --screen --screen-workers "${WORKERS:-24}"
echo "draw of $ROWS rows in $(( $(date +%s) - t0 )) s"
.venv/bin/python train/selfwin/scenes.py --draw "$W/draw/train.jsonl" --excl "$W/excl" --judged "$W/judged-items" \
    --out "$W/scenes" --name "$NAME" --seed "$GEN_SEED" ${also[@]:+--also "${also[@]}"}
gcloud storage cp "$W/scenes/$NAME.jsonl" "$W/scenes/$NAME-exclusions.json" "$ROOT/scenes/" --quiet
gcloud storage cp "$W/draw/train.jsonl" "$ROOT/scenes/$NAME-draw.jsonl" --quiet
gcloud storage cp "$W/draw/manifest.json" "$ROOT/scenes/$NAME-draw-manifest.json" --quiet
