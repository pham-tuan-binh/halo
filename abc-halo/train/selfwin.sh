#!/usr/bin/env bash
# Stage 3, self-training (`selfwin`), the final model: play the RL model (step 70) in deployment mode on new scenes,
# keep its wins, mix them with teacher rows and train a short SFT from the RL model. From the checkout root, on a
# machine with SkyPilot set up for GCP:
#
#   bash abc-halo/train/selfwin.sh            # every step in order
#   bash abc-halo/train/selfwin.sh rollouts   # one step: inputs | draw | rollouts | sft
#
# Each step is one or more managed spot jobs; this script waits for each before the next. All state lives under
# $ROOT (gs://abc-one-ckpt-0/selfwin in the task files; a rerun elsewhere edits ROOT there and passes it here).
#
#   inputs    the scenes no rollout may use, uploaded to $ROOT/inputs (see inputs() for the five sources)
#   draw      a pilot of 500 scenes, then 24,000 scenes, generator seed 3141, each checked against the inputs
#             (selfwin/draw.sh, selfwin/scenes.py; CPU VM)
#   rollouts  the pilot, then chunks 0-36 of the scenes as 8 one-H100 jobs under configs/signal-v3-cap20-deploy.yaml
#             (selfwin/rollouts.sh, selfwin/wins.py)
#   sft       wins + 0.5 teacher rows per win, LoRA r32 from the merged RL model, lr 5e-5, one epoch, seed 0, 4x H100
#             (selfwin/sft.sh, selfwin/rows.py, selfwin/mix.py) -> gs://abc-selfwin-ckpt-0/checkpoint-1486
#
# As run (results/selfwin/): the pilot's 500 scenes were drawn on a workstation with the same commands as draw.sh;
# the hashes below are the scene files that run produced, and rollouts.sh refuses any other file. A fresh draw with
# the same seed and inputs should give the same files; that was not rerun.
set -euo pipefail
[ -f abc-halo/run.py ] || { echo "run from the checkout root"; exit 2; }
ROOT="${ROOT:-gs://abc-one-ckpt-0/selfwin}"
T=abc-halo/train/selfwin
PILOT_SHA=5f4a1c67c77e8fc9c827961b47b40930284e786d7c2f52d288bf68e2608c2004
SCENES_SHA=6630df6d77613be430e00506b2049c2dc6ecdd3b7eedf945f243c610dc970551
job() { sky jobs launch -y "$@"; }   # attached: returns when the job ends

inputs() {  # $ROOT/inputs/excl and $ROOT/inputs/judged-items, as scenes.py and rows.py read them
    local d; d="$(mktemp -d)"
    mkdir -p "$d/excl" "$d/judged-items"
    # 1. The fixed eval rows (generator seeds 1602, 1603, 1604).
    bash abc-halo/evaluation/fixed_rows.sh "$d/fixed" --local
    cp "$d/fixed/eval/eval.jsonl" "$d/excl/fixed_eval.jsonl"
    cp "$d/fixed/rungs2/eval.jsonl" "$d/excl/fixed_rungs2.jsonl"
    cp "$d/fixed/full/eval.jsonl" "$d/excl/fixed_full.jsonl"
    # 2. Every scene the teacher played: the dataset run's episodes.jsonl (dataset/generate.sh OUT). 3. The RL run's
    # pool (rl.sh rows saves it to the RL bucket). 4. The judged eval's items for seeds 1-3, one folder per seed and
    # split (s<N>-eval, s<N>-heldout): the items folder a judged-eval run at that seed writes.
    : "${TEACHER_EPISODES:?path or gs:// URL of episodes.jsonl from the dataset run}"
    : "${JUDGED_ITEMS:?folder holding s1-eval, s1-heldout, ... s3-heldout}"
    gcloud storage cp "$TEACHER_EPISODES" "$d/excl/episodes.jsonl" --quiet
    gcloud storage cp "${RL_POOL:-gs://abc-ggrpo-ckpt-0/state/pool-c12.jsonl}" "$d/excl/pool-c12.jsonl" --quiet
    gcloud storage cp -r "$JUDGED_ITEMS"/s*-* "$d/judged-items/" --quiet
    gcloud storage cp -r "$d/excl" "$d/judged-items" "$ROOT/inputs/" --quiet
}

draw() {
    job -n selfwin-draw-pilot "$T/draw.sky.yaml" --env ROOT="$ROOT" --env ROWS=500 --env NAME=pilot --env ALSO=
    job -n selfwin-draw "$T/draw.sky.yaml" --env ROOT="$ROOT" --env ROWS=24000 --env NAME=scenes --env ALSO=pilot
}

rollouts() {
    # The pilot first: it also merges the RL model once and saves it to $ROOT/merged-rl70 for every later job.
    job -n selfwin-pilot "$T/rollouts.sky.yaml" --env ROOT="$ROOT" --env SCENES=pilot --env SCENES_SHA="$PILOT_SHA" \
        --env BUDGET_USD=6
    local i pids=()
    for i in 0 1 2 3 4 5 6 7; do
        job -n "selfwin-rollouts-$i" "$T/rollouts.sky.yaml" --env ROOT="$ROOT" --env SCENES_SHA="$SCENES_SHA" \
            --env NSHARDS=8 --env SHARD="$i" --env LAST=36 --env BUDGET_USD=24 > "selfwin-rollouts-$i.log" 2>&1 &
        pids+=($!)
    done
    for i in "${pids[@]}"; do wait "$i"; done
}

sft() {
    job -n selfwin-sft "$T/sft.sky.yaml" --env ROOT="$ROOT"
}

case "${1:-all}" in
all) inputs; draw; rollouts; sft ;;
inputs | draw | rollouts | sft) "$1" ;;
*) echo "usage: selfwin.sh [all|inputs|draw|rollouts|sft]"; exit 2 ;;
esac
