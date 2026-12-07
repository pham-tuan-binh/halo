#!/usr/bin/env bash
# teacher-v7w2 (and its first attempt teacher-v7w): wrist-view grasp_lift / carry_to / full episodes whose off-centre
# pre-close wrist view sends the gripper up for a fresh top-view target reading (--wrist-moments
# --wrist-correction top), with a stale first reading in 40 % of episodes. Exactly the commands that published
#
#   gs://abc-teacher-v6-0/teacher-v7w2/scratch/   commit 8093accc, SEED 727 (wrist test: centroid within 80 px of
#                                                 the fingertip midpoint, or that point within 15 px of the object)
#   gs://abc-teacher-v6-0/teacher-v7w/scratch/    commit 6518d906, SEED 717 (centroid test only; over-rejects
#                                                 bottles and handover)
#
# Both ran on one n4-standard-64 spot VM (us-central1) set up by abc-halo/infra/sky/host_setup.sh cpu, with W=40.
# The worker count does not change any episode (one process per episode, seeded by its spec). Every input is in
# the repo or derived from the seed; the ABC simulator is the pinned checkout host_setup.sh fetches. From the
# checkout root:
#
#   bash abc-halo/infra/sft/teacher_v7w2.sh                                  # v7w2: 6,000 episodes, rows, tokens
#   STAGE=v7w bash abc-halo/infra/sft/teacher_v7w2.sh                        # the first attempt
#   BUCKET=gs://... bash abc-halo/infra/sft/teacher_v7w2.sh                  # also upload (published: see above)
#   DRY_RUN=1 bash abc-halo/infra/sft/teacher_v7w2.sh                        # print the commands only
#   N=20 W=1 VERIFY=1 ROOT=/tmp/v7w2-check bash abc-halo/infra/sft/teacher_v7w2.sh
#       # the first 20 episodes of the published draw, compared record by record with the published episodes.jsonl
#
# Outputs under $ROOT/scratch/ as teacher_v6.sh's stage (episodes.jsonl, report.md, check.log, contamination.log,
# sft-c3/{train.jsonl,images/}) plus tokens.json (exact Gemma tokens per row, --per-row). Uploaded: everything but
# the per-episode folders, then those folders' episode.json / timeline.json as scratch/traces/ (frames excluded).
# The token count needs torchvision in abc-halo/.venv-halo (CPU wheel; the VM installed torchvision==0.26.* from
# https://download.pytorch.org/whl/cpu before counting).
set -euo pipefail
[ -f abc-halo/run.py ] || { echo "run from the checkout root"; exit 2; }
STAGE=${STAGE:-v7w2}
case "$STAGE" in
    v7w2) COMMIT=8093accc SEED=727 ;;
    v7w) COMMIT=6518d906 SEED=717 ;;
    *) echo "STAGE is v7w2 or v7w, got $STAGE" >&2; exit 2 ;;
esac
HERE=$(pwd)
export ROOT=${ROOT:-$HOME/abc-runs/teacher-$STAGE} SEED W=${W:-40}
export N_SCRATCH=${N:-6000} RUNGS=grasp_lift=0.17,carry_to=0.2,full=0.28 UNAIDED=1.0
export REQUIRE_SEEN="" RSYNC_X="episodes/.*"   # rows past the 24-image cap are rendered; the mix build drops them
export V6_EXTRA="--wrist-moments --wrist-correction top --verify-reread-target --first-read-error-share 0.4 \
--first-read-error-units 10-45 --dataset teacher-$STAGE"
PUBLISHED=gs://abc-teacher-v6-0/teacher-$STAGE/scratch
TOKENS=(abc-halo/infra/sft/count_tokens.py --rows "$ROOT/scratch/sft-c3/train.jsonl" --out "$ROOT/scratch/tokens.json"
    --per-row --model google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52
    --template abc-halo/templates/gemma4-image-nothink.jinja --image-size 640x480)
if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "pin_code $COMMIT  (abc-halo/infra/sft/pinned_code.sh)"
    echo "ROOT=$ROOT SEED=$SEED W=$W N_SCRATCH=$N_SCRATCH RUNGS=$RUNGS UNAIDED=$UNAIDED REQUIRE_SEEN='' RSYNC_X='$RSYNC_X' \\"
    echo "  V6_EXTRA='$V6_EXTRA' BUCKET=${BUCKET:-} STAGES=scratch bash abc-halo/infra/sft/teacher_v6.sh"
    echo "\$HALO_PY ${TOKENS[*]}"
    [ -n "${BUCKET:-}" ] && echo "gsutil -m -q rsync -r -x '.*/images/.*' $ROOT/scratch/episodes $BUCKET/scratch/traces"
    exit 0
fi
# shellcheck source=pinned_code.sh
source abc-halo/infra/sft/pinned_code.sh
pin_code "$COMMIT"
cd "$PIN_ROOT"
STAGES=scratch BUCKET=${BUCKET:-} bash abc-halo/infra/sft/teacher_v6.sh
"$HALO_PY" "${TOKENS[@]}" > "$ROOT/scratch/tokens.log" 2>&1
tail -1 "$ROOT/scratch/tokens.log" | cut -c1-400
if [ -n "${BUCKET:-}" ]; then
    gcloud storage cp -q "$ROOT/scratch/tokens.json" "$ROOT/scratch/tokens.log" "$BUCKET/scratch/"
    gsutil -m -q rsync -r -x '.*/images/.*' "$ROOT/scratch/episodes" "$BUCKET/scratch/traces"
    echo "uploaded to $BUCKET/scratch/"
fi
cd "$HERE"
if [ "${VERIFY:-0}" = 1 ]; then
    gcloud storage cp -q "$PUBLISHED/episodes.jsonl" "$ROOT/published-episodes.jsonl"
    python3 abc-halo/infra/sft/compare_records.py "$ROOT/scratch/episodes.jsonl" "$ROOT/published-episodes.jsonl"
fi
