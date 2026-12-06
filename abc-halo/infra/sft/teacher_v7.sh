#!/usr/bin/env bash
# teacher-v7: teacher-v6 (stops from evidence, landing offset, contract v3 rows, no turn count) with the acting arm's
# wrist view where the top view cannot tell (--wrist-moments): before closing, after closing / lifting, and before
# and after a release; the verify turn re-reads the target. Only the episodes those turns change are regenerated:
# grasp_lift / carry_to / full from scratch, the grasp_lift / carry_to student starts, and the bottle mid-task
# starts. Every episode unaided (minimal_v2_unaided). From the checkout root of a CPU host set up by
# abc-halo/infra/sky/host_setup.sh cpu:
#
#   sky launch -c abc-teacher-v7 abc-halo/infra/sky/cpu.sky.yaml --infra gcp --cpus 64+ --memory 256+ --use-spot \
#       -i 20 --down -y --env TARGET=setup
#   sky exec abc-teacher-v7 --name v7 'cd ~/sky_workdir && BUCKET=gs://abc-teacher-v6-0/teacher-v7 \
#       bash abc-halo/infra/sft/teacher_v7.sh && bash abc-halo/infra/sft/build_v7.sh'
#
# Stages (STAGES): inputs (the grasp student starts, the v6 bottle starts), then teacher_v6.sh's scratch, student,
# bottle under $ROOT. Outputs as teacher_v6.sh's, copied to BUCKET per stage.
set -euo pipefail
ROOT=${ROOT:-$HOME/abc-runs/teacher-v7}
STAGES=${STAGES:-inputs scratch student bottle}
SRC=${SRC:-gs://abc-teacher-v6-0/teacher-v6}
GRASP_RUNGS=${GRASP_RUNGS:-grasp_lift carry_to}
export ROOT SEED=${SEED:-707}
# teacher-v6's rung weights for the rungs the wrist turns change; ~65 % of v6's 12,000 scratch episodes.
export RUNGS=${RUNGS:-grasp_lift=0.17,carry_to=0.2,full=0.28} N_SCRATCH=${N_SCRATCH:-7800} UNAIDED=1.0
export V6_EXTRA="--wrist-moments --verify-reread-target --dataset teacher-v7 ${V7_EXTRA:-}"
export STARTS="$ROOT/inputs/starts-grasp.jsonl"
# Wrist frames push some long episodes past contract v3's 24 prompt images: render them anyway; build_v7.sh drops
# every row with a trained reading of an image the row lacks (unseen_image_readings > 0).
export REQUIRE_SEEN=""
mkdir -p "$ROOT/inputs" "$ROOT/bottle"
for stage in $STAGES; do
    case "$stage" in
    inputs)
        [ -s "$ROOT/inputs/starts-v5.jsonl" ] || gcloud storage cp -q "${V5_STARTS:-gs://abc-teacher-v6-0/teacher-v7/inputs/starts-v5.jsonl}" "$ROOT/inputs/starts-v5.jsonl"
        python3 - "$ROOT/inputs/starts-v5.jsonl" "$STARTS" "$GRASP_RUNGS" <<'PY'
import json, sys
src, out, rungs = sys.argv[1], sys.argv[2], set(sys.argv[3].split())
kept = [l for l in open(src) if json.loads(l)["task"].rsplit(".", 1)[-1] in rungs]
open(out, "w").writelines(kept)
print(f"inputs student starts {len(kept)} ({' '.join(sorted(rungs))})")
PY
        [ -s "$ROOT/bottle/starts.jsonl" ] || gcloud storage cp -q "$SRC/bottle/starts.jsonl" "$ROOT/bottle/starts.jsonl"
        echo "inputs bottle starts $(wc -l < "$ROOT/bottle/starts.jsonl")" ;;
    scratch|student|bottle)
        STAGES="$stage" bash abc-halo/infra/sft/teacher_v6.sh ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
    esac
done
