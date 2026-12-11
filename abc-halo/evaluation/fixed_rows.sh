#!/usr/bin/env bash
# The fixed eval rows: three suites the generator rebuilds bit for bit, checked against fixed-rows.sha256.
# From the checkout root:
#
#   bash abc-halo/evaluation/fixed_rows.sh DIR            # on a training host, inside the container `abc-halo`
#   bash abc-halo/evaluation/fixed_rows.sh DIR --local    # on any CPU machine, through `uv run` (needs ABC_ROOT)
#
#   DIR/eval/eval.jsonl     reach_above and reach, generator seed 1602, 100 rows
#   DIR/rungs2/eval.jsonl   touch and grasp_lift, generator seed 1603, 32 rows
#   DIR/full/eval.jsonl     the first 10 rows of each of five full tasks, from 60 rows at generator seed 1604
set -euo pipefail
d="${1:?usage: fixed_rows.sh DIR [--local]}"
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ "${2:-}" = --local ]; then
    d="$(mkdir -p "$d" && cd "$d" && pwd)"
    PY=(env ABC_RL_PROFILE=render_lite uv run --project "$HERE/.." python "$HERE/../dataset/scripts/make_dataset.py")
    AS=()
else
    # The data directory belongs to the container's root user.
    PY=(sudo docker exec -w /workspace -e ABC_RL_PROFILE=render_lite abc-halo python abc-halo/dataset/scripts/make_dataset.py)
    AS=(sudo)
fi
suite() {  # suite <out dir> <generator seed> <rows> <rung mix>
    "${PY[@]}" --out "$1" --splits eval --generator-seed "$2" --eval-rows "$3" --rung-mix "$4" \
        --eval-perturbation mild --eval-sdk-profile minimal_v2_unaided --screen
}
[ -s "$d/eval/eval.jsonl" ] || suite "$d/eval" 1602 100 reach_above=0.5,reach=0.5
[ -s "$d/rungs2/eval.jsonl" ] || suite "$d/rungs2" 1603 32 touch=0.5,grasp_lift=0.5
if [ ! -s "$d/full/eval.jsonl" ]; then
    suite "$d/full-all" 1604 60 full=1.0
    python3 - "$d/full-all/eval.jsonl" <<'PY' | "${AS[@]}" tee "$d/full.jsonl" > /dev/null
import json, sys
tasks = ("handover", "bottle_placement", "bottle_throw", "grab_from_clutter", "put_relative")
rows = [r for r in map(json.loads, open(sys.argv[1])) if r["task"] in tasks]
for t in tasks:
    for r in [r for r in rows if r["task"] == t][:10]:
        print(json.dumps(r))
PY
    "${AS[@]}" mkdir -p "$d/full" && "${AS[@]}" mv "$d/full.jsonl" "$d/full/eval.jsonl"
fi
(cd "$d" && sha256sum -c "$HERE/fixed-rows.sha256")
