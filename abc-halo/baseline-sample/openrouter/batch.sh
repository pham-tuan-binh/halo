#!/usr/bin/env bash
# Run several OpenRouter rollout conditions one after another (one SkyPilot job, so the node's memory holds one
# condition's simulators at a time). Each line of the plan file: <model> <rows.jsonl> <text|image> <out_dir>.
#
#   sky exec abc-pilot --secret OPENROUTER_API_KEY --detach-run \
#     'bash abc-halo/baseline-sample/openrouter/batch.sh ~/runs/plan.txt --samples 8 --processes 8 --concurrency 6'
#
# A condition whose <out_dir>/run.json exists is skipped, so a retried job does not pay twice.
set -uo pipefail
PLAN="$1"
shift
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
while read -r model rows observation out; do
    [ -z "${model:-}" ] && continue
    if [ -f "$out/run.json" ]; then
        echo "skip $out (done)"
        continue
    fi
    rm -rf "$out"
    echo "start model=$model rows=$rows observation=$observation out=$out"
    bash "$HERE/rollouts.sh" "$model" "$rows" "$observation" "$out" "$@" > "$out.log" 2>&1
    echo "end rc=$? out=$out episodes=$(grep -c '^episode' "$out.log")"
done < "$PLAN"
