#!/usr/bin/env bash
# Tables of the Gemma warm-start run, from the runs pull.sh copied to this host (CPU, seconds). From the checkout root:
#   bash abc-halo/experiments/gemma-warm/analyze.sh            # -> abc-halo/experiments/gemma-warm/results/<suite>.{json,md}
# Each model's suite is taken from whichever cluster ran it (abc-halo/runs/gemma-warm/<cluster>/eval/<model>/<suite>);
# bigbase's base Gemma on the reach rows under c3 (hub template) joins as `bigbase-base-hub`. Metrics, the 95 % row
# bootstrap and the paired differences against `base` (ours: same rows, same template and serving) are
# baseline-sample/warmstart/analyze.py's (grpo-pilot's metrics).
set -euo pipefail
R=abc-halo/runs/gemma-warm
E="$R/eval"
rm -rf "$E" && mkdir -p "$E"
for d in "$R"/*/eval/*/*/; do
    [ -f "$d/run.json" ] || continue
    suite=$(basename "$d") name=$(basename "$(dirname "$d")")
    mkdir -p "$E/$name" && ln -sfn "$(realpath "$d")" "$E/$name/$suite"
done
BB=abc-halo/runs/bigbase/eval/gemma4-26b/main-c3
[ -d "$BB" ] && mkdir -p "$E/bigbase-base-hub" && ln -sfn "$(realpath "$BB")" "$E/bigbase-base-hub/main"
mkdir -p abc-halo/experiments/gemma-warm/results
for s in main rungs2 full; do
    ls "$E"/*/"$s" >/dev/null 2>&1 || continue
    slice=rung
    [ "$s" = full ] && slice=family
    python3 abc-halo/baseline-sample/warmstart/analyze.py "$E" --suite "$s" --ref base --slice "$slice" \
        --json "abc-halo/experiments/gemma-warm/results/$s.json" | tee "abc-halo/experiments/gemma-warm/results/$s.md"
done
