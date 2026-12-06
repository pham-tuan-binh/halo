#!/usr/bin/env bash
# Tables of the teacher-v6 Gemma run against the first run (step 2678) and base Gemma, from what pull.sh copied here.
#   bash abc-halo/experiments/gemma-v6/analyze.sh [FINAL]      # FINAL: the last step (2644)
# One eval root, abc-halo/runs/gemma-v6/eval/<model>/<suite>: this run's models as v6-<name>, the first run's as
# w1-<name> (base = the first run's base Gemma, same rows, template and serving). Writes results/ here:
#   standard-<suite>.md  warmstart/analyze.py, paired vs base and (second table) vs w1-step2678
#   deploy.md            deploy_table.py: v6 standard / cap 7 / cap 20 (paired cap 20 vs cap 7, cap 7 vs standard)
#   deploy-vs-w1.md      deploy_table.py: w1 vs v6 at the same cap (cap 7, cap 20)
set -euo pipefail
F="${1:-2644}"
R=abc-halo/runs
E="$R/gemma-v6/eval"
OUTD=abc-halo/experiments/gemma-v6/results
rm -rf "$E" && mkdir -p "$E" "$OUTD"
link() {  # link PREFIX RUNS_DIR...
    local pre="$1" d suite name
    shift
    for d in "$@"; do
        [ -f "$d/run.json" ] || [ -f "$d/episodes.jsonl" ] || continue
        suite=$(basename "$d") name=$(basename "$(dirname "$d")")
        name="${name/-deploy20b/-deploy20}"   # a cap-20 suite rerun under another tag
        mkdir -p "$E/$pre$name" && ln -sfn "$(realpath "$d")" "$E/$pre$name/$suite"
    done
}
link v6- "$R"/gemma-v6/*/eval/*/*/
link w1- "$R"/gemma-warm/*/eval/*/*/
mv "$E/w1-base" "$E/base" 2>/dev/null || true
for s in main rungs2 full; do
    slice=rung; [ "$s" = full ] && slice=family
    python3 abc-halo/baseline-sample/warmstart/analyze.py "$E" --suite "$s" --ref base --slice "$slice" \
        --json "$OUTD/standard-$s.json" > "$OUTD/standard-$s.md"
    python3 abc-halo/baseline-sample/warmstart/analyze.py "$E" --suite "$s" --ref w1-step2678 --slice "$slice" \
        --models w1-step2678 v6-step1250 "v6-step$F" --json "$OUTD/standard-vs-w1-$s.json" > "$OUTD/standard-vs-w1-$s.md" || true
done
python3 abc-halo/experiments/gemma-warm/deploy_table.py "$E" --runs "v6-step$F-deploy7" "v6-step$F-deploy20" \
    --standard "v6-step$F" --json "$OUTD/deploy.json" > "$OUTD/deploy.md" || true
for cap in 7 20; do
    python3 abc-halo/experiments/gemma-warm/deploy_table.py "$E" --runs "w1-step2678-deploy$cap" "v6-step$F-deploy$cap" \
        --json "$OUTD/deploy-vs-w1-cap$cap.json" > "$OUTD/deploy-vs-w1-cap$cap.md" || true
done
ls -la "$OUTD"
