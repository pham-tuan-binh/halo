#!/usr/bin/env bash
# Reference rung solutions with and without depth, same seeds, one simulator at a time.
#
#   bash baseline-sample/depth/run_rungs.sh runs/depth/rungs.jsonl minimal minimal_depth:sim
#
# Each condition is `minimal` or `minimal_depth:<source>` (sim, sim_noisy, estimated).
# Runs reach and reach_above on the five reference scenes, seeds 0-11, under mild and
# strong. Needs an interpreter with torch for `estimated` (PYTHON, default .venv-halo).
# Expect rows appended to the output file; summarize with
#   python scripts/measure_rungs.py summarize --out <file>
set -euo pipefail
out=$1
shift
python=${PYTHON:-.venv-halo/bin/python}
scenes=(bottle_throw handover grab_from_clutter put_relative spell_cat)
for condition in "$@"; do
    policy=${condition%%:*}
    source=${condition#*:}
    [[ $source == "$condition" ]] && source=estimated
    for preset in mild strong; do
        for rung in reach_above reach; do
            for scene in "${scenes[@]}"; do
                # Wait for memory: other agents share this host.
                while (( $(free -g | awk '/Mem/{print $7}') < 6 )); do sleep 20; done
                "$python" scripts/measure_rungs.py reference --policy "$policy" \
                    --depth-source "$source" --rung "$rung" --scene "$scene" \
                    --seeds 0-11 --perturbation "$preset" --out "$out" | grep '^reference'
            done
        done
    done
done
