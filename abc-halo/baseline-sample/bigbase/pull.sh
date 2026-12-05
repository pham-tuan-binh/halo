#!/usr/bin/env bash
# Copy the study's outputs (episodes, trajectories, logs, records; no weights) from a VM to abc-halo/runs/bigbase/.
#   bash abc-halo/baseline-sample/bigbase/pull.sh abc-bigbase      # from the checkout root
set -euo pipefail
C="${1:-abc-bigbase}"
DST="abc-halo/runs/bigbase/$C"
mkdir -p "$DST"
rsync -az --exclude 'data/full-all' --exclude '*/images/*' --exclude '*.png' --exclude '*.npz' -e ssh "$C:scratch/abc-runs/bigbase/" "$DST/"
# eval/<model>/<suite> links to the run that holds it, so suites of one model from several VMs sit together
shopt -s nullglob
for d in "$DST"/eval/*/*/; do
    m=$(basename "$(dirname "$d")") s=$(basename "$d")
    mkdir -p "abc-halo/runs/bigbase/eval/$m"
    ln -sfn "../../$C/eval/$m/$s" "abc-halo/runs/bigbase/eval/$m/$s"
done
echo "pulled $C -> $DST: $(find "$DST/eval" -name episodes.jsonl | wc -l) suites"
