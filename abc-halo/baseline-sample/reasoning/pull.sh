#!/usr/bin/env bash
# Copy a VM's outputs (episodes, trajectories, replies, logs, records; no images, no weights) to
# abc-halo/runs/reasoning/<cluster>/ and link eval/<model>-<mode>/<suite> there.
#   bash abc-halo/baseline-sample/reasoning/pull.sh abc-reason-gemma      # from the checkout root
set -euo pipefail
C="${1:?cluster}"
DST="abc-halo/runs/reasoning/$C"
mkdir -p "$DST"
rsync -az --exclude 'data/full-all' --exclude 'gw/merged' --exclude 'gw/adapters' --exclude '*.png' --exclude '*.npz' \
    --exclude 'probe/states/scenes' -e ssh "$C:scratch/abc-runs/reasoning/" "$DST/"
shopt -s nullglob
for d in "$DST"/eval/*/*/; do
    m=$(basename "$(dirname "$d")") s=$(basename "$d")
    mkdir -p "abc-halo/runs/reasoning/eval/$m"
    ln -sfn "../../$C/eval/$m/$s" "abc-halo/runs/reasoning/eval/$m/$s"
done
echo "pulled $C -> $DST: $(find "$DST/eval" -name episodes.jsonl 2>/dev/null | wc -l) suites"
