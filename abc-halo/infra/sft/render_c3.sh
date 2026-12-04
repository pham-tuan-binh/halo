#!/usr/bin/env bash
# Render an existing teacher run (OUT with episodes/ and episodes.jsonl) under rollout contract v3 into
# $OUT/sft-c3: one row per episode, every image kept, no turn count, no trained turn reading an image the row
# lacks; perception rows without offset questions. From the checkout root of the host holding the traces:
#
#   sky exec <cluster> --workdir . --env OUT=/home/gcpuser/abc-runs/<run> 'cd ~/sky_workdir && bash abc-halo/infra/sft/render_c3.sh'
set -euo pipefail
OUT=${OUT:?set OUT to a teacher run directory}
CONTRACT=${CONTRACT:-abc-halo/baseline-sample/signal/configs/signal-v3.yaml}
KINDS=${PERCEPTION_KINDS:-target,object,grippers,half,angle,held,moved,absent}
W=${W:-$(( $(nproc --all) - 2 ))}
[ "$W" -ge 1 ] || W=1
SIM=${ABC_PY:-abc-halo/.venv/bin/python}
HALO=${HALO_PY:-abc-halo/.venv-halo/bin/python}
T=abc-halo/scripts/make_teacher_dataset.py
ABC_ROOT=${ABC_ROOT:-$($SIM -c "import sys; sys.path.insert(0, 'abc-halo'); from pipeline.stages import abc_root; print(abc_root())")}
export ABC_ROOT
[ -d "$OUT/sft" ] && [ ! -d "$OUT/sft-v2" ] && mv "$OUT/sft" "$OUT/sft-v2"
rm -rf "$OUT/sft"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/stages.log"; }
$HALO $T rows --out "$OUT" --grpo-config "$CONTRACT" --history-redaction 0 --workers "$W" \
    --full-episode-rows --require-seen-images > "$OUT/rows-c3.log" 2>&1
log "c3 $(tail -1 "$OUT/rows-c3.log")"
$HALO $T perception --out "$OUT" --grpo-config "$CONTRACT" --kinds "$KINDS" --workers "$W" > "$OUT/perception-c3.log" 2>&1
log "c3 $(tail -1 "$OUT/perception-c3.log")"
mv "$OUT/sft" "$OUT/sft-c3"
log "c3 done"
