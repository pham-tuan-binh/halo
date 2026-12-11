#!/usr/bin/env bash
# selfwin phase 3, the step after a pass: the fixed rows (reach 1602, touch/grasp_lift 1603, full 1604) at deployment
# cap 20, T 0.7, 8 samples a row, through gemma-rl/run.sh's own `eval` path (the path RL step 70's `finaleval20` ran,
# results gs://abc-ggrpo-ckpt-0/eval/long12-step70-deploy20/), so evaltable.py pairs the two by row.
# From the checkout root (fixed20.sky.yaml's run), one job per suite group:
#
#   SUITES="main rungs2" bash abc-halo/experiments/selfwin/fixed20.sh
#   SUITES=full          bash abc-halo/experiments/selfwin/fixed20.sh
#
# Envs: ADAPTER (gs:// selfwin checkpoint), NAME (its tag), ROOT (gs://.../selfwin: merged-rl70 is the adapter's base;
# results to $ROOT/fixed20/eval/<NAME>-deploy20/<suite>, a finished suite is restored and skipped on a rerun).
set -uo pipefail
: "${ADAPTER:?}" "${NAME:?}" "${ROOT:?}" "${SUITES:?}"
S="$(bash abc-halo/infra/sky/scratch.sh)" CHECKOUT="$(pwd)"
export PATH="$HOME/.local/bin:$PATH"
EXEC=(sudo docker exec -w /workspace abc-halo)
RES="$S/fixed20-res" DST="$ROOT/fixed20"
M="$S/merged/$NAME" A="$S/adapters/$NAME-src"
log() { echo "[$(date -u +%H:%M:%S)] selfwin fixed20 $NAME: $*"; }

if [ ! -f "$M/config.json" ]; then
    sudo rm -rf "$A" "$M" && mkdir -p "$A"
    gcloud storage cp "$ADAPTER/adapter_config.json" "$ADAPTER/adapter_model.safetensors" "$A/" --quiet || exit 1
    BASE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_model_name_or_path"])' "$A/adapter_config.json")
    if [ ! -f "$BASE/config.json" ]; then
        sudo mkdir -p "$BASE" && sudo chown "$(id -u):$(id -g)" "$BASE"
        gcloud storage ls "$ROOT/merged-rl70/.complete" >/dev/null 2>&1 || { log "no complete merged-rl70"; exit 1; }
        gcloud storage rsync -r "$ROOT/merged-rl70" "$BASE" --quiet || exit 1
    fi
    sudo mkdir -p "$(dirname "$M")"
    "${EXEC[@]}" python scripts/after_training/merge_peft_adapters.py --streaming --adapter_dir "$A" --output_dir "$M" || exit 1
    "${EXEC[@]}" python -c 'import sys; from transformers import AutoProcessor; AutoProcessor.from_pretrained(sys.argv[1]).save_pretrained(sys.argv[2])' "$BASE" "$M" || exit 1
    log "merged $ADAPTER onto $BASE"
fi

# The fixed rows from the copies in $ROOT/inputs/excl (sha256 equal to bigbase/rows.sha256, which run.sh's data() checks
# again): warmstart's `data` would also build its resets rows, whose source study.jsonl is not in the checkout.
D="$S/abc-runs/gemma-rl/data"
for p in eval:fixed_eval rungs2:fixed_rungs2 full:fixed_full; do
    mkdir -p "$D/${p%%:*}"   # as the user: run.sh writes its run.log into this tree
    gcloud storage cp "$ROOT/inputs/excl/${p##*:}.jsonl" "$D/${p%%:*}/eval.jsonl" --quiet || exit 1
done
(cd "$D" && sha256sum -c "$CHECKOUT/abc-halo/baseline-sample/bigbase/rows.sha256") || { log "fixed rows differ"; exit 1; }

# A rerun after a recovery: finished suites come back from the bucket, and run.sh's rollouts() skips them.
mkdir -p "$RES/eval"
gcloud storage rsync -r "$DST/eval" "$RES/eval" --quiet 2>/dev/null || true
RLCKPT="$RES" START="$NAME" GPU=0 PORT=8000 DEPLOY=1 MAX_TURNS=20 MAXLEN=65536 TAG=-deploy20 \
    bash abc-halo/experiments/gemma-rl/run.sh eval start $SUITES
rc=0
for s in $SUITES; do
    f="$RES/eval/$NAME-deploy20/$s.log"
    if grep -q run_done "$f" 2>/dev/null; then log "$s: $(tail -n 1 "$f")"; else log "$s: not finished"; rc=1; fi
done
gcloud storage rsync -r "$RES/eval" "$DST/eval" --quiet || { log "upload failed"; exit 1; }
log "results in $DST/eval/$NAME-deploy20"
exit "$rc"
