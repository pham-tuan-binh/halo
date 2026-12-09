#!/usr/bin/env bash
# The judged eval (finetune.eval_command: `python abc-halo/run.py judged-eval ... --seed N`, cap-20 contract by
# default) at several seeds for one model, resumable: each finished seed's output is copied to
# $RESULTS/$TAG/seed<N>/ with a .done marker and skipped on a rerun. From the checkout root (judged3.sky.yaml's run).
#
# Envs: TAG (result folder name), SEEDS ("1 2 3"), RESULTS (gs:// folder), and the model:
#   base:      MODEL=google/gemma-4-26B-A4B-it REVISION=4d7ae4984b7db7de8f8457170b3f1a419ee76d52 (the command as is)
#   adapter:   ADAPTER=gs://<checkpoint folder> [BASE_SRC=gs://<base copy> for an adapter on a merged start], merged
#              here as the evals merge it and served as --model <merged> with our template and no reasoning parser.
set -uo pipefail
: "${TAG:?}" "${RESULTS:?}"
SEEDS="${SEEDS:-1 2 3}"
S="$(bash abc-halo/infra/sky/scratch.sh)"
export PATH="$HOME/.local/bin:$PATH" ABC_DOCKER="sudo -E docker" HALO_SCRATCH="$S" HF_HOME="$S/hf"
log() { echo "[$(date -u +%H:%M:%S)] judged3 $TAG: $*"; }

if [ -n "${ADAPTER:-}" ]; then
    A="$S/judged3/adapter" M="$S/judged3/merged"
    if [ ! -f "$M/config.json" ]; then
        sudo rm -rf "$A" "$M" && mkdir -p "$A"
        gcloud storage cp "$ADAPTER/adapter_config.json" "$ADAPTER/adapter_model.safetensors" "$A/" --quiet || exit 1
        BASE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_model_name_or_path"])' "$A/adapter_config.json")
        REV=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("revision") or "")' "$A/adapter_config.json")
        if [[ "$BASE" == /* ]] && [ ! -f "$BASE/config.json" ]; then
            : "${BASE_SRC:?the base of this adapter is the local path $BASE: set BASE_SRC to a gs:// copy of it}"
            sudo mkdir -p "$BASE" && sudo chown "$(id -u):$(id -g)" "$BASE"
            gcloud storage cp -r "$BASE_SRC/*" "$BASE/" --quiet || exit 1
        fi
        t0=$(date +%s)
        sudo docker exec -w /workspace abc-halo python scripts/after_training/merge_peft_adapters.py --streaming \
            --adapter_dir "$A" --output_dir "$M" ${REV:+--base_revision "$REV"} || exit 1
        sudo docker exec -w /workspace abc-halo python -c 'import sys; from transformers import AutoProcessor; AutoProcessor.from_pretrained(sys.argv[1], revision=sys.argv[2] or None).save_pretrained(sys.argv[3])' "$BASE" "$REV" "$M" || exit 1
        log "merged in $(( $(date +%s) - t0 )) s"
    fi
    ARGS=(--model "$M" --chat-template abc-halo/templates/gemma4-image-nothink.jinja --reasoning-parser "")
else
    ARGS=(--model "${MODEL:?}" ${REVISION:+--revision "$REVISION"})
fi

for seed in $SEEDS; do
    dst="$RESULTS/$TAG/seed$seed"
    gcloud storage ls "$dst/.done" >/dev/null 2>&1 && { log "seed $seed done already"; continue; }
    out="$S/judged3/$TAG/seed$seed"
    sudo rm -rf "$out" && mkdir -p "$(dirname "$out")"
    t0=$(date +%s)
    uv run --no-project --python 3.12 python abc-halo/run.py judged-eval "${ARGS[@]}" --seed "$seed" --out "$out" \
        > "$out.log" 2>&1
    log "seed $seed: $(grep '^result' "$out.log" | tail -1) in $(( $(date +%s) - t0 )) s"
    [ -f "$out/judged.json" ] || { tail -20 "$out.log"; log "seed $seed failed"; exit 1; }
    cp "$out.log" "$out/judged-eval.log"
    gcloud storage cp -r "$out/*" "$dst/" --quiet && touch /tmp/.done && gcloud storage cp /tmp/.done "$dst/.done" --quiet
done
log "all seeds done: $SEEDS"
