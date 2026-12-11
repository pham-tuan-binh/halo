#!/usr/bin/env bash
# The judged eval (finetune.eval_command: `python abc-halo/run.py judged-eval ... --seed N`, cap-20 contract by
# default) at several seeds for one model, resumable: each finished run's output is copied to
# $RESULTS/$TAG/<folder>/ with a .done marker and skipped on a rerun. From the checkout root (judged3.sky.yaml's run).
#
# Envs: TAG (result folder name), SEEDS ("1 2 3", folders seed<N>), RESULTS (gs:// folder), and optionally
#   RUNS             "<seed>:<contract>:<folder> ..." instead of SEEDS: each run with its own contract (empty = default)
#   REASONING_PARSER vLLM's reasoning parser for a merged adapter (empty = none, as the evals serve it)
#   GENERAL=1        instead of the judged eval: abc-halo/evaluation/general_check on the merged model with its own (hub) chat
#                    template, as gemma-warm/run.sh's `general` stage ran it for base, w1, v6e and one
#   BUDGET_USD       do not start a run that could cross it at this VM's spot price (the last run's time as estimate)
# and the model:
#   base:      MODEL=google/gemma-4-26B-A4B-it REVISION=4d7ae4984b7db7de8f8457170b3f1a419ee76d52 (the command as is)
#   adapter:   ADAPTER=gs://<checkpoint folder> [BASE_SRC=gs://<base copy> for an adapter on a merged start], merged
#              here as the evals merge it and served as --model <merged> with our template.
set -uo pipefail
: "${TAG:?}" "${RESULTS:?}"
T0=$(date +%s)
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
            sudo mkdir -p "$BASE" && sudo chown "$(id -u):$(id -g)" "$BASE"
            if [ -n "${BASE_ADAPTER:-}" ]; then
                # The merged start rebuilt as gemma-rl's run.sh `start` builds it: the SFT adapter folded into base
                # Gemma (streaming), the hub processor beside it.
                BA="$S/judged3/base-adapter"
                sudo rm -rf "$BA" && mkdir -p "$BA"
                gcloud storage cp "$BASE_ADAPTER/adapter_config.json" "$BASE_ADAPTER/adapter_model.safetensors" "$BA/" --quiet || exit 1
                BREV=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("revision") or "")' "$BA/adapter_config.json")
                BHUB=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_model_name_or_path"])' "$BA/adapter_config.json")
                sudo rm -rf "$BASE"
                sudo docker exec -w /workspace abc-halo python scripts/after_training/merge_peft_adapters.py --streaming \
                    --adapter_dir "$BA" --output_dir "$BASE" ${BREV:+--base_revision "$BREV"} || exit 1
                sudo docker exec -w /workspace abc-halo python -c 'import sys; from transformers import AutoProcessor; AutoProcessor.from_pretrained(sys.argv[1], revision=sys.argv[2] or None).save_pretrained(sys.argv[3])' "$BHUB" "$BREV" "$BASE" || exit 1
                log "rebuilt the base $BASE from $BASE_ADAPTER onto $BHUB@$BREV"
            else
                : "${BASE_SRC:?the base of this adapter is the local path $BASE: set BASE_ADAPTER (the SFT adapter it was merged from) or BASE_SRC (a gs:// copy)}"
                gcloud storage cp -r "$BASE_SRC/*" "$BASE/" --quiet || exit 1
            fi
        fi
        t0=$(date +%s)
        sudo docker exec -w /workspace abc-halo python scripts/after_training/merge_peft_adapters.py --streaming \
            --adapter_dir "$A" --output_dir "$M" ${REV:+--base_revision "$REV"} || exit 1
        sudo docker exec -w /workspace abc-halo python -c 'import sys; from transformers import AutoProcessor; AutoProcessor.from_pretrained(sys.argv[1], revision=sys.argv[2] or None).save_pretrained(sys.argv[3])' "$BASE" "$REV" "$M" || exit 1
        log "merged $ADAPTER onto $BASE${REV:+@$REV} in $(( $(date +%s) - t0 )) s"
    fi
    ARGS=(--model "$M" --chat-template abc-halo/templates/gemma4-image-nothink.jinja --reasoning-parser "${REASONING_PARSER:-}")
else
    ARGS=(--model "${MODEL:?}" ${REVISION:+--revision "$REVISION"})
fi

if [ "${GENERAL:-0}" = 1 ]; then
    dst="$RESULTS/$TAG/general"
    gcloud storage ls "$dst/.done" >/dev/null 2>&1 && { log "general check done already"; exit 0; }
    G="$S/judged3/general-run"
    sudo rm -rf "$G" && mkdir -p "$G/merged" && ln -sfn "${M:?GENERAL=1 needs ADAPTER}" "$G/merged/$TAG"
    t0=$(date +%s)
    OUT="$G" CKPT="$G/ckpt" GPU=0 PORT=8000 HUB_TEMPLATE=1 bash abc-halo/train/sft_steps.sh general "$TAG"
    log "general: $(tail -1 "$G/general-$TAG-hub.log") in $(( $(date +%s) - t0 )) s"
    [ -f "$G/general/$TAG-hub/scores.json" ] || exit 1
    cp "$G/general-$TAG-hub.log" "$G/general/$TAG-hub/general.log"
    gcloud storage cp -r "$G/general/*" "$dst/" --quiet && touch /tmp/.done && gcloud storage cp /tmp/.done "$dst/.done" --quiet
    exit 0
fi

# Spot price of this VM's region ($/h, sky show-gpus Dec 8), for the budget stop.
zone=$(curl -sf -H "Metadata-Flavor: Google" http://metadata/computeMetadata/v1/instance/zone | sed 's|.*/||')
case "$zone" in
europe-north1*) PRICE=1.09 ;; australia-southeast2*) PRICE=1.30 ;; australia-southeast1*) PRICE=3.75 ;;
asia-south2*) PRICE=4.20 ;; europe-west9*) PRICE=4.33 ;; us-east5*) PRICE=4.47 ;; *) PRICE=3.23 ;;
esac
log "zone $zone, spot price $PRICE USD/h, budget ${BUDGET_USD:-none} USD"
RUNS="${RUNS:-$(for x in $SEEDS; do printf '%s::seed%s ' "$x" "$x"; done)}"
last_run=0
for run in $RUNS; do
    IFS=: read -r seed contract folder <<< "$run"
    dst="$RESULTS/$TAG/$folder"
    gcloud storage ls "$dst/.done" >/dev/null 2>&1 && { log "$folder done already"; continue; }
    if [ -n "${BUDGET_USD:-}" ]; then
        if ! python3 -c 'import sys, time; t0, last, price, budget = map(float, sys.argv[1:]); spent = (time.time() - t0) / 3600 * price; print(f"spent {spent:.2f} USD"); sys.exit(0 if spent + last / 3600 * price <= budget else 1)' \
            "$T0" "$last_run" "$PRICE" "$BUDGET_USD"; then
            log "the next run could pass the budget: stopping before $folder"
            break
        fi
    fi
    out="$S/judged3/$TAG/$folder"
    sudo rm -rf "$out" && mkdir -p "$(dirname "$out")"
    t0=$(date +%s)
    uv run --no-project --python 3.12 python abc-halo/run.py judged-eval "${ARGS[@]}" --seed "$seed" \
        ${contract:+--contract "$contract" --max-images 24 --max-model-len 65536} --out "$out" > "$out.log" 2>&1
    last_run=$(( $(date +%s) - t0 ))
    log "$folder: $(grep '^result' "$out.log" | tail -1) in $last_run s"
    [ -f "$out/judged.json" ] || { tail -20 "$out.log"; log "$folder failed"; exit 1; }
    cp "$out.log" "$out/judged-eval.log"
    gcloud storage cp -r "$out/*" "$dst/" --quiet && touch /tmp/.done && gcloud storage cp /tmp/.done "$dst/.done" --quiet
done
log "runs finished: $RUNS"
