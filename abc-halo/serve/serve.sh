#!/usr/bin/env bash
# Serve a trained adapter as an OpenAI-compatible chat endpoint on this GPU host, the way the evals serve it: the
# adapter merged into its base (Halo's streaming merge), then Halo's vLLM 0.32.0 image with our Gemma chat template
# (reasoning off), a 65,536-token context and up to 24 images per prompt. From the checkout root (serve.sky.yaml's run).
#
# Envs: ADAPTER (gs:// folder, local folder, or Hugging Face repo id with an optional @revision; a folder holding a
# full model, config.json and no adapter_config.json, is served as is), BASE_SRC (gs:// folder of the base when the
# adapter's base is a local path, as for an RL adapter trained on a merged start), NAME (served model name),
# PORT (8000), IDLE_MINUTES (stop after this long without a request), MAX_HOURS (stop after this long in any case).
# The API key is VLLM_API_KEY in the environment (a SkyPilot secret); it is passed to the container by name only.
set -euo pipefail
: "${ADAPTER:?set ADAPTER}" "${VLLM_API_KEY:?set the VLLM_API_KEY secret}"
NAME="${NAME:-abc-one}" PORT="${PORT:-8000}" IDLE_MINUTES="${IDLE_MINUTES:-30}" MAX_HOURS="${MAX_HOURS:-12}"
S="$(bash abc-halo/infra/sky/scratch.sh)"
A="$S/serve/adapter" M="$S/serve/model"
TEMPLATE=abc-halo/templates/gemma4-image-nothink.jinja
log() { echo "[$(date -u +%H:%M:%S)] serve: $*"; }
T0=$(date +%s)

# 1. The adapter (only its two files from a checkpoint folder: the optimizer state is not needed).
sudo rm -rf "$A" && mkdir -p "$A"
case "$ADAPTER" in
gs://*)
    gcloud storage cp "$ADAPTER/adapter_config.json" "$ADAPTER/adapter_model.safetensors" "$A/" --quiet 2>/dev/null \
        || gcloud storage cp -r "$ADAPTER/*" "$A/" --quiet ;;
/*) cp -r "$ADAPTER/." "$A/" ;;
*)
    repo="${ADAPTER%@*}" rev=""; [ "$repo" != "$ADAPTER" ] && rev="${ADAPTER#*@}"
    sudo docker exec abc-halo python -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2] or None, local_dir=sys.argv[3])' "$repo" "$rev" "$A" ;;
esac
log "adapter fetched: $(ls "$A" | tr '\n' ' ')"

# 2. The model to serve: a full model as is, else the adapter merged into its base.
if [ ! -f "$A/adapter_config.json" ] && [ -f "$A/config.json" ]; then
    MODEL="$A"
else
    BASE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_model_name_or_path"])' "$A/adapter_config.json")
    REV=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("revision") or "")' "$A/adapter_config.json")
    if [[ "$BASE" == /* ]] && [ ! -f "$BASE/config.json" ]; then
        : "${BASE_SRC:?the base of this adapter is the local path $BASE: set BASE_SRC to a gs:// copy of it}"
        sudo mkdir -p "$BASE" && sudo chown "$(id -u):$(id -g)" "$BASE"
        gcloud storage cp -r "$BASE_SRC/*" "$BASE/" --quiet
        log "base copied from $BASE_SRC to $BASE"
    fi
    sudo rm -rf "$M"
    sudo docker exec -w /workspace abc-halo python scripts/after_training/merge_peft_adapters.py --streaming \
        --adapter_dir "$A" --output_dir "$M" ${REV:+--base_revision "$REV"}
    sudo docker exec -w /workspace abc-halo python -c 'import sys; from transformers import AutoProcessor; AutoProcessor.from_pretrained(sys.argv[1], revision=sys.argv[2] or None).save_pretrained(sys.argv[3])' "$BASE" "$REV" "$M"
    MODEL="$M"
    log "merged into $BASE${REV:+@$REV} in $(( $(date +%s) - T0 )) s"
fi

# 3. vLLM, as the evals run it. The key reaches the container by name (-e VLLM_API_KEY), never on a command line.
sudo docker rm -f abc-serve >/dev/null 2>&1 || true
sudo -E docker run -d --name abc-serve --gpus all --ipc=host -p "$PORT:$PORT" -e VLLM_API_KEY \
    -v "$S:$S" -v "$PWD/abc-halo/templates:/templates:ro" halo:vllm-0.32.0 \
    "$MODEL" --served-model-name "$NAME" --port "$PORT" --chat-template "/templates/$(basename "$TEMPLATE")" \
    --max-model-len 65536 --limit-mm-per-prompt.image 24 --gpu-memory-utilization 0.90 --moe-backend triton \
    --enable-prefix-caching --dtype auto >/dev/null
until curl -sf "localhost:$PORT/health" >/dev/null; do
    sudo docker ps -q -f name=abc-serve | grep -q . || { sudo docker logs --tail 40 abc-serve; log "vLLM exited"; exit 1; }
    sleep 10
done
# The endpoint must refuse a request without the key; if it does not, it is taken down rather than left open.
code=$(curl -s -o /dev/null -w '%{http_code}' "localhost:$PORT/v1/models")
if [ "$code" != 401 ]; then
    sudo docker rm -f abc-serve >/dev/null 2>&1; log "a request without the key got HTTP $code, not 401: stopped"; exit 1
fi
IP=$(curl -sf -H "Metadata-Flavor: Google" \
    http://metadata/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip || hostname -I | cut -d' ' -f1)
log "ready after $(( $(date +%s) - T0 )) s"
log "base URL: http://$IP:$PORT/v1   model: $NAME   (API key: the VLLM_API_KEY secret given at launch)"

# 4. Stop when idle or past the hard limit; the job then ends and SkyPilot's autostop takes the VM down.
served() { curl -sf "localhost:$PORT/metrics" | awk '/^vllm:request_success_total/ {s += $2} /^vllm:num_requests_running/ {r += $2} END {print s + 0, r + 0}'; }
last=$(served) idle_since=$(date +%s) deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))
while sudo docker ps -q -f name=abc-serve | grep -q .; do
    sleep 60
    now=$(served)
    if [ "$now" != "$last" ] || [ "${now#* }" != 0 ]; then last=$now idle_since=$(date +%s); fi
    if [ $(( $(date +%s) - idle_since )) -ge $(( IDLE_MINUTES * 60 )) ]; then log "no request for $IDLE_MINUTES min: stopping"; break; fi
    if [ "$(date +%s)" -ge "$deadline" ]; then log "MAX_HOURS=$MAX_HOURS reached: stopping"; break; fi
done
sudo docker rm -f abc-serve >/dev/null 2>&1 || true
log "stopped; served requests: ${last% *}"
