#!/usr/bin/env bash
# selfwin stage 1, the rollouts, on one GPU VM (rollouts.sky.yaml's run), from the checkout root; resumable.
#
# 1. The model: RL step 70 merged onto its rebuilt one-3980 start, exactly as the judged evals of step 70 merged it
#    (judged3.sh with ADAPTER + BASE_ADAPTER). The first job saves the complete merged folder to $ROOT/merged-rl70
#    (.complete marker after a file-by-file size check); later jobs copy it from there.
# 2. The scenes: $ROOT/scenes/$SCENES.jsonl (scenes.py; its sha256 must equal SCENES_SHA), cut into chunks of CHUNK
#    rows in file order, named $SCENES-NNN. This job plays chunk k when k % NSHARDS == SHARD and FIRST <= k <= LAST.
# 3. Each chunk `run.py judged-eval --items` under the judged contract in deployment mode
#    (configs/signal-v3-cap20-deploy.yaml: end_on_success false, silent cap 20, unaided, mild, T 0.7, top-p 0.95;
#    served with --max-images 24 --max-model-len 65536 and our template), then wins.py; episodes.jsonl, rows.jsonl, the PNGs
#    of the wins and the judged-eval records go to $ROOT/rollouts/$SCENES-NNN/ with a .done marker.
# BUDGET_USD: no chunk starts that could pass it at this VM's spot price (the last chunk's time as the estimate).
set -uo pipefail
: "${ROOT:?}" "${SCENES_SHA:?}"
SCENES="${SCENES:-scenes}" CHUNK="${CHUNK:-500}" SHARD="${SHARD:-0}" NSHARDS="${NSHARDS:-1}" FIRST="${FIRST:-0}" LAST="${LAST:-9999}"
T0=$(date +%s)
S="$(bash abc-halo/infra/sky/scratch.sh)"
export PATH="$HOME/.local/bin:$PATH" ABC_DOCKER="sudo -E docker" HALO_SCRATCH="$S" HF_HOME="$S/hf"
log() { echo "[$(date -u +%H:%M:%S)] selfwin rollouts shard $SHARD/$NSHARDS: $*"; }

M="$S/judged3/merged"
if [ ! -f "$M/config.json" ]; then
    if gcloud storage ls "$ROOT/merged-rl70/.complete" >/dev/null 2>&1; then
        mkdir -p "$M" && gcloud storage rsync -r "$ROOT/merged-rl70" "$M" --quiet || exit 1
        log "copied the merged model from $ROOT/merged-rl70"
    else
        TAG=selfwin RESULTS=unused SEEDS=" " ADAPTER=gs://abc-ggrpo-ckpt-0/long12/checkpoint-70 \
            BASE_ADAPTER=gs://abc-one-ckpt-0/checkpoint-3980 bash abc-halo/experiments/one/judged3.sh || exit 1
        [ -f "$M/config.json" ] || { log "merge failed"; exit 1; }
        gcloud storage rsync -r "$M" "$ROOT/merged-rl70" --quiet || exit 1
        # Complete only when every local file (dotfiles and subfolders included) is in the bucket with its size.
        python3 - "$M" "$ROOT/merged-rl70" <<'EOF' || exit 1
import json, os, subprocess, sys
root, dst = sys.argv[1], sys.argv[2]
local = {os.path.relpath(os.path.join(d, f), root): os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(root) for f in fs}
out = subprocess.run(["gcloud", "storage", "ls", "-l", "-r", dst + "/**"], capture_output=True, text=True, check=True).stdout
remote = {l.split()[-1][len(dst) + 1:]: int(l.split()[0]) for l in out.splitlines() if l.strip() and l.split()[0].isdigit()}
bad = {f: (s, remote.get(f)) for f, s in local.items() if remote.get(f) != s}
print(json.dumps({"files": len(local), "bytes": sum(local.values()), "mismatch": bad}))
sys.exit(1 if bad else 0)
EOF
        sha256sum "$M"/*.json > /tmp/merged-rl70.sha256 && gcloud storage cp /tmp/merged-rl70.sha256 "$ROOT/merged-rl70/configs.sha256" --quiet
        touch /tmp/.complete && gcloud storage cp /tmp/.complete "$ROOT/merged-rl70/.complete" --quiet || exit 1
        log "saved the merged model to $ROOT/merged-rl70"
    fi
fi

W="$S/selfwin"
mkdir -p "$W/chunks"
gcloud storage cp "$ROOT/scenes/$SCENES.jsonl" "$W/$SCENES.jsonl" --quiet || exit 1
echo "$SCENES_SHA  $W/$SCENES.jsonl" | sha256sum -c - || exit 1
python3 - "$W/$SCENES.jsonl" "$W/chunks" "$CHUNK" "$SCENES" <<'EOF'
import sys
rows = open(sys.argv[1]).read().splitlines(keepends=True)
n = int(sys.argv[3])
for k in range(0, len(rows), n):
    open(f"{sys.argv[2]}/{sys.argv[4]}-{k // n:03d}.jsonl", "w").writelines(rows[k:k + n])
EOF

zone=$(curl -sf -H "Metadata-Flavor: Google" http://metadata/computeMetadata/v1/instance/zone | sed 's|.*/||')
case "$zone" in
europe-north1*) PRICE=1.09 ;; australia-southeast2*) PRICE=1.30 ;; australia-southeast1*) PRICE=3.75 ;;
asia-south2*) PRICE=4.20 ;; europe-west9*) PRICE=4.33 ;; us-east5*) PRICE=4.47 ;; *) PRICE=3.23 ;;
esac
log "zone $zone, spot price $PRICE USD/h, budget ${BUDGET_USD:-none} USD"
last=0
for f in "$W"/chunks/"$SCENES"-*.jsonl; do
    name=$(basename "$f" .jsonl) k=$((10#${name##*-}))
    { [ $((k % NSHARDS)) -eq "$SHARD" ] && [ "$k" -ge "$FIRST" ] && [ "$k" -le "$LAST" ]; } || continue
    dst="$ROOT/rollouts/$name"
    gcloud storage ls "$dst/.done" >/dev/null 2>&1 && continue
    if [ -n "${BUDGET_USD:-}" ]; then
        python3 -c 'import sys, time; t0, last, price, budget = map(float, sys.argv[1:]); spent = (time.time() - t0) / 3600 * price; print(f"spent {spent:.2f} USD"); sys.exit(0 if spent + last / 3600 * price <= budget else 1)' \
            "$T0" "$last" "$PRICE" "$BUDGET_USD" || { log "the next chunk could pass the budget: stopping before $name"; break; }
    fi
    out="$W/run/$name" win="$W/wins/$name"
    sudo rm -rf "$out" "$win" && mkdir -p "$W/run"
    t0=$(date +%s)
    uv run --no-project --python 3.12 python abc-halo/run.py judged-eval --model "$M" \
        --chat-template abc-halo/templates/gemma4-image-nothink.jinja --reasoning-parser "" \
        --contract configs/signal-v3-cap20-deploy.yaml --items "$f" --out "$out" --keep-server > "$out.log" 2>&1
    res="$out/results/model/gitems/items/results.json"
    [ -f "$res" ] || { tail -20 "$out.log"; log "$name failed"; exit 1; }
    python3 abc-halo/experiments/selfwin/wins.py "$res" "$win" --prefix "/selfwin/$name" || exit 1
    last=$(( $(date +%s) - t0 ))
    log "$name: $(grep '^result' "$out.log" | tail -1) in $last s"
    cp "$out.log" "$win/judged-eval.log" && cp "$out"/judged.json "$out"/run.json "$win/" 2>/dev/null
    gcloud storage cp -r "$win/*" "$dst/" --quiet && touch /tmp/.done && gcloud storage cp /tmp/.done "$dst/.done" --quiet || exit 1
    sudo rm -rf "$out" "$win"
done
log "shard finished"
