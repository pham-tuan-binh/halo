#!/usr/bin/env bash
# selfwin stage 2, the SFT, on a 4x H100 VM (sft.sky.yaml's run), from the checkout root; resumable (each step skips
# what it finds done, and training resumes from the newest checkpoint in $CKPT).
#
# 1. The start: RL step 70 merged ($ROOT/merged-rl70, written complete by rollouts.sh), copied to $START.
# 2. The rows: every rollout chunk in $ROOT/rollouts -> rows.py (the win definition, the filters and the published
#    set's checks) -> mix.py (all wins + round(PER_WIN x wins) teacher rows, stratified, seed 0) -> the teacher
#    slice's image folders copied from the published set's source bucket; every image checked present.
# 3. Training: gemma-warm/run.sh train with run `one`'s recipe (configs/sft-image-lora.yaml: r32/a64, native expert
#    LoRA, 8 rows per step, seed 0, cosine, one epoch) at max_length 24,576, lr $LR, from $START.
# The rows and their reports go to $ROOT/sft-data/; checkpoints to the bucket mounted at $CKPT.
set -uo pipefail
: "${ROOT:?}" "${CKPT:?}"
S="$(bash abc-halo/infra/sky/scratch.sh)"
export PATH="$HOME/.local/bin:$PATH"
START="$S/merged-rl70" DST="$S/selfwin-data"
TEACHER_SRC=gs://abc-teacher-v6-0/teacher-one/bulk-fixed-r2 TEACHER_PREFIX=/home/gcpuser/abc-runs/r2/
EXEC=(sudo docker exec -w /workspace abc-halo)
log() { echo "[$(date -u +%H:%M:%S)] selfwin sft: $*"; }

if [ ! -f "$START/.complete" ]; then
    gcloud storage ls "$ROOT/merged-rl70/.complete" >/dev/null 2>&1 || { log "no complete merged-rl70"; exit 1; }
    mkdir -p "$START" && gcloud storage rsync -r "$ROOT/merged-rl70" "$START" --quiet || exit 1
    log "start model copied"
fi

if [ ! -f "$DST/.ready" ]; then
    T0=$(date +%s)
    mkdir -p "$DST/chunks" "$DST/teacher"
    gcloud storage rsync -r "$ROOT/rollouts" "$DST/chunks" --quiet || exit 1
    for d in "$DST"/chunks/*/; do [ -f "$d/.done" ] || { log "chunk $d not done"; exit 1; }; done
    gcloud storage cp -r "$ROOT/inputs/excl" "$ROOT/inputs/judged-items" "$DST/" --quiet || exit 1
    "${EXEC[@]}" python abc-halo/experiments/selfwin/rows.py "$DST/chunks" "$DST/wins" \
        --excl "$DST/excl" --judged "$DST/judged-items" > "$DST/rows.log" 2>&1 || { tail "$DST/rows.log"; exit 1; }
    gcloud storage cp "$TEACHER_SRC/data/train.jsonl" "$DST/teacher/train.jsonl" --quiet || exit 1
    python3 abc-halo/experiments/selfwin/mix.py "$DST/wins/train.jsonl" "$DST/teacher/train.jsonl" "$DST/mix" \
        --per-win "${PER_WIN:-0.5}" --seed 0 || exit 1
    sed "s|$TEACHER_PREFIX|$DST/teacher/|g" "$DST/mix/train.jsonl" > "$DST/mix/train.rooted.jsonl"
    # Copied in rounds: each round copies the folders that still miss an image (16 parallel `cp -I`; a burst of token
    # refreshes from many copies at once has failed DNS lookups), and the job stops after 4 rounds with any missing.
    for round in 1 2 3 4; do
        python3 - "$DST/mix/train.rooted.jsonl" "$DST/teacher/" > "$DST/teacher/todo.txt" <<'PY2'
import json, os, sys
root, todo = sys.argv[2], set()
for line in open(sys.argv[1]):
    for m in json.loads(json.loads(line)["messages"]):
        for p in m["content"] if isinstance(m["content"], list) else []:
            if p.get("type") == "image" and not os.path.exists(p["image"]):
                if not p["image"].startswith(root):
                    sys.exit(f"missing image outside the teacher copy: {p['image']}")
                todo.add("/".join(p["image"][len(root):].split("/")[:3]))
print("\n".join(sorted(todo)))
PY2
        [ $? -eq 0 ] || { log "a win's image is missing"; exit 1; }
        n=$(grep -c . "$DST/teacher/todo.txt")
        log "teacher images, round $round: $n folders to copy"
        [ "$n" -eq 0 ] && break
        [ "$round" -eq 4 ] && { log "teacher images still missing after 3 rounds"; exit 1; }
        for parent in $(sed 's|/[^/]*$||' "$DST/teacher/todo.txt" | sort -u); do
            mkdir -p "$DST/teacher/$parent" "$DST/cp" && rm -f "$DST/cp/"*
            grep "^$parent/[^/]*$" "$DST/teacher/todo.txt" | sed "s|^|$TEACHER_SRC/|" | split -n r/16 - "$DST/cp/c."
            for c in "$DST/cp/"c.*; do gcloud storage cp -r -I "$DST/teacher/$parent/" --quiet < "$c" > "$c.log" 2>&1 & done
            wait
        done
    done
    gcloud storage cp "$DST/wins/report.json" "$DST/rows.log" "$DST/mix/mix.json" "$DST/mix/train.jsonl" \
        "$DST/mix/teacher-ids.txt" "$ROOT/sft-data/" --quiet || exit 1
    touch "$DST/.ready"
    log "data ready: $(wc -l < "$DST/mix/train.rooted.jsonl") rows in $(( $(date +%s) - T0 )) s"
fi

OUT="$S/abc-runs/selfwin" CKPT="$CKPT" ROWS_FILE="$DST/mix/train.rooted.jsonl" IMAGE_ROOT="$DST" NO_RELOCATE=1 SHUFFLE=1 \
    TRAIN_MAXLEN=24576 NGPU="${NGPU:-4}" SAVE="${SAVE:-250}" START="$START" LR="${LR:-5e-5}" \
    bash abc-halo/experiments/gemma-warm/run.sh train
grep -q "train: rc=0" <(tail -n 3 "$S/abc-runs/selfwin/run.log") || { log "train failed"; exit 1; }
# The final checkpoint goes to the bucket directly: the cached mount uploads in the background, and the VM can go
# down (end of job, autodown) before it has (job 44 lost checkpoint-1486's weights that way). Sizes are checked.
F=$(ls -d "$S"/abc-runs/selfwin/train/checkpoint-* | sort -t- -k2 -n | tail -n 1)
[ -f "$F/adapter_model.safetensors" ] || { log "no final checkpoint"; exit 1; }
gcloud storage rsync -r "$F" "${CKPT_URL:?}/$(basename "$F")" --quiet || { log "final checkpoint upload failed"; exit 1; }
python3 - "$F" "$CKPT_URL/$(basename "$F")" <<'PY3' || { log "final checkpoint in the bucket differs"; exit 1; }
import os, subprocess, sys
local = {f: os.path.getsize(os.path.join(sys.argv[1], f)) for f in os.listdir(sys.argv[1]) if os.path.isfile(os.path.join(sys.argv[1], f))}
out = subprocess.run(["gcloud", "storage", "ls", "-l", sys.argv[2] + "/*"], capture_output=True, text=True, check=True).stdout
remote = {l.split()[-1].rsplit("/", 1)[-1]: int(l.split()[0]) for l in out.splitlines() if l.strip() and l.split()[0].isdigit()}
bad = {f: (n, remote.get(f)) for f, n in local.items() if remote.get(f) != n}
print("final checkpoint files", len(local), "mismatch", bad)
sys.exit(1 if bad else 0)
PY3
for f in train.log run.log train.yaml split/split.json; do
    gcloud storage cp "$S/abc-runs/selfwin/$f" "$CKPT_URL/logs/" --quiet || true
done
log "training done: $CKPT_URL/$(basename "$F")"
exit 0
