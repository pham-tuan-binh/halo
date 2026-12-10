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
    # The teacher slice's episode folders (<top>/images/<episode>), copied in parallel as one/pipeline.sh copies them.
    python3 - "$DST/mix/train.jsonl" "$TEACHER_PREFIX" > "$DST/teacher/folders.txt" <<'PY'
import json, sys
prefix, folders = sys.argv[2], set()
for line in open(sys.argv[1]):
    for m in json.loads(json.loads(line)["messages"]):
        for p in m["content"] if isinstance(m["content"], list) else []:
            if p.get("type") == "image" and p["image"].startswith(prefix):
                folders.add("/".join(p["image"][len(prefix):].split("/")[:3]))
print("\n".join(sorted(folders)))
PY
    P=32
    for parent in $(sed 's|/[^/]*$||' "$DST/teacher/folders.txt" | sort -u); do
        mkdir -p "$DST/teacher/$parent" "$DST/cp" && rm -f "$DST/cp/"*
        grep "^$parent/[^/]*$" "$DST/teacher/folders.txt" | sed "s|^|$TEACHER_SRC/|" | split -n r/$P - "$DST/cp/c."
        for c in "$DST/cp/"c.*; do gcloud storage cp -r -I "$DST/teacher/$parent/" --quiet < "$c" > "$c.log" 2>&1 & done
        wait
        ! grep -qi error "$DST/cp/"*.log || { log "teacher image copy failed"; grep -i error "$DST/cp/"*.log | head -3; exit 1; }
    done
    python3 - "$DST/mix/train.rooted.jsonl" <<'PY' || { log "images missing"; exit 1; }
import json, os, sys
missing = sum(not os.path.exists(p["image"]) for line in open(sys.argv[1]) for m in json.loads(json.loads(line)["messages"])
              for p in (m["content"] if isinstance(m["content"], list) else []) if p.get("type") == "image")
print(f"missing images: {missing}")
sys.exit(1 if missing else 0)
PY
    gcloud storage cp "$DST/wins/report.json" "$DST/rows.log" "$DST/mix/mix.json" "$DST/mix/train.jsonl" \
        "$DST/mix/teacher-ids.txt" "$ROOT/sft-data/" --quiet || exit 1
    touch "$DST/.ready"
    log "data ready: $(wc -l < "$DST/mix/train.rooted.jsonl") rows in $(( $(date +%s) - T0 )) s"
fi

OUT="$S/abc-runs/selfwin" CKPT="$CKPT" ROWS_FILE="$DST/mix/train.rooted.jsonl" IMAGE_ROOT="$DST" NO_RELOCATE=1 SHUFFLE=1 \
    TRAIN_MAXLEN=24576 NGPU="${NGPU:-4}" SAVE="${SAVE:-250}" START="$START" LR="${LR:-5e-5}" \
    bash abc-halo/experiments/gemma-warm/run.sh train
tail -3 "$S/abc-runs/selfwin/run.log" | grep -q "train: rc=0" || { log "train failed"; exit 1; }
cp "$S/abc-runs/selfwin/train.log" "$S/abc-runs/selfwin/run.log" "$S/abc-runs/selfwin/train.yaml" "$S/abc-runs/selfwin/split/split.json" "$CKPT/" 2>/dev/null
log "training done: $(ls -d "$CKPT"/checkpoint-* | sort -t- -k2 -n | tail -1)"
