#!/usr/bin/env bash
# Stage 1, SFT (run `one`), end to end on one host, resumable: copy the data, train (from the newest checkpoint in the
# bucket), merge the final step, the four evals (one GPU each, or SERIAL=1 one after another on GPU 0), the judged eval
# and the general check. Every finished stage is copied to $CKPT/results/<stage>/ and skipped on a rerun, so a managed
# spot job that is preempted and recovered on a new host picks up where it stopped. From the checkout root; launched
# by train/sft.sky.yaml, whose header holds the command.
#
# Data (envs): ROWS_SRC=hf://datasets/OWNER/NAME@REVISION: the published dataset's `sft` config, written back as rows
# and PNGs under $DST (dataset/publish/materialize.py); TRAIN_SHA / VAL_SHA are the written files' sha256. A private
# repo needs HF_TOKEN (sky ... --secret HF_TOKEN).
# Or ROWS_SRC=gs://<folder holding train.jsonl and validation.jsonl> from dataset/generate.sh, with IMG_SRC (gs://
# prefix the rows' images live under) and ROW_PREFIX (the absolute image prefix written in the rows).
# Small test: EVAL_ROWS (rows per eval suite), GENERAL_ARGS="--limit N", JUDGED_ARGS="--rows N", TRAIN_ARGS
# (e.g. --max_steps=6), SERIAL=1.
set -uo pipefail
R=abc-halo/train/sft_steps.sh
RES="$CKPT/results"
DST=/home/gcpuser/scratch/bulk
log() { echo "[$(date -u +%H:%M:%S)] pipeline: $*"; }
done_mark() { [ -f "$RES/$1/.done" ]; }
save() {  # save STAGE PATH...: copy the stage's outputs to the bucket, then mark it done
    local stage="$1" d
    shift
    sudo mkdir -p "$RES/$stage"
    for d in "$@"; do [ -e "$d" ] && sudo cp -r "$d" "$RES/$stage/"; done
    sudo touch "$RES/$stage/.done"
    log "saved $stage"
}

# 0. The rows, hash-checked, with their image prefix rewritten to this host's copy (so NO_RELOCATE=1), and the image
# folders they use, copied once per host onto the scratch volume the training container mounts.
if [ ! -f "$DST/.copied" ]; then
    T0=$(date +%s)
    mkdir -p "$DST/data"
    if [[ "$ROWS_SRC" == hf://* ]]; then
    (cd abc-halo && PATH="$HOME/.local/bin:$PATH" uv run --no-project --python 3.12 --with datasets==5.2.0 --with pyarrow==24.0.0 \
        --with huggingface_hub==1.33.0 --with pillow==13.0.0 --with pyyaml==6.0.4 \
        python -m dataset.publish.materialize "$ROWS_SRC" "$DST") || { log "hub download failed"; exit 1; }
    (cd "$DST/data" && printf '%s  train.jsonl\n%s  validation.jsonl\n' "$TRAIN_SHA" "$VAL_SHA" | sha256sum -c) \
        || { log "data hash mismatch: $(cd "$DST/data" && sha256sum train.jsonl validation.jsonl | tr '\n' ' ')"; exit 1; }
    for f in train validation; do cp "$DST/data/$f.jsonl" "$DST/data/$f.one.jsonl"; done
    find "$DST" -mindepth 3 -maxdepth 3 -path "$DST/*/images/*" -type d > "$DST/folders.txt"   # for the log line
    else
    gcloud storage cp "$ROWS_SRC/train.jsonl" "$ROWS_SRC/validation.jsonl" "$DST/data/" --quiet || { log "rows copy failed"; exit 1; }
    (cd "$DST/data" && printf '%s  train.jsonl\n%s  validation.jsonl\n' "$TRAIN_SHA" "$VAL_SHA" | sha256sum -c) \
        || { log "data hash mismatch"; exit 1; }
    for f in train validation; do sed "s|$ROW_PREFIX|$DST/|g" "$DST/data/$f.jsonl" > "$DST/data/$f.one.jsonl"; done
    # The episode folders the rows read (<top>/images/<episode>; they may hold frames the rows do not use), one
    # `cp -r -I` per parent, since it puts every listed folder directly under its destination.
    python3 - "$DST/data/train.jsonl" "$DST/data/validation.jsonl" "$ROW_PREFIX" > "$DST/folders.txt" <<'PY'
import json, sys
prefix, folders = sys.argv[3], set()
for path in sys.argv[1:3]:
    for line in open(path):
        for m in json.loads(json.loads(line)["messages"]):
            for part in m["content"] if isinstance(m["content"], list) else []:
                if isinstance(part, dict) and part.get("type") == "image":
                    folders.add("/".join(part["image"][len(prefix):].split("/")[:3]))  # <top>/images/<episode>
for f in sorted(folders):
    print(f)
PY
    # One `cp -I` streams its list nearly serially (27 files/s measured); P of them in parallel scale almost linearly
    # (16 gave 276 files/s, about 100 MB/s, on one H100 host).
    P=$(( $(nproc) / 2 )); [ "$P" -lt 8 ] && P=8; [ "$P" -gt 48 ] && P=48
    for parent in $(sed 's|/[^/]*$||' "$DST/folders.txt" | sort -u); do
        mkdir -p "$DST/$parent" "$DST/chunks"
        rm -f "$DST/chunks/"*
        grep "^$parent/[^/]*$" "$DST/folders.txt" | sed "s|^|$IMG_SRC/|" | split -n r/$P - "$DST/chunks/c."
        for c in "$DST/chunks/"c.*; do gcloud storage cp -r -I "$DST/$parent/" --quiet < "$c" > "$c.log" 2>&1 & done
        wait
        ! grep -qi error "$DST/chunks/"*.log || { log "image copy of $parent failed"; cat "$DST/chunks/"*.log | grep -i error | head -3; exit 1; }
    done
    fi
    python3 - "$DST/data/train.one.jsonl" "$DST/data/validation.one.jsonl" <<'PY' || { log "images missing"; exit 1; }
import json, os, sys
missing = sum(not os.path.exists(part["image"]) for path in sys.argv[1:] for line in open(path)
              for m in json.loads(json.loads(line)["messages"]) for part in (m["content"] if isinstance(m["content"], list) else [])
              if isinstance(part, dict) and part.get("type") == "image")
print(f"missing images: {missing}")
sys.exit(1 if missing else 0)
PY
    touch "$DST/.copied"
    log "data copied: $(wc -l < "$DST/folders.txt") folders, $(du -sh "$DST" | cut -f1), $(( $(date +%s) - T0 )) s"
fi

# sft_steps.sh's own exit code is not trusted (a finished job has exited 141 from a closed pipe); each stage is checked by
# its outputs instead.
expect() {  # expect SUITE: episodes a suite's eval writes (its rows, or EVAL_ROWS of them, x SAMPLES)
    local n
    n=$(wc -l < "$OUT/data/$1/eval.jsonl")
    [ -n "${EVAL_ROWS:-}" ] && [ "$EVAL_ROWS" -lt "$n" ] && n=$EVAL_ROWS
    echo $(( n * ${SAMPLES:-8} ))
}
episodes_ok() {  # episodes_ok DIR SUITE: DIR/episodes.jsonl holds the suite's episodes
    [ "$(wc -l < "$1/episodes.jsonl" 2>/dev/null || echo 0)" -ge "$(expect "$2")" ]
}

# 1. Train. sft_steps.sh resumes from the newest complete checkpoint in the bucket; a split on this host that is not
# shuffled is removed first, so the shuffled split is always built from this run's rows.
if ! done_mark train; then
    { [ -f "$OUT/split/split.json" ] && grep -q '"shuffled": true' "$OUT/split/split.json"; } || sudo rm -rf "$OUT/split"
    bash $R train
    tail -3 "$OUT/run.log" | grep -q "train: rc=0" || { log "train failed"; exit 1; }
    save train "$OUT/train.log" "$OUT/run.log" "$OUT/split/split.json" "$OUT/train.yaml"
fi
LAST=$(for d in "$CKPT"/checkpoint-*; do [ -f "$d/trainer_state.json" ] && echo "${d##*-}"; done | sort -n | tail -1)
[ -n "$LAST" ] || { log "no checkpoint"; exit 1; }
S="step$LAST"
log "final checkpoint $S"

# 2. Eval rows and the merged model, once.
bash $R prepare "$S"
[ -f "$OUT/merged/$S/config.json" ] || { log "prepare failed"; exit 1; }

# 3. Four evals, then the judged eval (port 8000, after the GPU-0 eval) and the general check (after the GPU-2 eval).
E="$OUT/eval"
g0() {
    done_mark std || { GPU=$1 PORT=8000 bash $R eval "$S" main rungs2 full > "$OUT/std.log" 2>&1
        episodes_ok "$E/$S/main" eval && episodes_ok "$E/$S/rungs2" rungs2 && episodes_ok "$E/$S/full" full && save std "$E/$S"; }
    done_mark judged || { GPU=$1 PORT=8000 JUDGED_MERGED=1 bash $R judged "$S"
        [ -f "$OUT/judged/$S-merged/judged.json" ] && save judged "$OUT/judged" "$OUT/judged-$S-merged.log"; }
}
g1() {
    local D="$E/$S-deploy7"
    done_mark dep7 || { GPU=$1 PORT=8001 TAG=-deploy7 DEPLOY=1 MAX_TURNS=7 bash $R eval "$S" main rungs2 full > "$OUT/dep7.log" 2>&1
        episodes_ok "$D/main" eval && episodes_ok "$D/rungs2" rungs2 && episodes_ok "$D/full" full && save dep7 "$D"; }
}
g2() {
    done_mark dep20a || { GPU=$1 PORT=8002 MAXLEN=65536 TAG=-deploy20 DEPLOY=1 MAX_TURNS=20 bash $R eval "$S" main > "$OUT/dep20a.log" 2>&1
        episodes_ok "$E/$S-deploy20/main" eval && save dep20a "$E/$S-deploy20/main"; }
    done_mark general || { GPU=$1 PORT=8002 bash $R general "$S"
        [ -f "$OUT/general/$S-hub/scores.json" ] && save general "$OUT/general"; }
}
g3() {
    local D="$E/$S-deploy20"
    done_mark dep20b || { GPU=$1 PORT=8003 MAXLEN=65536 TAG=-deploy20 DEPLOY=1 MAX_TURNS=20 bash $R eval "$S" rungs2 full > "$OUT/dep20b.log" 2>&1
        episodes_ok "$D/rungs2" rungs2 && episodes_ok "$D/full" full && save dep20b "$D/rungs2" "$D/full"; }
}
if [ "${SERIAL:-0}" = 1 ]; then   # one GPU: each group in turn, its server stopped before the next starts
    for g in g0 g1 g2 g3; do $g 0; for p in 8000 8001 8002 8003; do PORT=$p bash $R stop; done; done
else
    g0 0 & g1 1 & g2 2 & g3 3 &
    wait
fi
for st in std dep7 dep20a dep20b judged general; do done_mark "$st" || { log "stage $st missing"; exit 1; }; done
log "all stages done for $S"
