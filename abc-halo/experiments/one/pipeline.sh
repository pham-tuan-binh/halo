#!/usr/bin/env bash
# Run `one` end to end on one 4x H100 host, resumable: train (from the newest checkpoint in the bucket), merge the final
# step, the four evals in parallel (one GPU each), the judged eval and the general check. Every finished stage is
# copied to $CKPT/results/<stage>/ and skipped on a rerun, so a managed spot job that is preempted and recovered on a
# new host picks up where it stopped. From the checkout root (one.sky.yaml's run section calls it).
set -uo pipefail
R=abc-halo/experiments/gemma-warm/run.sh
RES="$CKPT/results"
log() { echo "[$(date -u +%H:%M:%S)] pipeline: $*"; }
done_mark() { [ -f "$RES/$1/.done" ]; }
save() {  # save STAGE DIR...: copy the stage's outputs to the bucket, then mark it done
    local stage="$1" d
    shift
    sudo mkdir -p "$RES/$stage"
    for d in "$@"; do [ -e "$d" ] && sudo cp -r "$d" "$RES/$stage/"; done
    sudo touch "$RES/$stage/.done"
    log "saved $stage"
}

# 0. The data on the scratch volume the training container mounts, copied once per host (the image folders hold more
# frames than the rows use, but one parallel rsync of each folder is faster than listing the used ones); after the
# hash check the rows' image prefix is rewritten to this copy, so no relocation is needed (NO_RELOCATE=1).
SRC=gs://abc-teacher-v6-0/teacher-one/bulk-36k
DST=/home/gcpuser/scratch/bulk
if [ ! -f "$DST/.copied" ]; then
    mkdir -p "$DST"
    for d in data rows/images rows_prefix/images perception/images wrist_questions/images; do
        mkdir -p "$DST/$d"
        gcloud storage rsync -r --quiet "$SRC/$d" "$DST/$d" || { log "copy of $d failed"; exit 1; }
    done
    (cd "$DST/data" && echo "39108365a92f6de570f3cce2ade31ae78aca4b40cf9e821aadc9cb3889901601  train.jsonl
f6096be8ca688f454edffd6906fc8d75142db40a332ce9ca1d14f255768eeefc  validation.jsonl" | sha256sum -c) \
        || { log "data hash mismatch"; exit 1; }
    for f in train validation; do
        sed "s|/home/gcpuser/abc-runs/bulk/|$DST/|g" "$DST/data/$f.jsonl" > "$DST/data/$f.one.jsonl"
    done
    touch "$DST/.copied"
    log "data copied"
fi

# run.sh's own exit code is not trusted (a finished job has exited 141 from a closed pipe); each stage is checked by
# its outputs instead.
episodes_ok() {  # episodes_ok DIR N: DIR/episodes.jsonl holds N episodes
    [ "$(wc -l < "$1/episodes.jsonl" 2>/dev/null || echo 0)" -ge "$2" ]
}

# 1. Train. run.sh resumes from the newest complete checkpoint in the bucket. An old split on this host is removed
# first, so the shuffled split is always built from this run's rows.
if ! done_mark train; then
    [ -f "$OUT/split/split.json" ] && grep -q '"shuffled": true' "$OUT/split/split.json" || sudo rm -rf "$OUT/split"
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

# 3. Four evals, one GPU each, then the judged eval (GPU 0, port 8000) and the general check (GPU 2).
E="$OUT/eval"
(
    done_mark std || { GPU=0 PORT=8000 bash $R eval "$S" main rungs2 full > "$OUT/std.log" 2>&1
        episodes_ok "$E/$S/main" 800 && episodes_ok "$E/$S/rungs2" 256 && episodes_ok "$E/$S/full" 336 && save std "$E/$S"; }
    done_mark judged || { GPU=0 PORT=8000 JUDGED_MERGED=1 bash $R judged "$S"
        [ -f "$OUT/judged/$S-merged/judged.json" ] && save judged "$OUT/judged" "$OUT/judged-$S-merged.log"; }
) &
(
    done_mark dep7 || { GPU=1 PORT=8001 TAG=-deploy7 DEPLOY=1 MAX_TURNS=7 bash $R eval "$S" main rungs2 full > "$OUT/dep7.log" 2>&1
        D="$E/$S-deploy7"; episodes_ok "$D/main" 800 && episodes_ok "$D/rungs2" 256 && episodes_ok "$D/full" 336 && save dep7 "$D"; }
) &
(
    done_mark dep20a || { GPU=2 PORT=8002 MAXLEN=65536 TAG=-deploy20 DEPLOY=1 MAX_TURNS=20 bash $R eval "$S" main > "$OUT/dep20a.log" 2>&1
        episodes_ok "$E/$S-deploy20/main" 800 && save dep20a "$E/$S-deploy20/main"; }
    done_mark general || { GPU=2 PORT=8002 bash $R general "$S"
        [ -f "$OUT/general/$S-hub/scores.json" ] && save general "$OUT/general"; }
) &
(
    done_mark dep20b || { GPU=3 PORT=8003 MAXLEN=65536 TAG=-deploy20 DEPLOY=1 MAX_TURNS=20 bash $R eval "$S" rungs2 full > "$OUT/dep20b.log" 2>&1
        D="$E/$S-deploy20"; episodes_ok "$D/rungs2" 256 && episodes_ok "$D/full" 336 && save dep20b "$D/rungs2" "$D/full"; }
) &
wait
for st in std dep7 dep20a dep20b judged general; do done_mark "$st" || { log "stage $st missing"; exit 1; }; done
log "all stages done for $S"
