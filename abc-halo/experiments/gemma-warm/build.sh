#!/usr/bin/env bash
# First real Gemma-4-26B-A4B warm-start mix (teacher's "teacher-v5 DONE" recommended one-run mix, contract c3).
# On this host, from the checkout root (CPU; ~10 min; images hard-linked, no copy):
#
#   bash abc-halo/experiments/gemma-warm/build.sh            # -> abc-halo/data/gemma-warm/{rows,train}.jsonl, tokens.json
#   UPLOAD=1 bash abc-halo/experiments/gemma-warm/build.sh   # also rsync it to the data bucket gemma-warm.sky.yaml mounts
#
# Sources (all c3, true readings, one row per episode):
#   v5 scratch episodes with target_mode carried     teacher-v5/scratch-c3/sft-c3/train.jsonl       (3,117)
#   v5 student-state episodes, carried target mode    teacher-v5/carried-c3/sft-c3/train.jsonl       (4,194)
#   teacher-v4-c3 student-state episodes (reread)      teacher-v4-c3/train.jsonl                      (3,231)
#   perception, target + grasp-point (grippers) at check states (phase check/low/carry_check):
#     4,000 from v5 scratch (carried episodes only) + 4,000 from v5 carried student states
#   perception, held/absent/moved/object/half: 2,000 + 2,000 from the same two sets
# One target mode per student state (carried): the reread twin of each state is left out.
# Seeded (SEED, 0). The by-episode validation split is made on the VM (split_rows.py, 5 %).
set -euo pipefail
[ -f abc-halo/run.py ] || { echo "run from the checkout root"; exit 2; }
D=abc-halo/data
OUT="${OUT:-$D/gemma-warm}"
SEED="${SEED:-0}"
PY="${HALO_PY:-abc-halo/.venv-halo/bin/python}"
SC=$D/teacher-v5/scratch-c3/sft-c3 CA=$D/teacher-v5/carried-c3/sft-c3
TP=(--where question=target,grippers --where phase=check,low,carry_check)
OTHER=(--where question=held,absent,moved,object,half)
mkdir -p "$OUT"
python3 abc-halo/baseline-sample/warmstart/select_rows.py --out "$OUT/rows.jsonl" --seed "$SEED" \
    --rows $SC/train.jsonl --where target_mode=carried \
    --rows $CA/train.jsonl \
    --rows $D/teacher-v4-c3/train.jsonl \
    --rows $SC/perception.jsonl --where target_mode=carried "${TP[@]}" --sample 4000 \
    --rows $CA/perception.jsonl "${TP[@]}" --sample 4000 \
    --rows $SC/perception.jsonl --where target_mode=carried "${OTHER[@]}" --sample 2000 \
    --rows $CA/perception.jsonl "${OTHER[@]}" --sample 2000 | tee "$OUT/select.log"
# shellcheck source=../smoke27/models.sh
source abc-halo/experiments/smoke27/models.sh
model_spec "${KEY:-gemma4-26b}"
"$PY" abc-halo/experiments/gemma-warm/link_rows.py --rows "$OUT/rows.jsonl" --out "$OUT" \
    --model "$HUB" --revision "$REV" --template "$TEMPLATE" 2>&1 | grep -v Warning | tail -1 | tee "$OUT/link.log"
du -sh "$OUT/images" | tee -a "$OUT/link.log"
if [ "${UPLOAD:-0}" = 1 ]; then
    gcloud storage rsync -r --exclude='^rows\.jsonl$' "$OUT" "gs://${BUCKET:-abc-gwarm-data-c3-0}" > "$OUT/upload.log" 2>&1
    echo "uploaded $OUT -> gs://${BUCKET:-abc-gwarm-data-c3-0}"
fi
