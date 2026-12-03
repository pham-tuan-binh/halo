#!/usr/bin/env bash
# Inside the Halo image (container.sh), from /workspace: teacher episodes -> checks -> rows -> label check.
#   sudo docker exec abc-teacher bash abc-halo/infra/sft/pipeline.sh            # N=1200 episodes, all cores but 4
#   sudo docker exec -e N=40 -e OUT=abc-halo/data/teacher-try abc-teacher bash abc-halo/infra/sft/pipeline.sh
set -euo pipefail
OUT=${OUT:-abc-halo/data/teacher-v1}
N=${N:-1200}
W=${W:-$(( $(nproc) - 4 ))}
SEED=${SEED:-0}
INTERFACE=${INTERFACE:-minimal}
UNAIDED=${UNAIDED:-0.5}          # share of episodes in the unaided twin profile
MAX_TURNS=${MAX_TURNS:-8}        # the GRPO contract's max_turns
T=abc-halo/scripts/make_teacher_dataset.py
mkdir -p "$(dirname "$OUT")"
python $T generate --out "$OUT" --episodes "$N" --workers "$W" --generator-seed "$SEED" --interface "$INTERFACE" \
  --unaided-share "$UNAIDED" --max-turns "$MAX_TURNS" \
  > "$OUT.generate.log" 2>&1 || { tail -20 "$OUT.generate.log"; exit 1; }
python $T report --out "$OUT" | tee "$OUT/report.md"
python $T check --out "$OUT" --causal-sample "${CAUSAL:-40}" --workers "$W"
python $T rows --out "$OUT" --max-turns "$MAX_TURNS" ${GRPO_CONFIG:+--grpo-config "$GRPO_CONFIG"}
python abc-halo/infra/sft/inspect_labels.py "$OUT/sft/train.jsonl" 0 | grep -E "^row=|labels_"
