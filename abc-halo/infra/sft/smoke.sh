#!/usr/bin/env bash
# A few SFT steps on the teacher rows (prove the rows load and loss is computed), inside the Halo image.
#   sudo docker exec abc-teacher bash abc-halo/infra/sft/smoke.sh
set -euo pipefail
S=${HALO_DATA_ROOT:-/tmp}
python scripts/training/sft.py abc-halo/configs/sft-teacher-qwen3.5-9b.yaml \
  --max_steps=${STEPS:-6} --warmup_steps=0 --gradient_accumulation_steps=2 --eval_strategy=no --save_strategy=no \
  --output_dir=$S/sft-smoke --logging_steps=1 2>&1 | tee $S/sft-smoke.log | grep -E "'loss'|loss=|Error|error|trainable" | tail -40
