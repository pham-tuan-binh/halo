#!/usr/bin/env bash
# Reproduce review E locally from the pinned review-2 inputs.
set -euo pipefail
scripts=experiments/frontier/astra/v6c
base=runs/frontier-astra/v6c
out=$base/executed
if [[ ! -s "$base/revised/labels.json" ]]; then bash "$scripts/revise.sh"; fi
printf '%s  %s\n' fc2f2a3e648a8f3ecf2d47fd319977ea748b1608abff587094e3b603d8325a6a "$base/revised/train.jsonl.xz" 23e19933bd37f2993dc5248d06ef560ccf0b6fc11ef6175e9488e985167b26a6 "$base/revised/validation.jsonl.xz" | sha256sum -c -
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$out/image-index"
for inventory in "$base/revised/image-index/"*.tsv.gz; do
    [[ -f "$out/image-index/${inventory##*/}" ]] || cp "$inventory" "$out/image-index/"
done
.venv-halo/bin/python "$scripts/executed.py" > "$out/build.log"
pids=()
.venv/bin/python "$scripts/verify_provenance.py" "$base/revised" > "$base/revised/provenance.log" &
pids+=("$!")
for check in verify_content verify_images recovery height_audit; do
    .venv/bin/python "$scripts/$check.py" "$out" > "$out/$check.log" &
    pids+=("$!")
done
.venv-halo/bin/python "$scripts/verify_labels.py" "$out" > "$out/labels.log" &
pids+=("$!")
.venv/bin/python "$scripts/verify_provenance.py" "$out" --require-source-code > "$out/provenance.log" &
pids+=("$!")
.venv/bin/python "$scripts/matrix_audit.py" --candidate "$out" --output "$out/matrix-audit.json" > "$out/matrix.log" &
pids+=("$!")
.venv/bin/python "$scripts/goal_calibration.py" "$base/goal-audit" > "$out/goal-calibration.log" &
pids+=("$!")
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
