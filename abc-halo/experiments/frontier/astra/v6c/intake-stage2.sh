#!/usr/bin/env bash
# Build and audit the local v6e stage-2 pair from abc-halo/. Requires the held base,
# original source pools, local benchmark files and read access to the teacher buckets.
set -euo pipefail
scripts=experiments/frontier/astra/v6c
base=runs/frontier-astra/v6c
in=$base/v7w2-inputs
out=$base/stage2
source_root=gs://abc-teacher-v6-0/teacher-v7w2/scratch
mkdir -p "$in" "$out/image-index"
fetch() {
    if [[ -s "$in/$2" ]]; then return; fi
    if [[ "$2" == *.xz ]]; then
        gcloud storage cat "$source_root/$1" | xz -2 > "$in/$2.tmp"
    else
        gcloud storage cat "$source_root/$1" > "$in/$2.tmp"
    fi
    mv "$in/$2.tmp" "$in/$2"
}
fetch sft-c3/train.jsonl v7w2-rows.xz
fetch episodes.jsonl v7w2-records.xz
for name in tokens.json check.log contamination.log; do fetch "$name" "$name"; done
(cd "$in" && sha256sum -c "$OLDPWD/$scripts/v7w2-inputs.sha256")
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
recovery=("$py" "$scripts/recovery.py" "$out" --wrist-tag v7w2-scratch --v7w-records "$in/v7w2-records.xz")
trace=("$py" "$scripts/native_displacement.py" --directory "$out")
"$py" "$scripts/intake.py" --stage v7w2 --provisional > "$out/build-provisional.log"
"${recovery[@]}" --source-rows "$in/v7w2-rows.xz" --output "$out/source-recovery.json" > "$out/source-recovery.log"
"${trace[@]}" --source-rows "$in/v7w2-rows.xz" --recovery "$out/source-recovery.json" \
    --candidate-ids "$out/provisional-source-rows.txt" --exclude-ids "$in/exclude-strict.txt" \
    --output "$out/provisional-native.json" > "$out/native-filter.log"
"$py" "$scripts/intake.py" --stage v7w2 > "$out/build.log"
pids=()
"$py" "$scripts/verify_content.py" "$out" > "$out/verify_content.log" &
pids+=("$!")
"$py" "$scripts/check_stage2.py" > "$out/split-crosscheck.log" &
pids+=("$!")
("$py" "$scripts/verify_images.py" "$out" --refresh-index > "$out/verify_images.log" &&
 "$py" "$scripts/verify_handoff.py" "$out" > "$out/handoff-roots.log") &
pids+=("$!")
"$py" "$scripts/verify_provenance.py" "$out" --require-source-code --native-workers 12 > "$out/provenance.log" &
pids+=("$!")
("${recovery[@]}" > "$out/recovery.log" &&
 "${trace[@]}" > "$out/native-final.log") &
pids+=("$!")
"${trace[@]}" --source-rows "$in/v7w2-rows.xz" --wrist-rule --wrist-tag v7w2-scratch \
    --output "$out/source-rule-only.json" > "$out/source-rule-only.log" &
pids+=("$!")
.venv-halo/bin/python "$scripts/verify_labels.py" "$out" > "$out/verify_labels.log" &
pids+=("$!")
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ "$status" == 0 ]]; then
    .venv-halo/bin/python "$scripts/verify_labels.py" "$out" --real-row \
        v7w2-scratch/put_relative.grasp_lift-s940-strong-unaided-true-misread-t14 > "$out/real-row-audit.log"
fi
exit "$status"
