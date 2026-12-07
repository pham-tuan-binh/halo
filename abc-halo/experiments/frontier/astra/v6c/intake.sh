#!/usr/bin/env bash
# Run from abc-halo/ with the accepted executed base, local warm QA and audit inputs.
set -euo pipefail
scripts=experiments/frontier/astra/v6c
base=runs/frontier-astra/v6c
in=$base/v7w-inputs
out=$base/stage1
mkdir -p "$in" "$out/image-index"
source_root=gs://abc-teacher-v6-0/teacher-v7w/scratch
fetch() {
    if [[ -s "$in/$2" ]]; then return; fi
    if [[ "$2" == *.xz ]]; then
        gcloud storage cat "$source_root/$1" | xz -2 > "$in/$2.tmp"
    else
        gcloud storage cat "$source_root/$1" > "$in/$2.tmp"
    fi
    mv "$in/$2.tmp" "$in/$2"
}
fetch sft-c3/train.jsonl v7w-rows.xz
fetch episodes.jsonl v7w-records.xz
for name in tokens.json check.log contamination.log; do fetch "$name" "$name"; done
(cd "$in" && sha256sum -c "$OLDPWD/$scripts/v7w-inputs.sha256")
for inventory in "$base/executed/image-index/"*.tsv.gz; do
    [[ -f "$out/image-index/${inventory##*/}" ]] || cp "$inventory" "$out/image-index/"
done
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python "$scripts/intake.py" > "$out/build.log"
pids=()
for check in verify_content verify_images; do
    .venv/bin/python "$scripts/$check.py" "$out" > "$out/$check.log" &
    pids+=("$!")
done
.venv/bin/python "$scripts/verify_provenance.py" "$out" --require-source-code > "$out/provenance.log" &
pids+=("$!")
.venv/bin/python "$scripts/recovery.py" "$out" --v7w-records "$in/v7w-records.xz" > "$out/recovery.log" &
pids+=("$!")
.venv/bin/python "$scripts/recovery.py" "$out" --v7w-records "$in/v7w-records.xz" --source-rows "$in/v7w-rows.xz" --output "$out/source-recovery.json" > "$out/source-recovery.log" &
pids+=("$!")
.venv-halo/bin/python "$scripts/verify_labels.py" "$out" > "$out/labels.log" &
pids+=("$!")
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
