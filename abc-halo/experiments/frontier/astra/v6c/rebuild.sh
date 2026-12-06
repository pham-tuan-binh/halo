#!/usr/bin/env bash
# Run from abc-halo/. All execution is local; GCS access is read-only.
set -euo pipefail
scripts=experiments/frontier/astra/v6c
base=runs/frontier-astra/v6c
out=$base/fixed
mkdir -p "$out"
if [[ ! -s "$base/source.jsonl" ]]; then
    gcloud storage cp gs://abc-gwarm-data-c3-0/v6cmix/train.jsonl "$base/source.jsonl.part"
    mv "$base/source.jsonl.part" "$base/source.jsonl"
fi
if [[ ! -s "$out/v7-scratch.jsonl.xz" ]]; then
    gcloud storage cat gs://abc-teacher-v6-0/teacher-v7/scratch/sft-c3/train.jsonl | xz -2 > "$out/v7-scratch.part"
    mv "$out/v7-scratch.part" "$out/v7-scratch.jsonl.xz"
fi
echo "b42b956ed2d93a08f48adc2880aba73f36ebffc29971f53f4ea83cebbe5f328d  $base/source.jsonl" | sha256sum -c -
xzcat "$out/v7-scratch.jsonl.xz" | sha256sum -c <(echo "076a207d17b92bb5bd3880caddc806ec42cc6e38ce1fa045145b4f24d0c42f57  -")
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-halo/bin/python "$scripts/build.py" --out "$out"
.venv/bin/python "$scripts/verify_content.py" "$out" > "$out/content.log" &
content_pid=$!
.venv/bin/python "$scripts/verify_images.py" "$out" > "$out/images.log" &
images_pid=$!
.venv-halo/bin/python "$scripts/verify_labels.py" "$out" > "$out/labels.log" &
labels_pid=$!
status=0
for pid in "$content_pid" "$images_pid" "$labels_pid"; do
    wait "$pid" || status=1
done
exit "$status"
