#!/usr/bin/env bash
# Run from abc-halo/. Reuse the verified fixed splits and fetch the additional teacher stages.
set -euo pipefail
scripts=experiments/frontier/astra/v6c
base=runs/frontier-astra/v6c
out=$base/revised
mkdir -p "$out"
if [[ ! -s "$base/fixed/labels.json" ]]; then bash "$scripts/rebuild.sh"; fi
printf '%s  %s\n' a85e2aa6538945add3ef62faba8aa4c39f7be2c9548ef52e56aafc6b7100245d "$base/fixed/train.jsonl.xz" f6f860ae5a9d81c70cd42097ab970a46e3ff8940ba09cd433763674f207806d1 "$base/fixed/validation.jsonl.xz" | sha256sum -c -
fetch() {
    if [[ ! -s "$2" ]]; then
        gcloud storage cat "$1" | xz -2 > "$2.part"
        mv "$2.part" "$2"
    fi
}
for stage in scratch student bottle; do
    root=gs://abc-teacher-v6-0/teacher-v7/$stage
    fetch "$root/episodes.jsonl" "$out/v7-$stage-records.xz"
    if [[ "$stage" != scratch ]]; then fetch "$root/sft-c3/train.jsonl" "$out/v7-$stage.jsonl.xz"; fi
done
(cd "$out" && sha256sum -c "$OLDPWD/$scripts/v7-inputs.sha256")
echo "f801ed1f45a294175d1c8349a36c435310fe64ed57f643ab5490f9403d4f271f  data/gemma-warm/train.jsonl" | sha256sum -c -
echo "f86a28b444d891fbc81dc1afd6bd11ca4cc4c720050259327a0a827bc577b0ab  data/teacher-v6b/records/goal.jsonl" | sha256sum -c -
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-halo/bin/python "$scripts/revise.py"
.venv-halo/bin/python "$scripts/probe_sources.py" > "$out/probe-sources.log"
pids=()
for check in verify_content verify_images recovery; do
    .venv/bin/python "$scripts/$check.py" "$out" > "$out/$check.log" &
    pids+=("$!")
done
.venv-halo/bin/python "$scripts/verify_labels.py" "$out" > "$out/labels.log" &
pids+=("$!")
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
