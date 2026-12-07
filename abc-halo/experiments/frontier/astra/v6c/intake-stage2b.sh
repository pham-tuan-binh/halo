#!/usr/bin/env bash
# Rebuild locally from the two pinned source pools and the immutable executed base.
# The accepted stage1/ and stage2/ directories are read only.
set -euo pipefail
scripts=experiments/frontier/astra/v6c
base=runs/frontier-astra/v6c
out=$base/stage2b
py=.venv/bin/python
mkdir -p "$out"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sources=(v7w2 v7w)
for stage in "${sources[@]}"; do
    (cd "$base/$stage-inputs" && sha256sum -c "$OLDPWD/$scripts/$stage-inputs.sha256")
done
"$py" "$scripts/intake.py" --stage v7w2b --provisional > "$out/build-provisional.log"
for stage in "${sources[@]}"; do
    in=$base/$stage-inputs
    "$py" "$scripts/recovery.py" "$out" --wrist-tag "$stage-scratch" \
        --v7w-records "$in/$stage-records.xz" --source-rows "$in/$stage-rows.xz" \
        --output "$out/source-$stage.json" > "$out/source-$stage.log"
    "$py" "$scripts/native_displacement.py" --directory "$out" --broad \
        --source-rows "$in/$stage-rows.xz" --recovery "$out/source-$stage.json" \
        --candidate-ids "$out/provisional-$stage.txt" --exclude-ids "$out/exclude-$stage.txt" \
        --output "$out/provisional-native-$stage.json" > "$out/provisional-native-$stage.log"
done
"$py" "$scripts/funnel.py" > "$out/teacher-735-funnel.log"
export ABC_ROOT="${ABC_ROOT:-$(realpath ../../.abc-fast)}"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
osmesa_dir=runs/frontier-astra/gl/unpack/usr/lib/x86_64-linux-gnu
if [[ -d "$osmesa_dir" ]]; then
    export LD_LIBRARY_PATH="$(realpath "$osmesa_dir")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
wrist=("$py" "$scripts/verify_w1_wrist.py")
"${wrist[@]}" source --workers 20 > "$out/w1-wrist-native.log"
"${wrist[@]}" replay --workers "${REPLAY_WORKERS:-6}" \
    --candidate-ids "$out/provisional-v7w.txt" > "$out/w1-wrist-replay.log"
"${wrist[@]}" approve --candidate-ids "$out/provisional-v7w.txt"
"$py" "$scripts/intake.py" --stage v7w2b > "$out/build.log"
"${wrist[@]}" final > "$out/w1-final-wrist.log"
pids=()
"$py" "$scripts/verify_content.py" "$out" > "$out/verify_content.log" &
pids+=("$!")
"$py" "$scripts/full_recovery_ceiling.py" > "$out/full-recovery-ceiling.log" &
pids+=("$!")
"$py" "$scripts/check_stage2.py" --stage stage2b > "$out/split-crosscheck.log" &
pids+=("$!")
("$py" "$scripts/verify_images.py" "$out" --refresh-index > "$out/verify_images.log" &&
 "$py" "$scripts/verify_handoff.py" "$out" > "$out/handoff-roots.log") &
pids+=("$!")
"$py" "$scripts/verify_provenance.py" "$out" --require-source-code --native-workers 12 > "$out/provenance.log" &
pids+=("$!")
("$py" "$scripts/recovery.py" "$out" --wrist-tag v7w2-scratch \
    --v7w-records "$base/v7w2-inputs/v7w2-records.xz" \
    --also-wrist-records v7w-scratch "$base/v7w-inputs/v7w-records.xz" > "$out/recovery.log" &&
 "$py" "$scripts/native_displacement.py" --directory "$out" --broad --require-within-1cm > "$out/native-final.log") &
pids+=("$!")
.venv-halo/bin/python "$scripts/verify_labels.py" "$out" > "$out/verify_labels.log" &
pids+=("$!")
.venv-halo/bin/python "$scripts/verify_labels.py" "$out" --real-near-limit > "$out/near-limit-audit.log" &
pids+=("$!")
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
