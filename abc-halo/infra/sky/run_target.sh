#!/usr/bin/env bash
# The `run` section of every task file: one run.py target, outputs under ~/abc-runs/$RUN_NAME (or scratch on
# the halo shape), then an optional copy to $OUTPUT_URI (gs:// or s3:// through gcloud/aws if present).
#
#   TARGET=smoke bash abc-halo/infra/sky/run_target.sh
#   TARGET=all PROFILE=full ARGS="--to teacher-data" bash abc-halo/infra/sky/run_target.sh
#   SHAPE=halo TARGET=grpo PROFILE=full bash abc-halo/infra/sky/run_target.sh     # inside container abc-halo
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
TARGET="${TARGET:?set TARGET (a run.py target)}"
RUN_NAME="${RUN_NAME:-${PROFILE:-$TARGET}}"
PROFILE_ARG=()
[ -n "${PROFILE:-}" ] && PROFILE_ARG=(--profile "$PROFILE")
# shellcheck disable=SC2206  # ARGS is a list of run.py flags
EXTRA=(${ARGS:-})
if [ "${SHAPE:-host}" = halo ]; then
    OUT="$(bash abc-halo/infra/sky/scratch.sh)/abc-runs/$RUN_NAME"
    RUN=(sudo docker exec -w /workspace abc-halo python)
else
    OUT="$HOME/abc-runs/$RUN_NAME"
    RUN=(uv run --no-project --python 3.12 python)
fi
RC=0
"${RUN[@]}" abc-halo/run.py "$TARGET" "${PROFILE_ARG[@]}" --out "$OUT" "${EXTRA[@]}" || RC=$?
if [ -n "${OUTPUT_URI:-}" ]; then
    case "$OUTPUT_URI" in
    gs://*) gcloud storage cp -r "$OUT" "$OUTPUT_URI/" ;;
    s3://*) aws s3 cp --recursive "$OUT" "$OUTPUT_URI/$RUN_NAME/" ;;
    *) echo "OUTPUT_URI must start with gs:// or s3://"; exit 2 ;;
    esac
fi
echo "run_target_done target=$TARGET out=$OUT rc=$RC"
exit "$RC"
