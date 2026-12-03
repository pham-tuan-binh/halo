#!/usr/bin/env bash
# Closed-loop abc_code rollouts against an OpenRouter model, simulators on this host. Run on the VM as a SkyPilot
# job so the key arrives only as a secret (never on the command line, in a file or in a log):
#
#   sky exec abc-pilot --secret OPENROUTER_API_KEY --detach-run \
#     'bash abc-halo/baseline-sample/openrouter/rollouts.sh qwen/qwen3.5-9b ~/runs/rows/core.jsonl text ~/runs/or-text-qwen3.5-9b'
#
# Provider, quantisation and reasoning setting come from openrouter/models.json; the request carries them through
# Halo's HALO_EVAL_EXTRA_BODY. Writes <out>/spend.json (account usage before and after, USD) next to the rollouts.
set -euo pipefail

MODEL="$1"
ROWS="$2"
OBSERVATION="$3"
OUT="$4"
shift 4
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$HOME/halo-env/bin/python}"
export ABC_ROOT="${ABC_ROOT:-$HOME/abc}" MUJOCO_GL="${MUJOCO_GL:-egl}"
: "${OPENROUTER_API_KEY:?pass it with --secret OPENROUTER_API_KEY}"

read -r HUB_ID EXTRA_BODY < <(cd "$HERE" && "$PY" - "$MODEL" <<'EOF'
import json, sys
from openrouter import client
entry = client.model_entry(sys.argv[1])
body = client.request_options(provider=entry.get("provider"), reasoning=entry.get("reasoning", "off"), providers=entry.get("providers"), quantization=entry.get("quantization"))
print(entry.get("hub_id") or sys.argv[1], json.dumps(body, separators=(",", ":")))
EOF
)
mkdir -p "$OUT"
SPEND="cd $HERE && $PY -c 'import json; from openrouter import client; print(json.dumps(client.spend()))'"
BEFORE="$(bash -c "$SPEND")"
HALO_EVAL_EXTRA_BODY="$EXTRA_BODY" "$PY" "$HERE/rollouts/rollouts.py" --rows "$ROWS" --model "$MODEL" \
    --contract-model "$HUB_ID" --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY \
    --observation "$OBSERVATION" --out "$OUT" "$@"
AFTER="$(bash -c "$SPEND")"
printf '{"model": "%s", "extra_body": %s, "before": %s, "after": %s}\n' "$MODEL" "$EXTRA_BODY" "$BEFORE" "$AFTER" > "$OUT/spend.json"
echo "spend_before=$BEFORE spend_after=$AFTER"
