#!/usr/bin/env bash
# Build the Space's image exactly as the Space builds it and run it on http://localhost:7860, CPU only,
# with the shape of the recommended hardware (2 vCPU, 16 GB) and the recordings mounted read-only.
#   bash abc-halo/space/run_local.sh <recordings>     # the folder `python -m abc_space.curate` wrote
set -euo pipefail
RECORDINGS=$(realpath "${1:?usage: run_local.sh <recordings folder>}")
HERE=$(cd "$(dirname "$0")" && pwd)
BUILD=${ABC_SPACE_BUILD:-$HOME/.cache/abc-space/build}
python3 "$HERE/build.py" --out "$BUILD"
docker build -t abc-space "$BUILD"
exec docker run --rm -p 7860:7860 --cpus=2 --memory=16g \
  -v "$RECORDINGS:/data:ro" ${ABC_SPACE_ENV_FILE:+--env-file "$ABC_SPACE_ENV_FILE"} abc-space
