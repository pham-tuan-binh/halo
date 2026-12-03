#!/usr/bin/env bash
# Make a running Halo container able to run ABC-Sim episodes. Run from the Halo checkout root
# (/workspace in the image), once per container start (whitehalo containers are --rm):
#
#   bash abc-halo/scripts/install_runtime.sh
#
# 1. pip-installs abc-harness, abc-rl and abc-halo-env (editable, no dependency changes) and the
#    pure-pip dependencies the image lacks: mujoco, gymnasium (numpy stays the image's version).
# 2. Installs a CPU GL backend for rendering when neither libEGL nor libOSMesa loads
#    (apt-get install libosmesa6; skip with ABC_INSTALL_GL=0). MuJoCo's wheel bundles no GL.
# 3. Clones upstream ABC at the pinned commit and downloads its task assets (scripts/fetch_abc.sh).
#
# Environment: ABC_ROOT (default abc-halo/.abc), ABC_ASSETS (default --sim), ABC_INSTALL_GL.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
NUMPY_VERSION="$("$PYTHON" -c 'import numpy; print(numpy.__version__)')"

"$PYTHON" -m pip install --quiet --no-deps \
    -e "$HERE/packages/abc-harness" -e "$HERE/packages/abc-rl" -e "$HERE/packages/abc-halo-env"
# Pinning numpy keeps the resolver from touching the image's torch stack.
"$PYTHON" -m pip install --quiet "mujoco~=3.8.0" "gymnasium>=1.1" "tyro" "numpy==$NUMPY_VERSION"

has_gl() { "$PYTHON" -c "import ctypes.util, sys; sys.exit(not (ctypes.util.find_library('EGL') or ctypes.util.find_library('OSMesa')))"; }
if ! has_gl && [ "${ABC_INSTALL_GL:-1}" = "1" ]; then
    apt-get update -qq && apt-get install -y -qq --no-install-recommends libosmesa6 >/dev/null
fi

PYTHON="$PYTHON" bash "$HERE/scripts/fetch_abc.sh"

"$PYTHON" - <<'EOF'
from abc_halo.runtime import gl_available, select_gl_backend

backend = select_gl_backend()
print(f"runtime_ok mujoco_gl={backend} renders={gl_available()}")
EOF
