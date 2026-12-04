#!/usr/bin/env bash
# (Re)create the long-lived Halo training container `abc-halo` on this host: whitehalo shell's flags
# (whitehalo shell --dry-run), the checkout at /workspace, scratch mounted at its own path, then our
# runtime installed inside it: what abc-halo/scripts/install_runtime.sh does (our packages editable, mujoco,
# gymnasium, OSMesa), with ABC fetched by pipeline/fetch_abc.py at the code's pin onto scratch.
#
#   bash abc-halo/infra/sky/halo_container.sh            # from the checkout root
#   sudo docker exec -w /workspace abc-halo python abc-halo/run.py grpo --profile full --out "$S/abc-runs/full"
set -euo pipefail
ROOT="$(pwd)"
S="$(bash abc-halo/infra/sky/scratch.sh)"
# whitehalo setup tags the image of this host's GPU architecture (hopper on H100/H200, blackwell otherwise).
IMAGE="${HALO_IMAGE:-}"
for CANDIDATE in halo:hopper-1.3.0 halo:blackwell-1.3.0; do
    [ -z "$IMAGE" ] && sudo docker image inspect "$CANDIDATE" >/dev/null 2>&1 && IMAGE="$CANDIDATE"
done
[ -n "$IMAGE" ] || { echo "no Halo 1.3.0 training image: run whitehalo setup --with-vllm"; exit 2; }
mkdir -p "$S/hf" "$S/tmp"
sudo docker rm -f abc-halo >/dev/null 2>&1 || true
sudo docker run -d --name abc-halo --label ai.whitecircle.whitehalo=1 --gpus all --ipc=host --shm-size=128g \
  --ulimit memlock=-1 --ulimit stack=67108864 --network host --cap-add=SYS_PTRACE \
  -e PYTHONPATH=/workspace -e CUDA_DEVICE_MAX_CONNECTIONS=1 -e HF_HOME="$S/hf" -e HF_DATASETS_CACHE="$S/hf/datasets" \
  -e TMPDIR="$S/tmp" -e HALO_DATA_ROOT="$S" -e ABC_ROOT="$S/abc" -e LP_NUM_THREADS=1 \
  -e MUJOCO_GL=osmesa -e PYOPENGL_PLATFORM=osmesa -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$ROOT:/workspace" -v "$S:$S" -w /workspace "$IMAGE" sleep infinity
sudo docker exec abc-halo bash -euo pipefail -c '
  NUMPY=$(python -c "import numpy; print(numpy.__version__)")
  python -m pip install --quiet --no-deps -e abc-halo/packages/abc-harness -e abc-halo/packages/abc-rl \
      -e abc-halo/packages/abc-halo-env
  # Pinning numpy keeps the resolver away from the image torch stack.
  python -m pip install --quiet "mujoco~=3.8.0" "gymnasium>=1.1" "numpy==$NUMPY"
  python -c "import ctypes.util as u, sys; sys.exit(not (u.find_library(\"EGL\") or u.find_library(\"OSMesa\")))" || \
      { apt-get update -qq && apt-get install -y -qq --no-install-recommends libosmesa6 >/dev/null; }
  python abc-halo/pipeline/fetch_abc.py --root "$ABC_ROOT"
  python -c "from abc_halo.runtime import gl_available as g, select_gl_backend as s; print(\"runtime_ok mujoco_gl=\" + s(), \"renders=\" + str(g()))"
' 
echo "container=abc-halo image=$IMAGE scratch=$S"
