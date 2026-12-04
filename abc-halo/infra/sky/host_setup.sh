#!/usr/bin/env bash
# Bring a fresh VM to a ready state, unattended. Run from the checkout root (SkyPilot's workdir).
#
#   bash abc-halo/infra/sky/host_setup.sh cpu     # GL libraries, uv, workspace, CPU Halo venv, ABC + assets
#   bash abc-halo/infra/sky/host_setup.sh gpu     # cpu + NVIDIA EGL, stock vLLM in ~/vllm-env
#   bash abc-halo/infra/sky/host_setup.sh halo    # Docker + NVIDIA runtime, whitehalo 1.3.0, Halo + vLLM images,
#                                                 # long-lived container `abc-halo` with our runtime installed
#   bash abc-halo/infra/sky/host_setup.sh judge   # what a judge has: Docker + NVIDIA runtime, whitehalo 1.3.0,
#                                                 # Halo + vLLM images, and nothing of ours installed
#
# Idempotent: a rerun skips what is in place. Environment: HALO_SCRATCH (default: the largest
# non-root local volume over 20 GB, else ~/scratch), VLLM_VERSION (gpu, default 0.34.0).
set -euo pipefail
SHAPE="${1:?usage: host_setup.sh cpu|gpu|halo|judge}"
ROOT="$(pwd)"
[ -f "$ROOT/abc-halo/run.py" ] || { echo "run from the checkout root (abc-halo/run.py not found)"; exit 2; }
export DEBIAN_FRONTEND=noninteractive PATH="$HOME/.local/bin:$PATH"
apt_install() { sudo apt-get update -qq && sudo apt-get install -y -qq --no-install-recommends "$@" >/dev/null; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
PY312="uv run --no-project --python 3.12 python"

case "$SHAPE" in
cpu|gpu)
    apt_install libegl1 libgl1 libgles2 libosmesa6 git time
    if [ "$SHAPE" = gpu ] && [ ! -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]; then
        # Without NVIDIA's EGL vendor file MUJOCO_GL=egl silently falls back to Mesa (10-40x slower).
        # Only a package of exactly the running driver's version: another one would replace the
        # user-space driver under the loaded kernel module and break CUDA. Without it, OSMesa renders.
        FULL=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
        DRV=${FULL%%.*}
        for PKG in "libnvidia-gl-${DRV}-server" "libnvidia-gl-${DRV}"; do
            CAND=$(apt-cache policy "$PKG" 2>/dev/null | awk '/Candidate:/{print $2}')
            if [ -n "$CAND" ] && [ "${CAND#"$FULL"}" != "$CAND" ]; then apt_install "$PKG=$CAND" && break; fi
        done
        [ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || echo "no EGL for driver $FULL: simulators render with OSMesa"
    fi
    $PY312 abc-halo/run.py setup --assets --halo-cpu --out "$HOME/abc-runs/setup"
    if [ "$SHAPE" = gpu ] && [ ! -x "$HOME/vllm-env/bin/vllm" ]; then
        uv venv --python 3.12 --seed "$HOME/vllm-env"
        # vLLM pins numpy 2.4.6 but mistral-common caps numpy < 2.4: hold vLLM's pin.
        echo "numpy==2.4.6" > "$HOME/vllm-overrides.txt"
        uv pip install --python "$HOME/vllm-env/bin/python" "vllm==${VLLM_VERSION:-0.34.0}" \
            --torch-backend=auto --override "$HOME/vllm-overrides.txt"
        uv pip install --python "$HOME/vllm-env/bin/python" -U "huggingface_hub[hf_xet]"
    fi
    ;;
halo|judge)
    if ! command -v docker >/dev/null; then
        # The DLVM image ships the NVIDIA container toolkit but no Docker.
        curl -fsSL https://get.docker.com -o /tmp/get-docker.sh && sudo sh /tmp/get-docker.sh
        sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
    fi
    uv tool install --python 3.12 whitehalo==1.3.0
    S="$(bash abc-halo/infra/sky/scratch.sh)"
    mkdir -p "$S/hf" "$S/tmp" "$S/abc-runs"
    sudo env "PATH=$PATH" whitehalo setup --with-vllm
    [ "$SHAPE" = halo ] && bash abc-halo/infra/sky/halo_container.sh
    ;;
*) echo "unknown shape $SHAPE"; exit 2 ;;
esac
echo "host_setup_ok shape=$SHAPE"
