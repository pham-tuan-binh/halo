#!/usr/bin/env bash
# (Re)create the long-lived container `abc-teacher` on the VM: whitehalo shell's flags, the checkout at
# /workspace, ABC fetched by install_runtime.sh. Run on the VM from $HOME after syncing halo-private/.
set -e
S=$HOME/scratch
sudo docker rm -f abc-teacher >/dev/null 2>&1 || true
sudo docker run -d --name abc-teacher --gpus all --ipc=host --shm-size=128g \
  --ulimit memlock=-1 --ulimit stack=67108864 --network host --cap-add=SYS_PTRACE \
  -e PYTHONPATH=/workspace -e CUDA_DEVICE_MAX_CONNECTIONS=1 -e HF_HOME=$S/hf -e HF_DATASETS_CACHE=$S/hf/datasets \
  -e TMPDIR=$S/tmp -e HALO_DATA_ROOT=$S -e ABC_ROOT=/workspace/abc-halo/.abc -e LP_NUM_THREADS=1 \
  -e MUJOCO_GL=osmesa -e PYOPENGL_PLATFORM=osmesa -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v $HOME/halo-private:/workspace -v $S:$S -w /workspace public.ecr.aws/whitecircle/halo:hopper-1.3.0 sleep infinity
sudo docker exec abc-teacher bash -c "cd /workspace && bash abc-halo/scripts/install_runtime.sh 2>&1 | tail -1"
