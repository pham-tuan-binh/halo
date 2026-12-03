"""LoRA SFT warm start of Qwen/Qwen3.5-9B on the teacher rows, on Modal (one H100), stock Halo 1.3.0.

Modal runs the Halo that the public image holds at ``/workspace``, not this checkout. That is enough:
image rows for Qwen3.5 SFT use only Halo's stock VLM path (``scripts/training/sft.py``,
``halo/data``); the abc-halo Halo patch touches GRPO rollouts and the environment base only. The
rows themselves must be built with this checkout (``make_teacher_dataset.py rows``), because the
replay uses the patched ``observation_view``.

Upload the dataset folder, then run (``modal setup`` first; costs Modal credits):

    modal volume create abc-teacher
    modal volume put abc-teacher abc-halo/data/teacher-v1/sft /teacher-v1/sft
    modal run abc-halo/infra/modal/sft_teacher_modal.py --max-steps 6        # smoke, a few minutes
    modal run abc-halo/infra/modal/sft_teacher_modal.py                      # the full warm start

The job rewrites the rows' image root to the volume path, writes the config with the volume's
dataset and output paths, trains, and commits the adapter to the volume
(``/mnt/halo/checkpoints/abc-teacher-sft-qwen3.5-9b``).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve()
CONFIG = HERE.parents[2] / "configs" / "sft-teacher-qwen3.5-9b.yaml"
RELOCATE = HERE.parents[1] / "sft" / "relocate_rows.py"
MOUNT = "/mnt/halo"

app = modal.App("abc-teacher-sft")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{MOUNT}/hf",
            "HF_DATASETS_CACHE": f"{MOUNT}/hf/datasets",
            "TMPDIR": f"{MOUNT}/tmp",
            "HALO_DATA_ROOT": MOUNT,
        }
    )
    .add_local_file(str(CONFIG), "/opt/abc/sft-teacher.yaml")
    .add_local_file(str(RELOCATE), "/opt/abc/relocate_rows.py")
)
volume = modal.Volume.from_name("abc-teacher", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", volumes={MOUNT: volume}, timeout=6 * 3600)
def train(max_steps: int = -1, data: str = "teacher-v1") -> int:
    rows = f"{MOUNT}/{data}/sft/train.jsonl"
    for sub in ("hf/datasets", "tmp", "checkpoints"):
        Path(MOUNT, sub).mkdir(parents=True, exist_ok=True)
    subprocess.run(["python", "/opt/abc/relocate_rows.py", rows, f"{MOUNT}/{data}/sft"], check=True)
    config = Path("/opt/abc/sft-teacher.yaml").read_text()
    config = config.replace("- abc-halo/data/teacher-v1/sft/train.jsonl", f"- {rows}")
    config = config.replace(
        "output_dir: checkpoints/abc-teacher-sft-qwen3.5-9b",
        f"output_dir: {MOUNT}/checkpoints/abc-teacher-sft-qwen3.5-9b",
    )
    Path("/tmp/sft.yaml").write_text(config)
    cmd = ["python", "scripts/training/sft.py", "/tmp/sft.yaml"]
    if max_steps > 0:
        cmd += [
            f"--max_steps={max_steps}",
            "--warmup_steps=0",
            "--eval_strategy=no",
            "--save_strategy=no",
        ]
    rc = subprocess.run(cmd, cwd="/workspace").returncode
    volume.commit()
    return rc


@app.local_entrypoint()
def main(max_steps: int = -1, data: str = "teacher-v1") -> None:
    rc = train.remote(max_steps=max_steps, data=data)
    if rc != 0:
        raise SystemExit(rc)
