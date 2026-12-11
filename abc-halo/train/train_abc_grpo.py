#!/usr/bin/env python
"""Environmental GRPO on ABC-Sim: register ``abc_code``, then run Halo's stock environmental script.

Run from the Halo checkout root (``/workspace`` in the image) after
``bash abc-halo/scripts/install_runtime.sh``:

    CUDA_VISIBLE_DEVICES=0 python abc-halo/train/train_abc_grpo.py abc-halo/configs/grpo-abc-text-smoke.yaml

Ray actors receive the ``abc_code`` factory as an import of ``abc_halo.environment``,
so ``abc-halo-env`` must be installed (or on ``PYTHONPATH``) on every node.
"""

import sys
from pathlib import Path

# The stock script is imported as ``scripts.training...``: the Halo checkout root must be importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import abc_halo.environment  # noqa: E402,F401  registers "abc_code"
from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

if __name__ == "__main__":
    with_distributed_teardown(main)()
