#!/usr/bin/env python
"""Score a served model on ABC-Sim tasks: register ``abc_code``, then run Halo's ``eval_env.py``.

Every flag is ``eval_env.py``'s. The ABC rows need their context columns:

    python abc-halo/evaluation/eval_abc.py --env_type abc_code --dataset <dir>/eval.jsonl \\
        --context_fields task seed perturbation sdk_profile max_physics_steps \\
        --group_by task --base_url http://localhost:8000/v1 --model <served-model> \\
        --num_examples 0 --num_samples 1 --output_path /tmp/abc_eval.json

``abc-halo/scripts/eval_abc.sh`` wraps dataset generation and this call into one command.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import abc_halo.environment  # noqa: E402,F401  registers "abc_code"
from scripts.environments.inference.eval_env import main  # noqa: E402

if __name__ == "__main__":
    main()
