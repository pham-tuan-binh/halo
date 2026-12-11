#!/usr/bin/env python
"""Parse a training config with Halo's own parser on CPU, as ``environmental.py`` would before any load.

Checks that every key is declared by a Halo config class (Halo refuses unknown keys), that
each value passes its field's validation, that the ``abc_code`` environment builds from
``environment_kwargs``, and the script's pre-load refusals (thinking off, history rewrites).
Needs Halo importable (``abc-halo/.venv-halo``); run from the Halo checkout root:

    abc-halo/.venv-halo/bin/python abc-halo/pipeline/check_config.py abc-halo/configs/grpo-gemma4-rl-cap12.yaml
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import abc_halo.environment  # noqa: E402,F401  registers "abc_code"
from halo.configs.grpo_environmental import (  # noqa: E402
    AsyncRolloutConfig,
    EnvironmentalGRPOScriptArguments,
    EnvironmentConfig,
)
from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: E402
from halo.configs.parser import HaloArgumentParser  # noqa: E402
from halo.configs.script_arguments import ModelArguments  # noqa: E402
from halo.environments.registry import build_environment  # noqa: E402
from scripts.training.grpo.environmental import (  # noqa: E402
    reject_whole_trajectory_render_of_rewritten_view,
)
from trl import GRPOConfig  # noqa: E402


def main() -> None:
    config = sys.argv[1]
    parser = HaloArgumentParser(
        (
            EnvironmentalGRPOScriptArguments,
            EnvironmentConfig,
            AsyncRolloutConfig,
            GRPOConfig,
            ModelArguments,
            ParallelismArguments,
        )
    )
    values = parser.load_values([config, *sys.argv[2:]])
    # TrainingArguments refuses bf16 on a host without a GPU; the GPU run keeps the toolkit default.
    values.update(bf16=False, use_cpu=True)
    args, env_config, async_config, grpo_config, _model, _dist = parser.parse_dict(values)
    env = build_environment(env_config.environment_type, env_config.to_env_config())
    if not async_config.rollout_thinking:
        env.reject_settings_without_thinking()
    reject_whole_trajectory_render_of_rewritten_view(env, async_config.train_on_sampled_tokens)
    print(
        f"config_ok path={config} environment={env_config.environment_type} max_turns={env.max_turns} "
        f"observation={env.observation} context_fields={args.context_fields} "
        f"num_generations={grpo_config.num_generations} rollout_max_tokens={async_config.rollout_max_tokens}"
    )
    env.close()


if __name__ == "__main__":
    main()
