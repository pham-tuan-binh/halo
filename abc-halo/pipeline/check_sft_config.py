#!/usr/bin/env python
"""Parse an SFT config with Halo's own parser on CPU, as ``scripts/training/sft.py`` does before any load.

Every key must be declared by a Halo config class and pass its field's validation. Run from the
Halo checkout root with Halo importable (``abc-halo/.venv-halo`` or the Halo image):

    abc-halo/.venv-halo/bin/python abc-halo/infra/sft/check_sft_config.py abc-halo/configs/sft-teacher-qwen3.5-9b.yaml
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: E402
from halo.configs.parser import HaloArgumentParser  # noqa: E402
from halo.configs.script_arguments import ModelArguments  # noqa: E402
from halo.configs.sft import SFTScriptArguments  # noqa: E402
from trl import SFTConfig  # noqa: E402


def main() -> None:
    config = sys.argv[1]
    parser = HaloArgumentParser(
        (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)
    )
    values = parser.load_values([config, *sys.argv[2:]])
    # TrainingArguments refuses bf16 on a host without a GPU; the GPU run keeps the toolkit default.
    values.update(bf16=False, use_cpu=True)
    args, sft, model, _ = parser.parse_dict(values)
    print(
        f"config_ok path={config} model={model.model_name_or_path} peft={model.use_peft} r={model.lora_r} "
        f"targets={model.lora_target_modules} dataset={args.dataset} field={args.conversation_field} "
        f"max_length={sft.max_length} completions_only={args.train_on_completions_only} lr={sft.learning_rate}"
    )


if __name__ == "__main__":
    main()
