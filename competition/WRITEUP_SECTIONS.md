<!-- Draft of two writeup sections ("Third-party materials", "Platforms used") for the Hugging Face Space writeup
(space/WRITEUP.md). Built from what the code, configs, lock file and data cards use, not from memory. Sources in
brackets; "not verified" marks what the repository does not pin or record. -->

## Third-party materials

### In the final model and its data

| Material | Version we pin | Licence | What we use it for |
|---|---|---|---|
| [Gemma 4 26B-A4B instruction-tuned](https://huggingface.co/google/gemma-4-26B-A4B-it) | revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` | Apache-2.0 per its model card ([Gemma 4 licence](https://ai.google.dev/gemma/docs/gemma_4_license)) | The base model; its tokenizer, image processor and chat template. Our template adds an empty thought block to every model turn |
| [ABC / ABC-Sim](https://github.com/amazon-far/abc) | `d0832d12651d1b260a652861a14648dc5f3660c7`, run through our fork [pham-tuan-binh/abc](https://github.com/pham-tuan-binh/abc) at `2ed89fea74c06b7dc168f94a2fd8dc900381e844` | Apache-2.0 | The simulator, scenes, objects, the YAM arm model, the tasks and their success checks |
| ABC's simulator asset packages | downloaded by ABC's `prepare.py`, sha256-checked, from abc-data.timehorizons.org | per source, listed in ABC's README: RoboCasa objects from Objaverse and LightWheel (CC BY 4.0), Google Scanned Objects (CC BY 4.0), Sketchfab creators (CC BY 4.0), freepoly.org (CC0), LIBERO (MIT), i2rt YAM (MIT) | Object meshes and textures in every rendered frame of our dataset |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | 3.8.1 (`abc-halo/uv.lock`) | Apache-2.0 | Physics and rendering |
| [vLLM](https://github.com/vllm-project/vllm) | 0.32.0, in Halo's `halo:vllm-0.32.0` image | Apache-2.0 | Serving for rollouts and every eval |
| Halo | 1.3.0 (`whitehalo==1.3.0`, `halo:hopper-1.3.0`) with our change to environmental GRPO | Halo License | SFT and GRPO training |

### In the evaluation only

| Material | Version | Licence | Use |
|---|---|---|---|
| [IFEval](https://huggingface.co/datasets/google/IFEval) | `966cd89545d6b6acfd7638bc708b98261ca58e84` | Apache-2.0 | 100 instruction-following prompts of our general check; our scorers follow IFEval's definitions |
| [MMLU](https://huggingface.co/datasets/cais/mmlu) | `c30699e8356da336a370243923dbaf21066bb9fe` | MIT | 100 knowledge items |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | `740312add88f781978c0658806c59bc2815b9866` | MIT | 100 math items |
| [BFCL v3 simple](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) | `61fc0608cfd831fcfbbaa676ebdfef0ed963eeda` | Apache-2.0 | 100 tool-use items |
| Mesa OSMesa (`libosmesa6`, Ubuntu 24.04 package) | 25.1.7-1ubuntu2~24.04.2, sha512-pinned in `abc-halo/evaluation/gl_debs.json` | MIT | CPU rendering in the judged eval, downloaded to scratch |

The general-check items are published as pointers (source, revision, key), not as text.

### During development only (not in the final model or its data)

- **Models we compared before choosing Gemma** (pointing probe, base-model rollouts, reasoning test):
  Qwen3.5-9B (`c202236235762e1c871ad0ccb60c8ee5ba337b9a`, also the model of our earlier SFT and GRPO pilots),
  Qwen3.8-27B (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`), Qwen3.6-35B-A3B (`345d467b117d1fd5eda9b879a5988de9ae5f47a7`;
  FP8 `c653bba46dfa06e9658dcc0b0dc87fe4685f14a2`), Qwen3.8-Flash-Next (`812d96e10a0dd82b69d749e68693698cf6c36daa`; FP8
  `7fb48d708ca6cd8eeed8f4db0433be18af96984f`), Inkling-2-Mini (`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`), Inkling-2-Small
  (`885d78bfca61a7e9a498e33cfa7ad35850533b8c`). Not pinned in the repository (not verified): Qwen3.5-2B, Qwen3.5-4B,
  Qwen3-VL-8B-Instruct. Through OpenRouter (provider and quantization in `abc-halo/learnings/records/openrouter-models.json`, no
  revision): Qwen3.5-9B, Qwen3-VL-8B-Instruct, Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, Qwen3.6-27B, Qwen3.8-27B,
  Qwen3.8-Flash-Next, Gemma-4-26B-A4B-it, Ministral-3-3B and -8B-Instruct-2512, Muse-Glimmer-30B, Inkling-2-Mini and
  -Small.
- **Depth Anything V2** Metric-Indoor Small and Small (`depth-anything/...-hf`, revision not pinned): the depth study.
  Depth was dropped from the contract.
- **ABC's `sim_224` expert recordings** (abc-data.timehorizons.org): converted to code for our earlier 9B adapters and
  the v6/v6c mixes. The conversion is removed from the final repository, and the final dataset holds none of it.
- **A frontier model on our harness, as a reference.** `gpt-6.2-astra`, driven by a Codex agent through our file
  bridge, played 16 episodes on training-band seeds 7123 and 7124 (episode records name `gpt-6.2-astra`;
  `abc-halo/learnings/records/frontier-astra.md`). None of its outputs is in the final training data. The generator plays only
  the scripted teacher (`dataset/play.py` calls the teacher's episode runner; no file under `abc-halo/dataset/`
  touches the bridge, the student rollouts or any model client), and the dataset's `generated_with` names only the
  teacher. The earlier v6c/v6e builder excluded both seeds as a demonstration source too
  (`abc-halo/learnings/records/frontier-astra-v6c-review-1.md`).
- **Claude models on Vertex AI:** `claude-opus-4-5`, `claude-sonnet-4-5`, `claude-haiku-4-5`, "Say OK" access probes
  on Dec 3 only, then stopped by the owner's decision; no output used (Board, `vlm` and `lead` posts of Dec 3).

### Ideas we built on

No code or prompt is copied from these; a search of the code found none.
- Diverse reset states after OmniReset (arXiv 2603.15789): the teacher's restored starts (goal, off-nominal, hover,
  mid-task).
- A persistent Python interpreter with a robot SDK, as in AMP1 (https://apple-aiml-research.github.io/ml-amp/),
  CaP-X (arXiv 2603.22435) and CaPtain (https://github.com/waltstephen/CaPtain).
- Not verified: whether the writeup should also cite the original Code as Policies paper; the repository does not
  cite it.

## Platforms used

- **Google Cloud, through SkyPilot** (SkyPilot 0.14.3 on the lead's host; version not pinned in the repository): H100
  spot VMs for SFT, GRPO, evals and the general check; CPU VMs for the teacher's data; Cloud Storage buckets for data
  and checkpoints. Amounts recorded on the team's board, at catalogue prices:
  - Run `one` (the final SFT): about $256 of VM time, plus image egress estimated at $12-20.
  - The RL stage, everything from the positive control to the final eval: about $1,261 against a $1,200 cap (the
    lead's own count at the same point was about $37 higher); the long run's main job alone about $487.
  - The evals after training: the judged eval at three seeds for base, SFT and RL about $14.4, the general check on
    the RL model about $1.2, reasoning on for the SFT model about $9.4.
  - The one-version teacher data: about $81 of its $90 cap.
  - Earlier runs, each recorded in its post, for example the v6e SFT $256.93, the v6 SFT $134.36, the first Gemma
    warm start $116.06, the 9B GRPO pilot $87.97.
  - TODO(lead): the total, from the Google Cloud bill; SkyPilot's cost report keeps only recent clusters.
- **Hugging Face Hub:** the dataset `binhpham/abc-code-as-policy` (Hub commit `573899af`, private until the final
  submission; its upload VM $2.74 with staging), the model repo `binhpham/gemma-4-26B-A4B-abc-code-as-policy` (WAITING: not created yet) and this Space.
- **OpenRouter:** the pilot's pointing probe and base-model rollouts, $12.15 (Board, `pilot` post of Dec 3).
- **Google Vertex AI:** the access probes above; amount not recorded.
- **Amazon ECR Public:** Halo's images, pulled without an account.
- **GitHub:** the private working copy and the public fork `pham-tuan-binh/halo`.
- **Coding agents:** Claude Code (Anthropic) on `claude-fable-5-2` (lead), `claude-opus-5-5` (the delegated
  agents) and `claude-haiku-5-5` (built-in search subagents); Codex (OpenAI) on `gpt-6.2-astra` (the frontier-astra
  agent). Counted from the session logs saved on the lead's host.
