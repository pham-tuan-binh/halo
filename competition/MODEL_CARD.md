---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-26B-A4B-it
datasets:
  - binhpham/abc-code-as-policy
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - robotics
  - code-as-policy
  - halo
  - white-circle-halo-competition
---

# Gemma 4 26B-A4B for ABC-Sim

Merged weights for a vision-language policy that controls two YAM robot arms in ABC-Sim. The model reads a task, RGB camera images and robot state, then returns a short plan and one Python cell per turn. The harness executes the cell and returns its output and requested images.

[Recorded episodes and writeup](https://huggingface.co/spaces/binhpham/abc-code-as-policy) · [Docker and inference code](https://github.com/pham-tuan-binh/abc-code-as-policy) · [Training dataset](https://huggingface.co/datasets/binhpham/abc-code-as-policy)

## Run it

Local inference requires one 80 GB NVIDIA GPU, Docker and the NVIDIA Container Toolkit.

```bash
git clone https://github.com/pham-tuan-binh/abc-code-as-policy
cd abc-code-as-policy
docker compose --profile gpu up -d
```

The server downloads about 52 GB of merged weights and exposes an OpenAI-compatible endpoint at `http://127.0.0.1:8000/v1`. The Compose profile matches the evaluation configuration. Its end-to-end GPU startup is unverified. Use the supplied Gemma chat template with reasoning disabled, a 65,536-token context and up to 24 images per request. [Request format and serving instructions](https://github.com/pham-tuan-binh/abc-code-as-policy/blob/main/serve/README.md)

## Training

The base checkpoint is `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. All three stages used Halo.

| Stage | Training data | Updates | Hardware |
|---|---|---:|---|
| Supervised fine-tuning | 31,838 teacher rows used | 3,980 | 4 × H100 |
| GRPO | 96 simulator episodes per update, eight attempts per scene | 70 | 8 × H100 |
| Fine-tuning on successful rollouts | 8,340 model rollouts and 4,170 teacher rows | 1,486 | 4 × H100 |

See the [training guide](https://github.com/pham-tuan-binh/abc-code-as-policy/blob/main/docs/TRAINING.md) for configurations and reproduction commands.

## Evaluation

Reach success on 200 held-out scenes per seed, averaged over three seeds. Each seed includes 50 out-of-distribution scenes. The evaluator stops on a passing task check, a model-issued `done()`, or the 20-turn limit.

| Checkpoint | All scenes | Out-of-distribution subset |
|---|---:|---:|
| Base | 5.3% | 5.3% |
| After supervised fine-tuning | 52.2% | 44.0% |
| After GRPO | 56.5% | 49.3% |
| Released weights | **61.8%** | **56.0%** |

In a separate evaluation, the model had to call `done()` with the task complete. Across eight attempts per scene, the released checkpoint passed **47.5%** of grasp-and-lift trials (15 scenes) and **16.7%** of full-task trials (42 scenes). All rates are from simulation. The physical-arm demonstration has no measured success rate. [Evaluation reports](https://github.com/pham-tuan-binh/abc-code-as-policy/tree/main/results/selfwin)

## License

The weights derive from Gemma 4 and are subject to the [Gemma 4 license terms](https://ai.google.dev/gemma/docs/gemma_4_license). Training used [Halo](https://github.com/whitecircle/halo) and [ABC-Sim](https://github.com/amazon-far/abc) with MuJoCo.
