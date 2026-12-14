# Post-training Gemma-4-26B-A4B with Halo for Code-as-Policy Robot Control

**Track** `ft-gemma` · **Team lead** @pham-tuan-binh · [Code](https://github.com/pham-tuan-binh/halo/tree/work) · [Dataset](https://huggingface.co/datasets/binhpham/abc-code-as-policy) · [Final checkpoint](https://huggingface.co/binhpham/gemma-4-26B-A4B-abc-code-as-policy/tree/7cd34b5086e3793c101fd9e1a2ecc7ef3e117765)

## What changed

I post-trained Gemma 4 26B-A4B to control two YAM arms in ABC-Sim.
Each turn, the model reads the camera images and robot state, writes one
Python cell, and gets the result back before its next move. I trained it
first on demonstrations from a scripted teacher, then added support for
image observations to Halo's GRPO trainer so the model could learn from
its own attempts. For the final stage, I mixed 8,340 rollouts where the
model correctly called done() with 4,170 teacher examples. On 200 held-out
reach scenes per seed, success went from 5.3% to 61.8% across three seeds.

The model locates its grippers from the camera images. It keeps every image in context.
To fit long episodes in GPU memory, I kept the image patches on the CPU and transferred
only the patches needed for each GRPO scoring batch.

## Results

Each seed covered 100 fixed scenes, 50 fresh evaluation scenes and 50 fresh held-out scenes.
The main eval stopped when the task check passed, the model called `done()`, or it reached
the 20-turn limit. The table shows success rates averaged over three seeds.

| Checkpoint | Fixed | Fresh eval | Fresh held-out |
|---|---:|---:|---:|
| Base Gemma 4 | 5.67% | 4.67% | 5.33% |
| LoRA SFT (`one-3980`) | 56.33% | 52.00% | 44.00% |
| GRPO (`long12`, step 70) | 64.67% | 47.33% | 49.33% |
| Self-training (`selfwin-1486`) | 66.00% | 59.33% | 56.00% |

## Limitations

The main eval measures reaching an object or hovering above it. On a
separate test where the model had to finish the task and call done() itself,
it passed 47.5% of grasp-and-lift trials and 16.7% of full-task trials. For
handover and spelling, the teacher demonstrated only the individual
subtasks. The gains also varied by scene set. GRPO improved reach on the 100
fixed items, and training on the model's own wins improved reach on the
fresh items. For each stage, the 95% interval on the other set included
zero. All scores come from simulation. I also deployed the final checkpoint
on two real YAM arms and demonstrated it picking up plastic bottles and
placing them in a bin. I ran too few physical trials to report a reliable
success rate.

## Reproduction

From the root of the `work` branch, on a GPU host with Docker and the public Halo images
(`whitehalo setup --with-vllm`), run the commands on the host, not inside `whitehalo shell`:
the eval starts Halo's containers itself.
Use `finetune.eval_command` in [submission.yaml](submission.yaml) for the base model
and `run.command` for the merged checkpoint. Run each with `--seed` set to 1, 2 and 3
on one H100. The manifest lists the training commands under `finetune.command` and
the dependency revisions under `builds_on`.

## What was reused

The work builds on Halo, ABC-Sim on MuJoCo, and the base `google/gemma-4-26B-A4B-it` checkpoint,
with vLLM for serving. The manifest lists each with its revision and licence under `builds_on`.

## Acknowledgment

Rules read and accepted by @pham-tuan-binh on 2026-12-03.
