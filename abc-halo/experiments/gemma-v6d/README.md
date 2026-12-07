# gemma-v6d: fourth Gemma-4-26B-A4B warm start (frontier-astra's rewrite of mix v6c)

Agent `smoke27`, 2026-12-07. Same recipe and layout as `../gemma-v6c/` (LoRA r32/a64 on q/k/v/o + native expert LoRA,
lr 1e-4 cosine, 8 rows/step on 4x H100 ZeRO-3, max_length 24,576, one epoch from base Gemma, 2,673 steps). Data:
`abc-halo/runs/frontier-astra/v6c/optimized/split/{train,validation}.jsonl` (21,384 / 1,158 rows, sha256 f39c0b47… /
0ba0da7d…), used as the explicit pair. Checked first with `verify_mix.py` (seeds, exact tokens, images, split overlap,
label spans). Preempted once at step ~550 and resumed from checkpoint 500. Final eval loss 0.1065 (v6c 0.1037).
Checkpoints: `gs://abc-gv6d-ckpt-0/checkpoint-*` (final 2673).

```bash
Y=abc-halo/experiments/gemma-v6d/gemma-v6d.sky.yaml
sky launch -c abc-gv6d $Y --use-spot -i 20 --down -y --env NGPU=4 --env TRAIN_MAXLEN=24576 --env STEP=train
sky exec abc-gv6d $Y --env STEP="prepare step2673"     # then the four evals as in ../gemma-v6c/README.md
sky exec abc-gv6d $Y --gpus H100:1 --env GPU=0 --env PORT=8000 --env JUDGED_MERGED=1 --env STEP="judged step2673"
python3 abc-halo/experiments/gemma-v6d/analyze.py --v6d-step 2673 --json results/analysis.json > results/analysis.md
```

## Results (`results/analysis.md`): v6d is worse than v6c and w1 on every rung

Paired on the fixed rows (seeds 1602-1604 × 8 samples), 95 % row-bootstrap intervals. Deployment mode, silent cap 20.

| cap 20 deploy, final pass | w1 (2678) | v6c (2675) | v6d (2673) | v6d − v6c | v6d − w1 |
|---|---|---|---|---|---|
| reach (100 rows) | 0.497 | 0.550 | **0.328** | −0.223 [−0.285, −0.161] | −0.170 [−0.239, −0.105] |
| touch + grasp_lift (32) | 0.574 | 0.605 | **0.387** | −0.219 [−0.324, −0.109] | −0.188 [−0.270, −0.102] |
| full tasks (42) | 0.057 | 0.051 | **0.039** | −0.012 [−0.042, +0.017] | −0.018 [−0.060, +0.021] |
| judged, 200 items, **cap-20 contract** | 0.550 | – (pilot contract only: 0.490) | **0.330** | – | −0.220 [−0.300, −0.135] |
| judged, 50 held-out, cap-20 contract | 0.34 | – | 0.30 | – | −0.04 [−0.20, +0.12] |

- **AssertionError turns** (the trajectory files: 1,009 of 1,392 cap-20 episodes): **538 of 7,717 assistant turns
  (7.0 %)** end in an `AssertionError`; w1 and v6c have 0. The next turn: changed cell that still asserts 377, changed
  cell without an assert 81, calls done() 67, same cell again 9, episode ended 4. Cap 7: 397 of 5,789 (6.9 %).
- **Full tasks, cap 20, ran out all 20 turns:** w1 98, v6c 154, **v6d 161** of 336. Passes by family (w1/v6c/v6d):
  clutter 8/6/4, handover 3/5/3, put_relative 8/6/6, bottles 0/0/0.
- **False success claims** (done() whose message does not admit failure, final state fails), cap 20: full tasks w1 86
  of 100, v6c 74 of 90, **v6d 137 of 150**; all suites v6c 497 of 1,108, v6d 786 of 1,160. Bare `done('Holding …')`
  stops: v6c 101, v6d 79 (all suites). Settled pass and false claims per task: `results/analysis.md`.
- Longest cap-20 prompt 40,338 tokens; 0 generation errors in 1,392 episodes.

The assert-style cells the data teaches (12,728 of 84,929 train turns contain `assert`, none keep an
`if err < tol` / `else: correct` branch) show up as asserting cells that raise and are rewritten with another assert.
v6d is not a submission candidate.
