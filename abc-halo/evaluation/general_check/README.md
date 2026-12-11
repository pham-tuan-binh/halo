# general_check: does an adapter hurt general ability?

The judges run a "general check" on base vs tuned: a short fixed set of instruction following, general knowledge, math
and tool use; a clear drop costs points, a large drop disqualifies. Upstream `whitecircle/halo` branch `competition`
(fetched Dec 7 at `4a6c0a60`) ships no such tool or item set, so this is our own stand-in: 400 fixed, text-only items
scored by code, run the same way on the base model and on a merged adapter.

| category | items | source (pinned revision, licence) | scored by |
|---|---|---|---|
| instruction | 100 | IFEval prompts, `google/IFEval` @966cd895 (Apache-2.0), only prompts whose every instruction type has a checker | `checks.py`: our checkers of 22 IFEval instruction types, strict prompt-level (all instructions hold) |
| knowledge | 100 | MMLU test, `cais/mmlu` @c30699e8 (MIT): one question from each of the 57 subjects, then random | the option letter |
| math | 100 | GSM8K test, `openai/gsm8k` @740312ad (MIT) | the number after `Answer:` (else the last number) equals the answer |
| tool | 100 | BFCL v3 simple, `gorilla-llm/Berkeley-Function-Calling-Leaderboard` @61fc0608 (Apache-2.0) | one JSON call `{"name", "arguments"}` from the schema in the prompt: name, every argument's value among the benchmark's possible answers, no unknown argument |

Items are chosen with seed 0 and stored compressed (`items.jsonl.xz`, rebuilt byte for byte by `build_items.py`;
`sources.json` lists the sources). Sampling: one user message, no system prompt, temperature 0, at most 2,048 new
tokens. Tool use is asked through the prompt (schema in, one JSON call out), not through the server's native tool
calling, so the score does not depend on a tool parser.

## Commands (from the checkout root)

```bash
# the item set (once; the result is committed)
S=<dir>; cd $S
hf download google/IFEval ifeval_input_data.jsonl --repo-type dataset --revision 966cd89545d6b6acfd7638bc708b98261ca58e84 --local-dir .
hf download cais/mmlu all/test-00000-of-00001.parquet --repo-type dataset --revision c30699e8356da336a370243923dbaf21066bb9fe --local-dir .
hf download openai/gsm8k main/test-00000-of-00001.parquet --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866 --local-dir .
hf download gorilla-llm/Berkeley-Function-Calling-Leaderboard BFCL_v3_simple.json possible_answer/BFCL_v3_simple.json \
    --repo-type dataset --revision 61fc0608cfd831fcfbbaa676ebdfef0ed963eeda --local-dir .
cd -; python abc-halo/evaluation/general_check/build_items.py --src $S          # needs pyarrow

# one command per model on one H100 (train/sft_steps.sh's `general` stage: serve, run, score)
Y=abc-halo/evaluation/general_check/general.sky.yaml
sky launch -c abc-general $Y --use-spot -i 20 --down -y --env CKPT=/home/gcpuser/ckpt-w1 \
    --env OUT=/home/gcpuser/scratch/abc-runs/general-w1 --env STEP="general base step2678"
sky exec abc-general $Y --env CKPT=/home/gcpuser/ckpt-w1 --env OUT=/home/gcpuser/scratch/abc-runs/general-w1 \
    --env HUB_TEMPLATE=0 --env STEP="general step2678"                  # same weights, our robot template

# against any OpenAI-compatible server, and the paired table
python3 abc-halo/evaluation/general_check/run.py run --base-url http://127.0.0.1:8000/v1 --model <served id> --out <dir>
python3 abc-halo/evaluation/general_check/run.py compare <base dir> <tuned dir> [...]
```

`general NAME` serves `base` (the hub model at its pinned revision) or a merged checkpoint with the model's own chat
template (`HUB_TEMPLATE=1`, the default for this stage: the template saved beside the merged weights is the hub's),
writes `$OUT/general/<name>-hub/{replies.jsonl,scores.json}` (or `-ours` with `HUB_TEMPLATE=0`). `compare` prints each
category's accuracy with a 95 % interval and the paired difference to the first run (2,000 item resamples), and the
worst drop.

## Results, Dec 7 (`results/2026-12-07.md`; replies in `abc-halo/runs/general-check/`, git-ignored)

Base `google/gemma-4-26B-A4B-it` @4d7ae498 against merged step 2678 (w1) and merged v6e step 3462 (stage 2b), each
served by Halo's vLLM image on one H100, greedy. Paired differences to base, 95 % intervals over the 100 items:

| category | base | w1 (2678) | v6e (3462) | w1 − base | v6e − base |
|---|---|---|---|---|---|
| instruction | 0.88 | 0.88 | 0.89 | +0.00 [−0.05, +0.05] | +0.01 [−0.04, +0.06] |
| knowledge | 0.82 | 0.80 | 0.82 | −0.02 [−0.06, +0.02] | +0.00 [−0.05, +0.05] |
| math | 0.93 | 0.93 | 0.94 | +0.00 [−0.03, +0.03] | +0.01 [+0.00, +0.03] |
| tool | 0.94 | 0.93 | 0.93 | −0.01 [−0.03, +0.00] | −0.01 [−0.03, +0.00] |

Published (hub) chat template. Worst drop: w1 knowledge −0.02 [−0.06, +0.02], v6e tool −0.01 [−0.03, +0.00]: no
category drops beyond noise. With our robot template (`gemma4-image-nothink.jinja`, `HUB_TEMPLATE=0`) on the same
weights the numbers are within a point of these (base 0.89 / 0.82 / 0.93 / 0.94, w1 0.91 / 0.81 / 0.93 / 0.93, v6e
0.89 / 0.83 / 0.94 / 0.93), so on text-only prompts the template we publish does not change the general check. The 400
items took 40 s for base once its server was up (32 concurrent requests); serving a merged checkpoint adds its merge and
server start.
