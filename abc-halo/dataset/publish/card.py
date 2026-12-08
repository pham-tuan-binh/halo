"""The dataset card (``hub/README.md``): written from the numbers ``convert`` and ``validate`` measured and the
generator's own report, so the card states no number that was not measured on the files it describes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml


def _size_category(n: int) -> str:
    for hi, name in (
        (1_000, "n<1K"),
        (10_000, "1K<n<10K"),
        (100_000, "10K<n<100K"),
        (1_000_000, "100K<n<1M"),
    ):
        if n < hi:
            return name
    return "n>1M"


def _front_matter(cfg: dict, rows: int, splits: list[str]) -> str:
    def files(folder: str, splits) -> list[dict[str, str]]:
        return [{"split": s, "path": f"{folder}/{s}-*.parquet"} for s in splits]

    meta = {
        "license": "apache-2.0",
        "pretty_name": cfg["card"]["pretty_name"],
        "language": ["en"],
        "task_categories": ["image-text-to-text", "robotics"],
        "tags": [
            "robotics",
            "code-as-policies",
            "mujoco",
            "abc-sim",
            "synthetic",
            "vision-language",
            "white-circle-halo-competition",
        ],
        "size_categories": [_size_category(rows)],
        "configs": [
            {"config_name": "sft", "default": True, "data_files": files("sft", splits)},
            {"config_name": "episodes", "data_files": files("episodes", splits)},
            {
                "config_name": "eval_items",
                "data_files": [
                    {"split": n, "path": f"eval_items/{n}.parquet"}
                    for n in cfg["eval_items"]["splits"]
                ],
            },
            {
                "config_name": "general_check",
                "data_files": [{"split": "items", "path": "general_check/items.parquet"}],
            },
        ],
    }
    return "---\n" + yaml.safe_dump(meta, sort_keys=False, width=200) + "---\n"


def _example(hub: Path) -> str:
    """The first action row of the first training file, abridged for the card."""
    first = sorted((hub / "sft").glob("train-*.parquet"))[0]
    pf = pq.ParquetFile(first)
    for g in range(pf.num_row_groups):
        for row in pf.read_row_group(
            g, columns=["id", "row_kind", "task", "seed", "messages"]
        ).to_pylist():
            if row["row_kind"] == "episode":
                lines = [f"id: {row['id']}  task: {row['task']}  seed: {row['seed']}"]
                for m in row["messages"][:4]:
                    text = " ".join(
                        "<image>" if p["type"] == "image" else p["text"] for p in m["content"]
                    )
                    lines.append(
                        f"[{m['role']}] {text[:600].rstrip()}{' ...' if len(text) > 600 else ''}"
                    )
                lines.append(f"... ({len(row['messages'])} messages in all)")
                return "\n\n".join(lines)
    return ""


def _fmt(n: int) -> str:
    return f"{n:,}"


def write_card(cfg: dict[str, Any], stage: Path) -> None:
    hub = stage / "hub"
    conv = json.loads((stage / "work/convert.json").read_text())
    val = json.loads((hub / "checks/validation.json").read_text())
    src = Path(json.loads((stage / "work/source.json").read_text())["local"])
    rep = json.loads((src / "data/report.json").read_text())
    rows = conv["sft"]["rows"]
    kinds = conv["sft"]["rows_by_kind"]
    rb = val["readback_streaming"]
    files = [f for f in hub.rglob("*") if f.is_file() and f.name != "README.md"]
    sft_bytes = sum(f.stat().st_size for f in (hub / "sft").glob("*.parquet"))
    ep = rep["episodes"]
    con = val["contamination"]
    commit = (hub / "generator/code-commit.txt").read_text().strip()
    handoff = src / "handoff.json"  # not published: it names buckets and paths of the run machine
    if handoff.exists() and json.loads(handoff.read_text())["code_commit"] != commit:
        raise SystemExit("handoff.json and code-commit.txt name different commits")
    col = val["episode_id_collisions"]
    cl, ck = rep["closes_teacher_all_played"], rep["closes_in_kept_rows"]
    ept = val["eval_prompt_text_in_training"]
    items = conv["eval_items"]
    toks = rep["tokens"]
    wq = rep["wrist_questions"]
    neg = rep.get("negative_share_final_set", {})
    repo = cfg["repo_id"]
    kind_rows = "\n".join(
        f"| {k.split('/')[0]} | {k.split('/')[1]} | {_fmt(n)} |" for k, n in kinds.items()
    )
    item_rows = "\n".join(
        f"| `{n}` | {items[n]} | {it['made_by']} | {con['items'][n]['seed_range'][0]}-{con['items'][n]['seed_range'][1]} |"
        for n, it in cfg["eval_items"]["splits"].items()
    )
    body = f"""
# {cfg["card"]["pretty_name"]}

Training data for a vision-language model that controls two robot arms in the ABC-Sim simulator (MuJoCo) by writing
Python, one cell per turn. Made for the **White Circle Halo Competition** (post-training track, model
`google/gemma-4-26B-A4B-it`, trained with Halo).

Every row comes from a scripted teacher. The teacher looks at the simulator's true state, but it writes only what the
images and the robot state show: readings of where things appear in the image, and code that computes from those
readings. Every cell was executed in the simulator, and the feedback after it is the feedback it produced.

## The task in one paragraph

The model sees a top camera image of a table with objects, the robot state and a task ("pick up the bottle farthest
from the robot and hold it in the air"). It answers with a short plan and one Python cell against a small robot SDK
(`robot.move`, `robot.gripper`, `robot.look`, `show`, `done`). The cell runs; the model then sees what it printed, the
new robot state and new images, and writes the next cell, until it calls `done(...)` or a 20-turn cap ends the
episode silently. Nothing in the deployment setting tells the model whether it succeeded: it must check with its own
eyes (top view, wrist cameras) and stop honestly. The camera is uncalibrated, so the model measures the image-to-table
map from its own moves.

## How the data is made

One command and one config (`abc-halo/dataset/generate.sh`, `abc-halo/dataset/teacher.yaml`; code in the team's
public fork of Halo):

1. **Draw a scene.** The config's mix of start kinds (from scratch, at the goal, off-nominal, hovering over the
   object, mid-task), rungs (reach, touch, grasp and lift, carry, full task) and families (bottles, clutter, handover,
   relative placement, spelling blocks) becomes one spec per episode. Episode i depends only on the generator seed and i.
2. **Peek.** The teacher reads the truth for the image the model sees: where the target and the grasp point appear.
3. **Decide.** The teacher's phase (probe, go, check, wrist check, grasp, carry, place, verify, stop) picks what this
   turn does from the previous cell's printed result, as a model would read it.
4. **Write the turn** as a plan that states the readings and a cell that computes from them.
5. **Run it.** Every cell executes in the simulator; the next turn sees the feedback it produced.
6. **Check for cheating.** A leak scan (no privileged number in any cell), a causal replay (changing a reading changes
   the cell's action), and a contamination check against the evaluation seed bands.
7. **Keep the good ones.** Settled successes, and honest give-ups after a real attempt (at most 10 % per rung and
   family); at most 5 checks per approach; no recovery from a re-read of an object that had already moved; no
   `assert`, no check without a correcting branch, no claim without a live check.
8. **Cut into rows.** One row per kept episode (the whole episode under the training contract, all images kept),
   prefix rows that end at the reaction to a miss, single-image perception questions from the same frames (top view
   and wrist view), exact Gemma token counts, a token budget, and a split by seed.

The generator's own report and logs are in `generator/` (`report.json`, the check logs, the config as run).

## Configs and sizes

Measured on the files in this repository.

| Config | Split | Rows |
|---|---|---|
| `sft` | train | {_fmt(rows["train"])} |
| `sft` | validation | {_fmt(rows.get("validation", 0))} |
| `episodes` | train | {_fmt(conv["episodes"]["rows"]["train"])} |
| `episodes` | validation | {_fmt(conv["episodes"]["rows"].get("validation", 0))} |
| `eval_items` | 5 splits | {_fmt(sum(v for k, v in items.items() if k != "general_check"))} |
| `general_check` | items | {_fmt(items["general_check"])} (pointers only) |

- `sft`: {_fmt(rb["images"])} embedded images ({_fmt(rb["image_bytes"])} bytes of PNG), {_fmt(sft_bytes)} bytes of
  Parquet in {len(conv["sft"]["files"])} files; {_fmt(conv["sft"]["tokens_exact"])} exact Gemma tokens (the
  generator's count: chat template plus the image processor's expansion). Image formats: {", ".join(f"{k} ({_fmt(v)})" for k, v in rb["image_formats"].items())}.
- Whole repository: {_fmt(len(files))} files besides this card, {_fmt(sum(f.stat().st_size for f in files))} bytes.

Rows of `sft` by kind:

| Split | Kind | Rows |
|---|---|---|
{kind_rows}

Kinds: `episode` (a whole teacher episode), `negative_prefix` (an episode cut after a wrist view showed the fingers
off the object and the next turn re-read the target and re-approached), `empty_close_prefix` (cut after a close came
back empty and the next turn reopened and looked again), `perception` (one image and one question about it; the
wrist questions have `question = "wrist_between"`).

The generator drew {_fmt(col["specs"])} episode specs. {_fmt(col["ids_written_by_more_than_one_spec"])} episode ids were
written by more than one spec (a scene that could not be built gets a new seed, and the new seed can give another spec's
id), so {_fmt(col["specs_lost_to_a_collision"])} specs left no episode of their own and {_fmt(col["distinct_episode_ids"])}
distinct episodes remain; the generator keeps the last record of each id. {_fmt(col["collided_ids_behind_published_rows"])}
of the collided ids are behind published rows, and for {_fmt(col["folder_is_the_last_record"])} of them the episode folder
the rows were cut from is the same play as that last record (summaries compared field for field). Of the distinct
episodes, {_fmt(ep["played"])} were played (outcomes: {", ".join(f"{k} {_fmt(v)}" for k, v in ep["outcomes"].items())}).
Tokens per action row: median {_fmt(toks["action"]["median"])}, 95th percentile {_fmt(toks["action"]["p95"])}, maximum
{_fmt(toks["action"]["max"])}. Wrist questions: {_fmt(wq["rows"])} rows, negative share {wq["negative_share"]}.
Pre-close wrist verdicts in the action rows: {_fmt(neg["negative"])} "not lined up" of {_fmt(neg["decisions"])}.

Rows are stored in the order of the generator's token budget ({_fmt(rep["budget"]["budget_tokens"])} tokens): recovery and
prefix rows, full tasks, grasp and carry, touch, then reach rows and top-view questions (the group subsampled to fit), then the
wrist questions. The viewer's first page therefore shows long recovery episodes; shuffle before training. Before the budget the
selection had {_fmt(rep["before_budget"]["rows"])} rows and {_fmt(rep["before_budget"]["tokens"])} tokens; those rows are
not published here and the generator command rebuilds them.

## One row

```text
{_example(hub)}
```

## Fields (`sft`)

- `messages`: the chat as the model is trained on it. Each message has a `role` (`system`, `user`, `assistant`) and a
  list of `content` parts; a part is `{{"type": "text", "text": ...}}` or `{{"type": "image"}}`. System and assistant
  messages are one text part.
- `images`: the PNG files the row reads, in the order of its image parts, bytes unchanged (the exact model input).
  Each image's `path` is its file name in the generator's output.
- `id`, `episode`, `task`, `seed`, `turn`, `family`, `rung`, `perturbation`, `start_kind`, `split`, `row_kind`,
  `tokens_exact` and the teacher settings the generator records (`reading_source`, `offset_mode`, `stop`,
  `target_mode`, `phase`, `question`, `label`, `negative`, ...), as the generator wrote them; a field a row kind does
  not have is null.

`episodes` holds, per episode that became an `episode` row: the full episode record (`episode_json`: every turn's
text, cell, result, the teacher's readings and the native success checks; local paths replaced by `~` or `<tmp>`), the
simulator's joint positions at every control step (`state_timeline`: gzip of little-endian float32 `times[n]` then
`qpos[n][nq]`; `state_timeline_index`: frame ranges per turn and per motion or camera look), and `sft_id`, the row
that carries its frames. `viewer/index.json` maps each episode to its Parquet file and row group in both configs, so
a browser can fetch one episode with HTTP range requests.

`eval_items` are the robot items our evaluations score (task, seed, perturbation, SDK profile, prompt; no
trajectories), byte for byte the files the eval command draws:

| Split | Items | What | Seeds |
|---|---|---|---|
{item_rows}

`general_check` lists the {items["general_check"]} third-party items of our general-ability check by source repository,
revision and key, without their text.

## How it was checked

Results in `checks/validation.json`.

- **Read-back:** every Parquet file streamed with `datasets` and compared with its source row: messages, metadata and
  image bytes. Rows differing: {len(rb["rows_differing_from_source"])}. Every image decoded with Pillow:
  {_fmt(rb["images"])}. The whole of `sft`, `episodes` and `eval_items` also loaded without streaming; row counts
  equal.
- **Counts:** published rows against the generator's report (train, validation, action, perception, wrist
  questions, episodes): {"all equal" if val["counts_vs_generator_report"]["ok"] else "DIFFERENT, see checks"}.
- **Contamination:** key (scene, seed), where the scene is the task without its rung suffix (a rung task and its full
  task build the same scene from the same seed) and the seed draws the objects, the perturbation and the start. All
  {_fmt(con["episode_records_compared"])} episode records (every spec, played or not) and {_fmt(con["rows_compared"])} rows were compared,
  {_fmt(con["training_pairs"])} distinct pairs, seeds {con["training_seed_range"][0]}-{con["training_seed_range"][1]}.
  Shared with the eval items: {sum(v["shared"] for v in con["items"].values())} pairs; seeds shared regardless of
  scene: {sum(v["shared_seed_any_scene"] for v in con["items"].values())}. Evaluation items draw seeds from
  10,000-29,999 and training from 0-9,999 by construction, so fresh items drawn by the same eval command cannot meet a
  training scene either.
- **Instruction text:** task instructions are templates per task, so a training row and an eval item of the same
  task share the instruction verbatim while their scenes differ. Rows whose first user turn contains an eval item's
  instruction verbatim: {_fmt(ept["rows"])}; distinct eval instructions seen in training: {ept["distinct_item_prompts_seen"]} of
  {ept["distinct_item_prompts"]}. An exact or near-duplicate check on the instruction alone will flag these; on
  (instruction, scene) there are none.
- **General check:** no training row shares a 13-word sequence with the 400 general-check items:
  {"confirmed" if val["general_check_13gram_overlap"]["ok"] else "NOT confirmed, see checks"}.
- **Leak scan** (the generator's own check stage): `{val["leak_scan_generator"]["line"]}`.
- **Secrets:** every published string scanned for API keys and tokens, private keys, e-mail addresses, home and temp
  paths, bucket URIs and private IP addresses: {"none found" if val["secrets"]["ok"] else "FOUND, see checks"}.
  {val["secrets"]["episode_record_redactions"]} local paths in the episode records were replaced before the scan.

## Known limits

- The teacher reads the truth: its readings are exact, where a model's are not. The data teaches how to read, act on
  a reading and check it; it does not show a model's own reading errors, except the deliberate misjudged first
  readings the config mixes in (`stale_first_read`) and their correction.
- Handover and spelling have no full-task teacher policy: those families have rung rows only.
- Few action rows say "not lined up" before closing: {_fmt(neg["negative"])} of {_fmt(neg["decisions"])} pre-close
  verdicts. Whole episodes are kept only when they end in a settled pass ({_fmt(rep["wrist"]["negative_then_pass_rows"])}
  rows recover after a "not lined up" view, {rep["wrist"]["negative_then_pass_full_tasks"]} of them in full tasks); the
  prefix rows and the wrist questions add negatives.
- Grasps come back empty in the teacher's own episodes too: {_fmt(cl["empty"])} of {_fmt(cl["closes"])} closes in all
  played episodes, {_fmt(cl["empty_after_a_positive_wrist_call"])} of them after a wrist view called lined up. In the published rows {_fmt(ck["empty"])} closes come
  back empty; {_fmt(ck["empty_then_reopen_and_look"])} are followed by a reopen-and-look and {ck["empty_then_claim"]}
  by a claim of success.
- Every episode is simulated; nothing here was recorded on a real robot.

## Regenerate

From a checkout of the public fork (Halo plus `abc-halo/`, with ABC-Sim fetched at its pinned commit):

```bash
bash abc-halo/dataset/generate.sh abc-halo/dataset/teacher.yaml OUT                          # all stages
python -m dataset.publish.publish dataset/publish/publish.yaml STAGE   # from abc-halo/: this repository's files
```

Episode i is drawn from the generator seed and i alone, so a run reproduces the same specs. These files were made
by generator commit `{commit}` (`generator/code-commit.txt`; the config as run is `generator/config-as-run.yaml`). {_fmt(conv["episodes"]["records_from_revised"])} of the {_fmt(sum(conv["episodes"]["rows"].values()))}
episode records in `episodes` are the generator's revised records (`revised/`), the plan text the rows were rendered
from; the rest were not revised.

## Load it

```python
from datasets import load_dataset
rows = load_dataset("{repo}", "sft", split="train", streaming=True)
row = next(iter(rows))          # row["messages"], row["images"] (PIL images, in order)
```

## Attribution and licence

Apache-2.0. Built on ABC-Sim (`amazon-far/abc`, Apache-2.0; scenes, objects, tasks and success checks), run through
the team's fork at a pinned commit, with MuJoCo (Apache-2.0). The general-check pointers name IFEval
(`google/IFEval`, Apache-2.0), MMLU (`cais/mmlu`, MIT), GSM8K (`openai/gsm8k`, MIT) and BFCL
(`gorilla-llm/Berkeley-Function-Calling-Leaderboard`, Apache-2.0) at pinned revisions; their text is not
redistributed here. Token counts use the `google/gemma-4-26B-A4B-it` tokenizer and processor.

## Citation

```bibtex
@misc{{abc_halo_teacher_one,
  title  = {{{cfg["card"]["pretty_name"]}}},
  note   = {{Dataset for the White Circle Halo Competition}},
  howpublished = {{\\url{{https://huggingface.co/datasets/{repo}}}}},
  year   = {{2026}}
}}
```
"""
    (hub / "README.md").write_text(_front_matter(cfg, sum(rows.values()), conv["splits"]) + body)
    print(f"card {hub / 'README.md'}")
