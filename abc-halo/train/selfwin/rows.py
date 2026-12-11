"""selfwin stage 1c: the training rows from every rollout chunk, filtered and checked as the published set was.

    abc-halo/.venv-halo/bin/python rows.py CHUNKS_DIR OUT [--excl EXCL --judged JUDGED]

CHUNKS_DIR holds the chunk folders the rollouts wrote (episodes.jsonl, rows.jsonl, images/). Every drop is counted:
  1. the win: the model ended the episode with done() (deployment mode, end_on_success false) and the task's own
     settled check passes there; no infrastructure error;
  2. no invalid episode, no non-ok cell (error / unreachable / timeout / budget_exhausted / rejected), no turn
     without a cell (no-code or empty turns, a length-capped reply);
  3. at or under the rung's median turn count of the wins left after 2; one row per scene (task, seed);
  4. the published set's checks: the wording scans (``dataset/scans.py``), the privileged-number scan's plan test
     (``select._METRIC_OFFSET``: a distance in cm to an object stated before any cell has run, i.e. in the first
     plan), seeds in the train band, no (scene, seed) and no seed shared with the eval items, no 13-gram shared with
     the general check, no secret pattern, every image file present,
     exact Gemma tokens (``dataset/scripts/count_tokens.py``, teacher.yaml's settings) with tokens + 8 <= 24,576.
Writes OUT/train.jsonl (image paths rewritten from ``/selfwin/`` to CHUNKS_DIR) and OUT/report.json.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import lzma
import statistics
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dataset.publish.publish import _ngrams, _scene, _secrets, _strings  # noqa: E402
from dataset.scans import plan_of, row_problems  # noqa: E402
from dataset.select import _METRIC_OFFSET  # noqa: E402

MAX_LENGTH = 24576
MARGIN = 8


def _jsonl(path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("chunks", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--excl", type=Path, required=True, help="scenes.py's EXCL folder (eval item files).")
    p.add_argument("--judged", type=Path, required=True, help="scenes.py's JUDGED folder.")
    a = p.parse_args()
    chunks = a.chunks.resolve()
    dropped: dict[str, int] = collections.Counter()

    episodes, rows = [], {}
    for d in sorted(d for d in chunks.iterdir() if d.is_dir()):
        episodes += _jsonl(d / "episodes.jsonl")
        for r in _jsonl(d / "rows.jsonl"):
            r["messages"] = r["messages"].replace('"/selfwin/', f'"{chunks}/')
            rows[r["episode"]] = r
    stats = {"episodes": len(episodes), "success": sum(e["success"] for e in episodes)}
    per_rung = collections.defaultdict(list)
    for e in episodes:
        per_rung[e["rung"]].append(e)
    def rates(es: list[dict]) -> dict:
        n = len(es)
        done_win = [e for e in es if e["success"] and e["end"] == "agent_done"]
        return {
            "episodes": n,
            # the win: the model ended it with done() and the settled check passes there
            "win_done_and_settled": round(len(done_win) / n, 4),
            # what a success check ending the episode would have scored: success met at any point
            "ever_success": round(sum(bool(e["ever_success"]) for e in es) / n, 4),
            "settled_success_any_end": round(sum(e["success"] for e in es) / n, 4),
            "ends": dict(collections.Counter(e["end"] for e in es)),
            "turns_mean": round(statistics.fmean(e["generations"] for e in es), 2),
            "turns_median": statistics.median(e["generations"] for e in es),
            "turns_mean_wins": round(statistics.fmean(e["generations"] for e in done_win), 2) if done_win else None,
        }

    stats["all"] = rates(episodes)
    stats["by_rung"] = {rung: rates(es) for rung, es in sorted(per_rung.items())}

    wins = []
    for e in episodes:
        if e["error"]:
            dropped["infrastructure error"] += 1
        elif not e["success"]:
            dropped["settled check fails"] += 1
        elif e["end"] != "agent_done":
            dropped["not ended by the model's done()"] += 1
        elif e["invalid_reason"]:
            dropped["invalid"] += 1
        elif any(v for k, v in (e["cells"] or {}).items() if k != "ok"):
            dropped["a non-ok cell"] += 1
        elif e["no_code_turns"] or e["empty_turns"] or e["length_capped"]:
            dropped["a turn without a cell"] += 1
        else:
            wins.append(e)
    median = {
        rung: statistics.median(e["generations"] for e in wins if e["rung"] == rung)
        for rung in sorted({e["rung"] for e in wins})
    }
    kept, scenes = [], set()
    for e in wins:
        if e["generations"] > median[e["rung"]]:
            dropped["over the rung's median turns"] += 1
        elif (e["task"], e["seed"]) in scenes:
            dropped["repeat scene"] += 1
        else:
            scenes.add((e["task"], e["seed"]))
            kept.append(rows[e["episode"]])

    # The published set's checks (dataset/publish/publish.py stage_validate), on these rows.
    eval_rows = [r for f in glob.glob(str(a.excl / "*.jsonl")) if "fixed_" in f or "fresh_" in f for r in _jsonl(f)]
    eval_rows += [r for f in glob.glob(str(a.judged / "s*-*" / "*.jsonl")) for r in _jsonl(f)]
    eval_pairs = {(_scene(r["task"]), int(r["seed"])) for r in eval_rows}
    eval_seeds = {int(r["seed"]) for r in eval_rows}
    eval_prompts = sorted({r["prompt"] for r in eval_rows})
    with lzma.open(ROOT / "evaluation/general_check/items.jsonl.xz", "rt") as f:
        general_grams = set().union(*(_ngrams(json.loads(line)["prompt"]) for line in f))
    secrets: dict[str, list] = {}
    same_instruction = 0
    checked = []
    for r in kept:
        msgs = json.loads(r["messages"])
        replies = [m["content"] for m in msgs if m["role"] == "assistant"]
        images = [p["image"] for m in msgs if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image"]
        # Image paths relative to the chunk root, as the published scan saw them (hub rows carry relative paths).
        texts = [t.replace(f"{chunks}/", "") for t in _strings({k: v for k, v in r.items() if k != "messages"}) + _strings(msgs)]
        found: dict[str, list] = {}
        for t in texts:
            _secrets(t, found)
        first_user = msgs[1]["content"][0]["text"]
        if row_problems(r):
            dropped["wording scan"] += 1
        elif _METRIC_OFFSET.search(plan_of(replies[0])):
            dropped["privileged number: cm offset in the first plan"] += 1
        elif not 0 <= int(r["seed"]) < 10_000:
            dropped["seed outside the train band"] += 1
        elif (_scene(r["task"]), int(r["seed"])) in eval_pairs or int(r["seed"]) in eval_seeds:
            dropped["eval (scene, seed) or eval seed"] += 1
        elif general_grams & _ngrams("\n".join(texts)):
            dropped["13-gram shared with the general check"] += 1
        elif found:
            dropped["secret pattern"] += 1
            for k, v in found.items():
                secrets.setdefault(k, []).extend(v[:3])
        elif not all(Path(i).is_file() for i in images):
            dropped["missing image"] += 1
        elif len(images) != r["n_images"]:
            dropped["image count mismatch"] += 1
        else:
            # Reported, as the published set reports it: an eval item's instruction verbatim, in another scene.
            same_instruction += any(p in first_user for p in eval_prompts)
            checked.append(r)

    a.out.mkdir(parents=True, exist_ok=True)
    pre = a.out / "pre-tokens.jsonl"
    pre.write_text("".join(json.dumps(r) + "\n" for r in checked))
    t = yaml.safe_load((ROOT / "dataset/teacher.yaml").read_text())["tokens"]
    subprocess.run(
        [sys.executable, str(ROOT / "dataset/scripts/count_tokens.py"), "--rows", str(pre), "--out", str(a.out / "tokens.json"),
         "--model", t["model"], "--revision", t["revision"], "--template", str(ROOT / t["template"]),
         "--image-size", t["image_size"], "--per-row"],
        check=True, stdout=subprocess.DEVNULL,
    )
    tokens = {x["id"]: x["tokens"] for x in json.loads((a.out / "tokens.json").read_text())["per_row"]}
    final = []
    for r in checked:
        r["tokens_exact"] = tokens[r["id"]]
        if r["tokens_exact"] + MARGIN > MAX_LENGTH:
            dropped["over max tokens"] += 1
        else:
            final.append(r)
    pre.unlink()
    with open(a.out / "train.jsonl", "w") as f:
        for r in final:
            f.write(json.dumps(r) + "\n")
    report = {
        **stats,
        "median_turns_of_wins": median,
        "eval_instruction_text_in_rows (same instruction, other scene; reported, not dropped)": same_instruction,
        "secret_matches": secrets,
        "dropped": dict(dropped),
        "rows": len(final),
        "rows_by_rung": dict(collections.Counter(r["rung"] for r in final)),
        "rows_by_family": dict(collections.Counter(r["family"] for r in final)),
        "tokens": {"sum": sum(r["tokens_exact"] for r in final), "max": max((r["tokens_exact"] for r in final), default=0)},
    }
    (a.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
