#!/usr/bin/env python
"""Build the fixed general-check item set (``items.jsonl.xz``) from public, licence-clean sources pinned by revision.

    python3 abc-halo/evaluation/general_check/build_items.py --src <dir with the downloaded files> --out abc-halo/evaluation/general_check/items.jsonl.xz

100 items per category, chosen with seed 0 (text only):
- instruction: IFEval prompts (google/IFEval, Apache-2.0) whose every instruction has a checker in ``checks.py``;
- knowledge: MMLU test (cais/mmlu, MIT), one question per subject first, then random, as four-option multiple choice;
- math: GSM8K test (openai/gsm8k, MIT), the final number after ``####``;
- tool: BFCL v3 "simple" (gorilla-llm/Berkeley-Function-Calling-Leaderboard, Apache-2.0), one function call whose
  name and arguments are checked against the benchmark's possible answers.
The download commands (pinned revisions) are in the README.
"""

from __future__ import annotations

import argparse
import json
import lzma
import random
from pathlib import Path

import pyarrow.parquet as pq

from checks import IFEVAL_CHECKERS

PER_CATEGORY = 100
SOURCES = {
    "instruction": {"repo": "google/IFEval", "revision": "966cd89545d6b6acfd7638bc708b98261ca58e84",
                    "file": "ifeval_input_data.jsonl", "license": "apache-2.0"},
    "knowledge": {"repo": "cais/mmlu", "revision": "c30699e8356da336a370243923dbaf21066bb9fe",
                  "file": "all/test-00000-of-00001.parquet", "license": "mit"},
    "math": {"repo": "openai/gsm8k", "revision": "740312add88f781978c0658806c59bc2815b9866",
             "file": "main/test-00000-of-00001.parquet", "license": "mit"},
    "tool": {"repo": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
             "revision": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
             "file": "BFCL_v3_simple.json + possible_answer/BFCL_v3_simple.json", "license": "apache-2.0"},
}
_LETTERS = "ABCD"


def instruction(src: Path, rng: random.Random) -> list[dict]:
    rows = [json.loads(x) for x in (src / "ifeval_input_data.jsonl").read_text().splitlines() if x.strip()]
    ok = [r for r in rows if all(i in IFEVAL_CHECKERS for i in r["instruction_id_list"])]
    return [{"id": f"ifeval-{r['key']}", "category": "instruction", "prompt": r["prompt"],
             "check": {"instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]}}
            for r in sorted(rng.sample(ok, PER_CATEGORY), key=lambda r: r["key"])]


def knowledge(src: Path, rng: random.Random) -> list[dict]:
    rows = pq.read_table(src / "all/test-00000-of-00001.parquet").to_pylist()
    for i, r in enumerate(rows):
        r["index"] = i
    by_subject: dict[str, list[dict]] = {}
    for r in rows:
        by_subject.setdefault(r["subject"], []).append(r)
    picked = [rng.choice(v) for _, v in sorted(by_subject.items())]
    rest = [r for r in rows if r not in picked]
    picked += rng.sample(rest, PER_CATEGORY - len(picked))
    out = []
    for r in sorted(picked, key=lambda r: r["index"]):
        options = "\n".join(f"{_LETTERS[j]}. {c}" for j, c in enumerate(r["choices"]))
        prompt = (f"The following is a multiple choice question about {r['subject'].replace('_', ' ')}.\n\n"
                  f"{r['question']}\n\n{options}\n\nAnswer with the letter of the correct option only.")
        out.append({"id": f"mmlu-{r['index']}", "category": "knowledge", "prompt": prompt,
                    "check": {"answer": _LETTERS[r["answer"]]}})
    return out


def math(src: Path, rng: random.Random) -> list[dict]:
    rows = pq.read_table(src / "main/test-00000-of-00001.parquet").to_pylist()
    idx = sorted(rng.sample(range(len(rows)), PER_CATEGORY))
    out = []
    for i in idx:
        r = rows[i]
        answer = r["answer"].split("####")[-1].strip().replace(",", "")
        prompt = (f"{r['question']}\n\nSolve the problem. End your reply with a line of the form "
                  f"'Answer: <number>'.")
        out.append({"id": f"gsm8k-{i}", "category": "math", "prompt": prompt, "check": {"answer": answer}})
    return out


def tool(src: Path, rng: random.Random) -> list[dict]:
    qs = [json.loads(x) for x in (src / "BFCL_v3_simple.json").read_text().splitlines() if x.strip()]
    ans = {a["id"]: a["ground_truth"] for a in
           (json.loads(x) for x in (src / "possible_answer/BFCL_v3_simple.json").read_text().splitlines() if x.strip())}
    out = []
    for q in sorted(rng.sample(qs, PER_CATEGORY), key=lambda q: int(q["id"].split("_")[-1])):
        user = q["question"][0][-1]["content"]
        schema = json.dumps(q["function"])
        prompt = (f"You can call these functions:\n{schema}\n\nRequest: {user}\n\nReply with exactly one function call "
                  'as a JSON object {"name": <function name>, "arguments": {<argument>: <value>, ...}} and nothing else.')
        out.append({"id": f"bfcl-{q['id']}", "category": "tool", "prompt": prompt,
                    "check": {"ground_truth": ans[q["id"]]}})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("items.jsonl.xz"))
    a = p.parse_args()
    items = []
    for build in (instruction, knowledge, math, tool):
        items += build(a.src, random.Random(0))
    # xz with a fixed preset: the same bytes on every rebuild, and the file stays small enough to commit.
    a.out.write_bytes(lzma.compress("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items).encode(),
                                    preset=9))
    a.out.with_name("sources.json").write_text(json.dumps(SOURCES, indent=1) + "\n")
    print(f"items={len(items)} out={a.out}")


if __name__ == "__main__":
    main()
