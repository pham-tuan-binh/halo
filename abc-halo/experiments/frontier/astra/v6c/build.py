"""Build the corrected mix from immutable source conversations, in a separate directory."""

import argparse
import ast
import hashlib
import json
import lzma
import os
import re
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from common import state, user_text
from split import is_validation
from transformers import AutoTokenizer

MODEL = "google/gemma-4-26B-A4B-it"
REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
CAP = 24576


def image_parts(ms):
    return [
        p
        for m in ms
        if isinstance(m["content"], list)
        for p in m["content"]
        if p["type"] == "image"
    ]


class CounterGemma:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
        self.template = Path("templates/gemma4-image-nothink.jinja").read_text()
        self.image_extra = (
            267  # Measured again by verify_labels.py using the pinned 640x480 processor.
        )

    def count(self, ms):
        rendered = self.tok.apply_chat_template(ms, chat_template=self.template, tokenize=False)
        return len(
            self.tok.backend_tokenizer.encode(rendered, add_special_tokens=False).ids
        ) + self.image_extra * len(image_parts(ms))


BASE = Path("runs/frontier-astra/v6c")
V7_PREFIX = "/home/gcpuser/abc-runs/teacher-v7/scratch/sft/images/"
REPLAY_MARKERS = (
    "I’ll correct the lateral alignment by",
    "The alignment is within tolerance for this step.",
)


def code(msg):
    return msg["content"].split("```python\n", 1)[1].rsplit("```", 1)[0]


def probe_first(messages):
    """All three open-loop calibration motions are local to logged hand positions."""
    statements = ast.parse(code(messages[2])).body
    args = [
        node.value.args[0].elts
        for node in statements
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id in {"go", "goto", "move_to", "step_to"}
    ]
    return (
        len(args) == 3
        and all(
            len(xyz) == 3
            and all(
                re.fullmatch(rf"[sp]\[{i}\](?: [+-] [\d.]+)?", ast.unparse(xyz[i])) for i in (0, 1)
            )
            for xyz in args
        )
        and "robot.state()" in code(messages[2])
        and "np.linalg.lstsq" in code(messages[4])
    )


def guard_carry_stops(messages):
    """Preserve the observed branch, and inspect the wrist if the live grip has emptied."""
    arm_match = re.search(r"^ARM = '(left|right)'$", code(messages[2]), re.M)
    if not arm_match:
        return None
    changed = 0
    for i in range(2, len(messages), 2):
        msg = messages[i]
        original = code(msg)
        if "done(f'Holding " not in original or "gripper_width_m" in original:
            continue
        pattern = r"(?m)^(    )(done\(f'Holding [^\n]+\))$"
        if not re.search(pattern, original):
            return None
        before = original.partition("    done(f'Holding ")[0]
        if not re.search(
            r"if np\.hypot\(\*err\) < [\d.]+:\n    print\('close enough'\)\n$", before
        ):
            return None
        if any(
            cmd in before
            for cmd in ("robot.move(", "go((", "step_to((", "goto((", "move_to((", "robot.gripper(")
        ):
            return None
        st = state(user_text(messages[i - 1]), arm_match[1])
        if not st or st[1] <= 5.1:
            return None
        replacement = (
            "    w = getattr(robot.state(), ARM).gripper_width_m\n"
            "    if w > 0.005:\n        " + r"\2" + "\n"
            "    else:\n        print('Grip may be empty; check the wrist view.')\n"
            "        show(robot.look(ARM + '_wrist'), 'wrist')"
        )
        updated = re.sub(pattern, replacement, original)
        ast.parse(updated)
        prose = msg["content"].split("```python", 1)[0]
        # Keep the recorded image readings, without promising a stop on geometry alone.
        for marker in (" Offset =", " The cell subtracts", " The cell refits"):
            prose = prose.split(marker)[0]
        if "done(" in prose or "I stop" in prose:
            prose = "I’ll check the image offset against the tolerance."
        msg["content"] = (
            prose.strip()
            + " I’ll also check the live finger gap before reporting a hold.\n\n```python\n"
            + updated
            + "```"
        )
        changed += 1
    return changed


def eligible(row, tag):
    if (
        row["sdk_profile"] != "minimal_v2_unaided"
        or row.get("unseen_image_readings")
        or row.get("redacted")
    ):
        return False
    return tag in {"gwarm", "v6b-reach", "v7-scratch"} or (
        tag == "v6-scratch" and row["rung"] == "touch"
    )


def build(args):
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    counts, ids, max_tokens = Counter(), set(), 0
    tokenizer = CounterGemma()
    with ExitStack() as stack:
        files = {
            k: stack.enter_context(lzma.open(out / (k + ".tmp"), "wt", preset=2))
            for k in ("train", "validation")
        }
        for source, is_v7 in ((args.v6, False), (args.v7, True)):
            with lzma.open(source, "rt") if is_v7 else source.open() as f:
                for line in f:
                    row = json.loads(line)
                    tag = "v7-scratch" if is_v7 else row["mix_tag"]
                    if not eligible(row, tag):
                        continue
                    ms = json.loads(row["messages"])
                    if row["row_kind"] == "episode":
                        if not probe_first(ms) or any(
                            marker in row["messages"] for marker in REPLAY_MARKERS
                        ):
                            counts["excluded probe or correction"] += 1
                            continue
                        if any(
                            re.search(r"^\s*assert\s", code(m), re.M)
                            for m in ms
                            if m["role"] == "assistant"
                        ):
                            counts["excluded assertion"] += 1
                            continue
                    if is_v7:
                        guards = guard_carry_stops(ms)
                        if guards is None:
                            counts["excluded ambiguous carry stop"] += 1
                            continue
                        parts = image_parts(ms)
                        if not any("wrist" in p["image"] for p in parts):
                            counts["excluded v7 without wrist"] += 1
                            continue
                        for p in parts:
                            path = Path(p["image"]).relative_to(V7_PREFIX)
                            p["image"] = str(Path("/MIX/images/v7-scratch") / path)
                        row.update(
                            mix_tag=tag,
                            mix_source="teacher-v7/scratch/sft-c3",
                            messages=json.dumps(ms, ensure_ascii=False),
                            tokens_exact=tokenizer.count(ms),
                        )
                    if row["tokens_exact"] + 8 > CAP:
                        counts["excluded length"] += 1
                        continue
                    assert not 10_000 <= row["seed"] < 30_000
                    assert row["id"] not in ids
                    ids.add(row["id"])
                    split = "validation" if is_validation(row["seed"]) else "train"
                    files[split].write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[split] += 1
                    counts[tag] += 1
                    if is_v7:
                        counts["carry guard cells"] += guards
                    max_tokens = max(max_tokens, row["tokens_exact"])
    checksums = {}
    for split in files:
        path = out / (split + ".jsonl.xz")
        os.replace(out / (split + ".tmp"), path)
        with path.open("rb") as f:
            checksums[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(counts=counts, maximum_tokens=max_tokens, sha256=checksums)
    (out / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v6", type=Path, default=BASE / "source.jsonl")
    p.add_argument("--v7", type=Path, default=BASE / "fixed/v7-scratch.jsonl.xz")
    p.add_argument("--out", type=Path, default=BASE / "fixed")
    build(p.parse_args())
