"""Build the full v6c training variant from the original mix, logs and actual wrist replays."""

import argparse
import ast
import filecmp
import hashlib
import json
import os
import re
import textwrap
from collections import Counter
from pathlib import Path

from common import load_records, reply, state, user_text, verified_stop
from PIL import Image
from transformers import AutoTokenizer

MODEL = "google/gemma-4-26B-A4B-it"
REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
CAP = 24576
OBS_END = re.compile(
    r" (?:Offset = target minus gripper|The cell |Done, stating|I compare them in centimetres|"
    r"Near the object's top|Under [\d.]+ cm means)"
)
CELL = re.compile(r"(.*?)\n\s*```python\n(.*?)\n```\s*\Z", re.S)


def specialize(content, feedback):
    """Keep the observed branch and its precondition in selected correction examples."""
    match = CELL.fullmatch(content)
    if not match or "print('correcting')" not in match[2]:
        return
    if not re.search(r"^Cell \d+ status: ok$", feedback, re.M):
        return
    stdout = feedback.partition("\nstdout:\n")[2].split("\nmotions (")[0].splitlines()
    labels = ["close enough", "correcting"]
    hits = [label for label in labels if label in stdout]
    if len(hits) != 1 or stdout.count(hits[0]) != 1:
        return
    code = match[2]
    tree = ast.parse(code)
    lines = code.splitlines()
    for index, stmt in enumerate(tree.body):
        if not isinstance(stmt, ast.If) or not stmt.orelse:
            continue
        test = ast.unparse(stmt.test)
        if not re.fullmatch(r"np\.hypot\(\*err\) < 0\.0\d+", test):
            continue
        arms = [stmt.body, stmt.orelse]
        if [ast.unparse(a[0]) for a in arms] != [f"print({v!r})" for v in labels]:
            continue
        take_else = hits == ["correcting"]
        arm = arms[int(take_else)]
        condition = f"not ({test})" if take_else else test
        guard = f"assert {condition}"
        body = textwrap.dedent("\n".join(lines[arm[0].lineno - 1 : arm[-1].end_lineno]))
        new_code = "\n".join([*lines[: stmt.lineno - 1], guard, body, *lines[stmt.end_lineno :]])
        tree.body[index : index + 1] = [*ast.parse(guard).body, *arm]
        assert ast.dump(tree) == ast.dump(ast.parse(new_code))
        obs = OBS_END.split(match[1], maxsplit=1)
        if len(obs) != 2:
            return
        action = (
            "I’ll correct the offset and check the next view."
            if take_else
            else "The alignment is within tolerance for this step. I’ll proceed and check the result."
        )
        return reply(obs[0] + " " + action, new_code), hits[0]


def measured_lift(observation, arm):
    hand = state(observation, arm)
    if not hand or hand[1] <= 5:
        return ""
    logs = re.findall(r"^\w+: (\[\(.*?\)\])$", observation, re.M)
    if not logs:
        return ""
    poses = ast.literal_eval(logs[-1])
    if len(poses) < 2:
        return ""
    low, high = poses[-2:]
    if (
        len(low) != 3
        or len(high) != 3
        or max(abs(v - w) for v, w in zip(hand[0], high, strict=True)) > 0.002
    ):
        return ""
    rise = high[2] - low[2]
    if 0.03 < rise < 0.25 and abs(low[0] - high[0]) + abs(low[1] - high[1]) < 0.045:
        return f"The {arm} tool rose {rise * 100:.1f} cm and the fingers are still {hand[1]:.1f} mm apart."
    return ""


def transform(row, rec, ms):
    changed = Counter()
    if row.get("redacted") or row.get("unseen_image_readings"):
        return changed
    # Retain general correction procedures alongside examples of selecting one action.
    picked = hashlib.sha256(row["id"].encode()).digest()[0] < 128
    if picked:
        for i in range(2, len(ms) - 2, 2):
            if result := specialize(ms[i]["content"], user_text(ms[i + 1])):
                ms[i]["content"], label = result
                changed[label] += 1
    if verified_stop(row, rec, ms):
        match = CELL.fullmatch(ms[-1]["content"])
        if match:
            obs = OBS_END.split(match[1], maxsplit=1)
            if len(obs) == 2:
                # The source supplies the actual successful report. Drop numeric error
                # suffixes which the old final cell computed only after this observation.
                claim = rec["done_message"].split(":")[0].rstrip(".") + "."
                if claim not in {"Not completed.", "Incomplete."}:
                    evidence = obs[0]
                    if row["rung"] == "grasp_lift" and rec.get("teacher", {}).get("arm"):
                        lift = measured_lift(user_text(ms[-2]), rec["teacher"]["arm"])
                        if lift:
                            evidence = lift
                            changed["stop with measured lift and gap"] += 1
                    ms[-1]["content"] = reply(evidence, f"done({claim!r})")
                    changed["direct stop"] += 1
    return changed


def image_parts(ms):
    return [
        p
        for m in ms
        if isinstance(m["content"], list)
        for p in m["content"]
        if p["type"] == "image"
    ]


class CounterGemma:
    def __init__(self, calibration):
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
        self.template = Path("templates/gemma4-image-nothink.jinja").read_text()
        self.image_extra = json.loads(calibration.read_text())["image_tokens_by_size"]["640x480"]

    def count(self, ms):
        rendered = self.tok.apply_chat_template(ms, chat_template=self.template, tokenize=False)
        return len(
            self.tok.backend_tokenizer.encode(rendered, add_special_tokens=False).ids
        ) + self.image_extra * len(image_parts(ms))


def attach_images(ms, root, subdir, out, original):
    # Hard links keep the export standalone for new images without consuming another copy.
    for p in image_parts(ms):
        src = Path(p["image"])
        rel = (
            src.relative_to(root.resolve())
            if original
            else src.relative_to("/MIX/images/" + subdir)
        )
        src = root / rel
        dest = out / "images" / subdir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            os.link(src, dest)
        elif not src.samefile(dest) and not filecmp.cmp(src, dest, shallow=False):
            raise ValueError(f"Existing image differs from the source: {dest}")
        with Image.open(dest) as im:
            assert im.size == (640, 480)
            im.verify()
        p["image"] = str(Path("/MIX/images") / subdir / rel)


def run(a):
    recs = load_records(a.records)
    counter = CounterGemma(a.astra / "tokens.json")
    replay = {}
    attempts = [json.loads(line) for line in (a.replay / "attempts.jsonl").open()]
    assert len({r["source_id"] for r in attempts}) == len(attempts) == a.expected_attempts
    for result in attempts:
        if result["outcome"] == "pass":
            row = json.loads((a.replay / "rows" / (result["id"] + ".json")).read_text())
            assert row["source_id"] == result["source_id"]
            replay[result["source_id"]] = row
    recordings = [json.loads(line) for line in (a.astra / "train.jsonl").open()]
    orig_counts = {
        r["id"]: r["tokens"] for r in json.loads((a.astra / "tokens.json").read_text())["per_row"]
    }
    a.out.mkdir(exist_ok=True, parents=True)
    counts, tags, tokens, edits, seen = Counter(), Counter(), [], Counter(), set()
    digest = hashlib.sha256()
    audit = a.out / "edits.jsonl.tmp"
    dst = a.out / "train.jsonl.tmp"

    def emit(f, row):
        assert row["id"] not in seen and 0 < row["tokens_exact"] + 8 <= CAP
        assert all(
            key in row
            for key in ("messages", "episode", "task", "seed", "turn", "n_assistant", "n_images")
        )
        assert row["n_assistant"] >= 1
        seen.add(row["id"])
        tokens.append(row["tokens_exact"])
        tags[row["mix_tag"]] += 1
        line = json.dumps(row, ensure_ascii=False) + "\n"
        digest.update(line.encode())
        f.write(line)

    with dst.open("w") as f, audit.open("w") as log:
        for idx, line in enumerate(a.source.open()):
            row = json.loads(line)
            counts["original rows"] += 1
            counts["original tokens"] += row["tokens_exact"]
            row_id = row["id"]
            if row_id in replay:
                original_episode = row["episode"]
                row = replay.pop(row_id)
                row.update(episode=original_episode, turn=row["n_assistant"])
                ms = json.loads(row["messages"])
                for message in ms:
                    if message["role"] == "user":
                        for part in message["content"]:
                            if part.get("type") == "text" and part["text"].startswith(
                                "[image: camera "
                            ):
                                part["text"] = part["text"].replace(", ]", "]")
                attach_images(ms, a.replay / "images/astra-v6c", "astra-v6c", a.out, False)
                row["messages"] = json.dumps(ms, ensure_ascii=False)
                row["tokens_exact"] = counter.count(ms)
                counts["replaced by wrist replay"] += 1
                log.write(json.dumps({"id": row["id"], "replaces": row_id}) + "\n")
            elif row["mix_tag"] == "gwarm":
                counts["unchanged perception"] += 1
            else:
                rec = recs[row["mix_tag"], row["episode"]]
                ms = json.loads(row["messages"])
                assert row["n_assistant"] == sum(m["role"] == "assistant" for m in ms)
                changes = transform(row, rec, ms)
                if changes:
                    # Validate the original token convention on a sample of changed rows.
                    if counts["changed original episodes"] % 193 == 0:
                        assert counter.count(json.loads(row["messages"])) == row["tokens_exact"], (
                            row_id
                        )
                        counts["original token comparisons"] += 1
                    row["tokens_exact"] = counter.count(ms)
                    row.pop("tokens_est", None)
                    row["messages"] = json.dumps(ms, ensure_ascii=False)
                    edits.update(changes)
                    counts["changed original episodes"] += 1
                    log.write(json.dumps({"id": row_id, "changes": changes}) + "\n")
                else:
                    counts["unchanged original episodes"] += 1
            emit(f, row)
            if idx % 2000 == 0 and recordings:
                demo = recordings.pop(0)
                ms = json.loads(demo["messages"])
                attach_images(ms, a.astra / "images", "astra-frontier", a.out, True)
                demo.update(
                    messages=json.dumps(ms, ensure_ascii=False),
                    mix_tag="astra-frontier",
                    turn=demo["n_assistant"],
                    tokens_exact=counter.count(ms),
                )
                assert demo["tokens_exact"] == orig_counts[demo["id"]]
                counts["authentic Astra"] += 1
                emit(f, demo)
            if idx % 2000 == 0:
                print(f"processed {idx + 1}", flush=True)
    assert not recordings and not replay
    tokens.sort()
    report = {
        "counts": counts,
        "edited_cells": edits,
        "by_source": tags,
        "rows": len(seen),
        "tokens": sum(tokens),
        "max": tokens[-1],
        "p95": tokens[int(0.95 * len(tokens))],
        "median": tokens[len(tokens) // 2],
        "sha256": digest.hexdigest(),
        "replay_outcomes": Counter(r["outcome"] for r in attempts),
    }
    audit.replace(a.out / "edits.jsonl")
    dst.replace(a.out / "train.jsonl")
    (a.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    base = Path("runs/frontier-astra")
    p.add_argument("--source", type=Path, default=base / "v6c/source.jsonl")
    p.add_argument("--replay", type=Path, default=base / "v6c/replay")
    p.add_argument("--astra", type=Path, default=base / "sft")
    p.add_argument("--out", type=Path, default=base / "v6c/optimized")
    p.add_argument("--records", type=Path, default=Path("data/teacher-v6b/records"))
    p.add_argument("--expected-attempts", type=int, default=192)
    run(p.parse_args())
