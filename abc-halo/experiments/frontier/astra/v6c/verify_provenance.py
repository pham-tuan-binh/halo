"""Compare delivered turns to their original SFT transcripts, before any Astra builder edit."""

import argparse
import ast
import hashlib
import json
import lzma
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("runs/frontier-astra/v6c")


def rows(path):
    with lzma.open(path, "rt") if path.suffix == ".xz" else path.open() as f:
        yield from map(json.loads, f)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(row, tag=None):
    stage = tag or row["mix_tag"]
    # The additional perception rows are read from the full pre-selection gwarm file.
    if row.get("mix_source") == "gemma-warm/additional-perception":
        stage = "additional/gwarm"
    return stage, row["id"]


def pieces(text):
    plan, sep, tail = text.partition("```python\n")
    cell, end, after = tail.rpartition("```")
    if not sep or not end or after.strip():
        raise ValueError("Missing or malformed fenced Python cell")
    # Do not strip whitespace: byte comparison includes the trailing newline.
    return plan, cell.encode("utf-8")


def normalized_input(m, tag):
    if isinstance(m["content"], str):
        return m
    parts = []
    for part in m["content"]:
        if part["type"] == "image":
            name = part["image"]
            # Source first, normalized /MIX path second. Retain everything below
            # the known image root, including the episode folder and camera name.
            if name.startswith("/MIX/images/"):
                prefix = f"/MIX/images/{tag}/"
                if not name.startswith(prefix):
                    raise ValueError(f"Wrong image root: {name}")
                name = name[len(prefix) :]
            else:
                root, sep, name = name.partition("/images/")
                if not sep or not root:
                    raise ValueError(f"Unknown source image path {part}")
            parts.append({**part, "image": name})
        else:
            parts.append(part)
    return {**m, "content": parts}


def correction_path(code):
    """Project the actual 'correcting' branch only if the original switch is recognized."""
    tree = ast.parse(code)
    branches = [
        (i, n)
        for i, n in enumerate(tree.body)
        if isinstance(n, ast.If)
        and n.body
        and n.orelse
        and ast.unparse(n.body[0]) == "print('close enough')"
        and ast.unparse(n.orelse[0]) == "print('correcting')"
    ]
    if len(branches) != 1:
        return None
    i, n = branches[0]
    signature = ast.dump(n.test)
    tree.body[i : i + 1] = n.orelse
    return signature, ast.dump(tree)


def classify_change(old, new):
    if b"done(f'Holding " in old and b"Grip may be empty; check the wrist view." in new:
        return "added_live_gap_guard"
    if b"done('Placed " in old and b"Released and retreated; inspect the next top view." in new:
        return "removed_placement_stop"
    if b"image_delta = np.subtract(target_uv, hand_uv)" in new:
        return "replaced_goal_check"
    return "other_code_edit"


def count_row(original, delivered, totals, strict_goals=False):
    stage = delivered["mix_tag"]
    if stage == "v6-goal" and delivered != original and strict_goals:
        raise ValueError(f"Original goal row changed: {delivered['id']}")
    old = json.loads(original["messages"])
    new = json.loads(delivered["messages"])
    counts = Counter(rows=1)
    if len(new) > len(old):
        raise ValueError(f"New turns lack source evidence: {delivered['id']}")
    if len(new) < len(old):
        if (
            delivered.get("trajectory_complete") is not False
            or not new
            or new[-1]["role"] != "assistant"
            or old[len(new)]["role"] != "user"
        ):
            raise ValueError(f"Unmarked or malformed source prefix: {delivered['id']}")
        counts["retained_source_prefix_rows"] += 1
        counts["omitted_source_cells"] += sum(m["role"] == "assistant" for m in old[len(new) :])
        old = old[: len(new)]
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        if a["role"] != b["role"]:
            raise ValueError(f"Different speaker at {delivered['id']}/{i}")
        if a["role"] != "assistant":
            if normalized_input(a, stage) != normalized_input(b, stage):
                raise ValueError(f"Changed {a['role']} input at {delivered['id']}/{i}")
            counts["matched_" + a["role"] + "_inputs"] += 1
            continue
        if original["row_kind"] != "episode":
            if a != b:
                raise ValueError(f"Changed perception target: {delivered['id']}")
            counts["matched_perception_targets"] += 1
            continue
        old_plan, old_cell = pieces(a["content"])
        new_plan, new_cell = pieces(b["content"])
        counts["python_cells"] += 1
        if i + 1 < len(new):
            counts["cells_with_following_observation"] += 1
        if old_cell == new_cell:
            counts["byte_identical_cells"] += 1
            if i + 1 < len(new):
                counts["byte_identical_action_feedback_pairs"] += 1
            if old_plan != new_plan:
                counts["prose_only_cells"] += 1
            continue
        kind = classify_change(old_cell, new_cell)
        counts["edited_cells"] += 1
        counts["edited_" + kind] += 1
        if i + 1 < len(new):
            if new[i + 1]["role"] != "user":
                raise ValueError(f"Unexpected successor: {delivered['id']}/{i}")
            counts["edited_with_inherited_feedback"] += 1
            text = "\n".join(p["text"] for p in new[i + 1]["content"] if p["type"] == "text")
            stdout = text.partition("\nstdout:\n")[2].split("\nmotions (")[0].splitlines()
            projected = correction_path(old_cell)
            if (
                stdout.count("correcting") == 1
                and "close enough" not in stdout
                and projected is not None
                and projected == correction_path(new_cell)
            ):
                counts["static_identical_executed_correction_path"] += 1
            else:
                counts["edited_with_unverified_execution_path"] += 1
        else:
            counts["edited_without_following_result"] += 1
            counts["terminal_" + kind] += 1
    counts["rows_with_edited_code"] = int(counts["edited_cells"] > 0)
    counts["rows_with_prose_only_cells"] = int(counts["prose_only_cells"] > 0)
    counts["rows_changed_only_in_prose"] = int(
        counts["prose_only_cells"] > 0 and counts["edited_cells"] == 0
    )
    counts["full_source_rows_changed_only_in_prose"] = int(
        counts["rows_changed_only_in_prose"] and not counts["retained_source_prefix_rows"]
    )
    counts["prefix_rows_with_prose_edits_only_in_retained_cells"] = int(
        counts["rows_changed_only_in_prose"] and counts["retained_source_prefix_rows"]
    )
    totals.update(counts)


def audit(out, strict):
    dest = {}
    sums = {}
    for split in ("train", "validation"):
        path = out / (split + ".jsonl.xz")
        sums[path.name] = digest(path)
        for row in rows(path):
            k = key(row)
            if k in dest:
                raise ValueError(f"Duplicate delivered key {k}")
            dest[k] = (split, row)

    inputs = [(BASE / "source.jsonl", None), (BASE / "fixed/v7-scratch.jsonl.xz", "v7-scratch")]
    inputs += [(BASE / f"revised/v7-{s}.jsonl.xz", f"v7-{s}") for s in ("student", "bottle")]
    inputs += [(Path("data/gemma-warm/train.jsonl"), "additional/gwarm")]
    by_split = {s: defaultdict(Counter) for s in ("train", "validation")}
    for path, tag in inputs:
        if tag and not any(k[0] == tag for k in dest):
            continue
        for original in rows(path):
            target = dest.pop(key(original, tag), None)
            if strict and tag is None and original["mix_tag"] == "v6-goal" and target is None:
                raise ValueError(f"Original goal row missing: {original['id']}")
            if target:
                split, row = target
                count_row(original, row, by_split[split][row["mix_tag"]], strict_goals=strict)
    if dest:
        raise ValueError(f"Missing {len(dest)} original rows, e.g. {next(iter(dest))}")

    by_total = {}
    for split, tags in by_split.items():
        total = Counter()
        for counts in tags.values():
            total.update(counts)
        by_total[split] = total
    report = {
        "sha256": sums,
        "by_split": by_total,
        "by_source": by_split,
        "modified_cells_with_new_execution_record": 0,
        "comparison": "UTF-8 bytes inside each Python fence, original source transcript. Input comparison allows image-root relocation only. Static branch equivalence is not a rerun.",
    }
    if any(digest(out / name) != value for name, value in sums.items()):
        raise ValueError("Splits changed during audit")
    (out / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(by_total))
    if strict and any(t["edited_cells"] for t in by_total.values()):
        raise SystemExit("Edited code exists in the source-code-only candidate")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--require-source-code", action="store_true")
    args = p.parse_args()
    audit(args.directory, args.require_source_code)
