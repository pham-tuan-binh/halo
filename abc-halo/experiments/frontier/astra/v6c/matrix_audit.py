"""Locate literal numeric matrices in assistant programs and independently count fitted maps."""

import argparse
import ast
import json
import lzma
import re
from collections import Counter, defaultdict
from pathlib import Path

from split import is_validation

BASE = Path("runs/frontier-astra/v6c")
NOMINAL = ((0.0, -670.0), (-780.0, 0.0))
FENCE = re.compile(r"```python[ \t]*\n(.*?)\n```", re.S)
# Every nested numeric matrix literal or literal vector subsequently reshaped has
# one of these lexical forms. Confirm its shape and numeric-only contents with AST.
POSSIBLE = re.compile(r"(?:\[|\()\s*(?:\[|\()\s*[-+.]?\d|\breshape\s*\(")
FIT_STDOUT = re.compile(r"^(?:map \(image units per m\)|image map[^:\n]*):\s*\[\[", re.M)


def numeric(value):
    return type(value) in (int, float)


def matrices(code):
    if not POSSIBLE.search(code):
        return
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 2:
            if not all(isinstance(item, (ast.List, ast.Tuple)) for item in node.elts):
                continue
            try:
                value = ast.literal_eval(node)
            except (ValueError, SyntaxError):
                continue
            width = len(value[0])
            if width >= 2 and all(len(row) == width and all(map(numeric, row)) for row in value):
                yield node.lineno, tuple(tuple(row) for row in value)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "reshape"
        ):
            # Check both np.reshape(np.array([...]), (n,m)) and np.array([...]).reshape(n,m).
            if isinstance(node.func.value, ast.Name) and node.func.value.id in ("np", "numpy"):
                if len(node.args) < 2:
                    continue
                array, dimensions = node.args[0], node.args[1:]
            else:
                array, dimensions = node.func.value, node.args
            if isinstance(array, ast.Call) and array.args:
                array = array.args[0]
            try:
                flat = ast.literal_eval(array)
                shape = [ast.literal_eval(d) for d in dimensions]
            except (ValueError, SyntaxError):
                continue
            if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
                shape = list(shape[0])
            if (
                len(shape) == 2
                and all(type(x) is int and x >= 2 for x in shape)
                and isinstance(flat, (list, tuple))
                and all(map(numeric, flat))
                and len(flat) == shape[0] * shape[1]
            ):
                yield (
                    node.lineno,
                    tuple(
                        tuple(flat[start : start + shape[1]])
                        for start in range(0, len(flat), shape[1])
                    ),
                )


def scan_group(path, default_tag, results, examples):
    open_rows = lzma.open if path.suffix == ".xz" else open
    with open_rows(path, "rt") as handle:
        for line in handle:
            row = json.loads(line)
            tag = default_tag or row["mix_tag"]
            stats = results[tag]
            train = not is_validation(row["seed"])
            stats["rows"] += 1
            stats["train_rows"] += train
            flags = set()
            msgs = json.loads(row["messages"])
            for index, msg in enumerate(msgs):
                if msg["role"] == "user":
                    for p in msg["content"] if isinstance(msg["content"], list) else []:
                        if p.get("type") == "text" and FIT_STDOUT.search(p["text"]):
                            flags.add("user_feedback_printed_fit")
                    continue
                if msg["role"] != "assistant":
                    continue
                for program in FENCE.findall(msg["content"]):
                    stats["cells"] += 1
                    if "np.linalg.lstsq(" in program:
                        flags.add("cell_fits_from_observations")
                    if re.search(r"np\.linalg\.solve\(S,\s*np\.subtract\(", program):
                        flags.add("cell_solves_using_S")
                        stats["solve_S_cells"] += 1
                    for lineno, matrix in matrices(program):
                        flags.add("literal_matrix")
                        kind = "nominal_camera_matrix" if matrix == NOMINAL else "other_matrix"
                        flags.add(kind)
                        stats[kind + "_occurrences"] += 1
                        if matrix == NOMINAL and index == 2:
                            flags.add("nominal_in_first_assistant")
                        key = tag + ":" + kind
                        sample = {
                            "id": row["id"],
                            "message_index": index,
                            "cell_line": lineno,
                            "source_line": program.splitlines()[lineno - 1].strip(),
                            "matrix": matrix,
                        }
                        if key not in examples:
                            examples[key] = sample
                        if kind == "other_matrix":
                            variants = examples.setdefault("other_literal_matrices", {})
                            variants.setdefault(json.dumps(matrix), sample)
            if tag == "v6-goal":
                task = msgs[1]["content"][0]["text"].split("\n\n", 1)[0]
                if "within 3 cm of that spot" in task:
                    flags.add("task_specifies_3cm")
                if "2 cm above its top" in task:
                    flags.add("task_specifies_z_band")
                if (
                    "nominal_in_first_assistant" in flags
                    and "cell_solves_using_S" in flags
                    and "cell_fits_from_observations" not in flags
                ):
                    flags.add("nominal_used_without_episode_fit")
            for flag in flags:
                stats["rows_" + flag] += 1
                stats["train_rows_" + flag] += train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=BASE / "revised/matrix-audit.json")
    p.add_argument(
        "--candidate", type=Path, help="Also scan both XZ splits in a delivered candidate"
    )
    args = p.parse_args()
    results = defaultdict(Counter)
    examples = {}
    scan_group(BASE / "source.jsonl", None, results, examples)
    scan_group(BASE / "fixed/v7-scratch.jsonl.xz", "v7-scratch", results, examples)
    for stage in ("student", "bottle"):
        scan_group(BASE / f"revised/v7-{stage}.jsonl.xz", "v7-" + stage, results, examples)
    scan_group(
        Path("data/gemma-warm/train.jsonl"), "gwarm_entire_perception_pool", results, examples
    )
    if args.candidate:
        for split in ("train", "validation"):
            scan_group(
                args.candidate / (split + ".jsonl.xz"), "candidate_" + split, results, examples
            )
    report = {
        "count_unit": "rows unless key names cells or occurrences",
        "feedback": "user_feedback_printed_fit counts the named map printout in user messages, never as policy code",
        "counts": dict(results),
        "examples": examples,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for tag, c in results.items():
        print(
            tag,
            c["rows"],
            c["rows_nominal_camera_matrix"],
            c["rows_other_matrix"],
            c["rows_cell_fits_from_observations"],
            flush=True,
        )


if __name__ == "__main__":
    main()
