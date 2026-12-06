"""Audit the delivered Astra correction rows, independently of builder decisions."""

import argparse
import ast
import hashlib
import json
import lzma
import re
from collections import Counter
from pathlib import Path

from restore_traj import detect_backward_probe

PROBE = re.compile(r"s\[0\](?: [+-] [\d.]+)?, s\[1\](?: [+-] [\d.]+)?, [\d.]+")
CAP = re.compile(
    r"(?:Turns remaining:|budget: turns \d+/|turn budget exhausted|this is your last turn"
    r"|\b\d+ turns? (?:left|remaining)\b|\bturn \d+ (?:of|/) \d+)",
    re.I,
)
LATERAL = re.compile(r"(?:correct|shift|offset).*?lateral alignment by\s+[\d.]+\s*cm", re.I)
NUMERIC_CORRECTION = re.compile(
    r"\b(?:correct|shift|offset|short|overshot|missed|off by|step by)\b.{0,24}?"
    r"\bby [-\d.]+ cm",
    re.I,
)
CONDITIONAL_TOLERANCE = (
    "the next look decides: within tolerance, i stop; otherwise i correct again."
)
SITES = {"go", "step_to", "goto", "move_to", "robot.move"}


def first_motion(code, tree, source=None):
    # Current teacher templates define a move wrapper, then invoke it at module scope.
    # Unrecognized control flow goes to review rather than being counted as a probe.
    calls = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) in SITES
    ]
    if not calls:
        if source == "v6-goal":
            nominal = "np.array([[0.0, -670.0], [-780.0, 0.0]])"
            for n in tree.body:
                if not isinstance(n, ast.If):
                    continue
                condition = ast.unparse(n.test)
                if (
                    re.fullmatch(
                        r"np\.hypot\(\*err\) < 0\.0(?:15|2|25) and -0\.01 <= up <= 0\.02", condition
                    )
                    and nominal in ast.unparse(tree)
                    and "np.linalg.solve(" in code
                    and "robot.state()" in code
                    and any(
                        isinstance(v, ast.Call) and ast.unparse(v.func) == "done"
                        for stmt in n.body
                        for v in ast.walk(stmt)
                    )
                    and any(
                        isinstance(v, ast.Call) and ast.unparse(v.func) in SITES
                        for stmt in n.orelse
                        for v in ast.walk(stmt)
                    )
                ):
                    return "nominal_camera_prior_goal_check"
        # A restored goal may already satisfy the instruction at reset. Success
        # needs image displacement, height and an open hand. The alternate branch probes.
        for n in tree.body:
            if (
                isinstance(n, ast.If)
                and ast.unparse(n.test)
                == "np.hypot(*image_delta) <= 5 and est_height / 2 <= z <= est_height + 0.015 and (gap >= 0.08)"
                and len(n.body) == 1
                and ast.unparse(n.body[0]).startswith("done(")
                and "robot.move(" in ast.unparse(n.orelse[0])
                and "robot.state()" in code
            ):
                return "guarded_goal_check"
        return "unrecognized_first_motion"
    first = calls[0]
    value = (
        first.args[0]
        if first.args
        else next((kw.value for kw in first.keywords if kw.arg in {"left", "right"}), None)
    )
    if isinstance(value, (ast.List, ast.Tuple)) and len(value.elts) == 3:
        try:
            xyz = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            xyz = None
        if xyz and all(type(v) in (float, int) for v in xyz):
            return "literal_first_xyz"
        if (
            PROBE.fullmatch(", ".join(ast.unparse(v) for v in value.elts))
            and "robot.state()" in code
            and ".pose.position" in code
            and re.search(r"^s = \w+\[0\]$", code, re.M)
            and "show(robot.look('top')" in code
            and "'A')" in code
            and "'B')" in code
        ):
            return "relative_first_probe"
    return "unrecognized_first_motion"


def holding_calls(tree):
    parents = {child: p for p in ast.walk(tree) for child in ast.iter_child_nodes(p)}
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "done"
            and node.args
        ):
            continue
        arg = node.args[0]
        head = arg.values[0] if isinstance(arg, ast.JoinedStr) and arg.values else arg
        if not (
            isinstance(head, ast.Constant)
            and isinstance(head.value, str)
            and head.value.lower().startswith("holding ")
        ):
            continue
        tests = []
        while node in parents:
            parent = parents[node]
            if isinstance(parent, ast.If):
                test = ast.unparse(parent.test)
                tests.append(test if node in parent.body else f"else: {test}")
            node = parent
        yield tests


def audit(row, total, failures):
    ms = json.loads(row["messages"])
    counts = Counter()
    images = []
    counts["backward_solved_probe"] += int(detect_backward_probe(row, ms))
    counts["rows"] += 1
    source = row["mix_tag"]
    counts["source_" + source] += 1
    # Digest of system_prompt(golden unaided SDK, observation="image",
    # max_images=3, show_turn_budget=False) in packages/abc-halo-env.
    if ms[0]["role"] != "system" or hashlib.sha256(ms[0]["content"].encode()).hexdigest() != (
        "57b88d26265886221a3593538e33f6e296c2b8811f58b2e6079517c2e6cdb510"
    ):
        counts["wrong_system_prompt"] += 1
    if row.get("sdk_profile") != "minimal_v2_unaided":
        counts["wrong_profile"] += 1
    if row.get("seed") is None or row["seed"] < 0 or 10000 <= row["seed"] < 30000:
        counts["forbidden_seed"] += 1
    if row.get("redacted") or row.get("unseen_image_readings"):
        counts["redacted_or_unseen"] += 1
    if source in {"astra-v6c", "astra-frontier"} or row["id"].startswith(("astra-", "wrist-")):
        counts["old_astra_source"] += 1
    is_episode = row["row_kind"] == "episode"
    counts["episodes"] += int(is_episode)
    counts["authentic_episodes"] += int(row.get("origin") == "frontier-astra")
    for m in ms:
        parts = m["content"]
        if isinstance(parts, str):
            parts = [{"type": "text", "text": parts}]
        for part in parts:
            if part["type"] == "image":
                images.append(part["image"])
            elif CAP.search(part.get("text", "")):
                counts["visible_cap"] += 1
    wrist = sum("wrist" in Path(img).name.lower() for img in images)
    counts["wrist_frames"] += wrist
    counts["wrist_episodes"] += int(is_episode and wrist > 0)
    if len(images) != row["n_images"]:
        counts["wrong_image_count"] += 1
    replies = [m["content"] for m in ms if m["role"] == "assistant"]
    counts["assistant_turns"] += len(replies)
    if row.get("n_assistant") != len(replies):
        counts["wrong_assistant_count"] += 1
    for idx, reply in enumerate(replies if is_episode else []):
        prose, sep, rest = reply.partition("```python\n")
        code, end, tail = rest.partition("\n```")
        if not sep or not end or tail.strip():
            counts["malformed_cell"] += 1
            continue
        tree = ast.parse(code)
        if idx == 0:
            counts[first_motion(code, tree, source)] += 1
        counts["assert_turns"] += int(any(isinstance(s, ast.Assert) for s in ast.walk(tree)))
        counts["within_tolerance_mentions"] += int("within tolerance" in prose.lower())
        counts["declarative_within_tolerance"] += int(
            "within tolerance" in prose.lower().replace(CONDITIONAL_TOLERANCE, "")
        )
        counts["scripted_lateral_claim"] += int(bool(LATERAL.search(prose)))
        counts["numeric_correction_by_cm"] += int(bool(NUMERIC_CORRECTION.search(prose)))
        for s in tree.body:
            if isinstance(s, ast.If) and "np.hypot(*err)" in ast.unparse(s.test):
                counts["error_if_else" if s.orelse else "missing_correction_else"] += 1
        for conditions in holding_calls(tree):
            if conditions:
                counts["conditional_holding_calls"] += 1
                if re.search(
                    r"^\s*w = getattr\(robot\.state\(\), ARM\)\.gripper_width_m$", code, re.M
                ) and any(test in {"w > 0.004", "w > 0.005"} for test in conditions):
                    counts["holding_with_live_gap_check"] += 1
                else:
                    counts["holding_without_live_gap"] += 1
            else:
                counts["unconditional_holding_calls"] += 1
    for key, value in counts.items():
        total[key] += value
        if value and key in PROHIBITED:
            failures.setdefault(key, [])
            if len(failures[key]) < 5:
                failures[key].append(row["id"])
    for key in ROW_COUNTS:
        total["rows_" + key] += int(counts[key] > 0)
    return images


PROHIBITED = {
    "backward_solved_probe",
    "assert_turns",
    "wrong_profile",
    "wrong_system_prompt",
    "holding_without_live_gap",
    "forbidden_seed",
    "visible_cap",
    "redacted_or_unseen",
    "literal_first_xyz",
    "unrecognized_first_motion",
    "missing_correction_else",
    "scripted_lateral_claim",
    "declarative_within_tolerance",
    "numeric_correction_by_cm",
    "unconditional_holding_calls",
    "old_astra_source",
    "malformed_cell",
    "wrong_image_count",
    "wrong_assistant_count",
}
ROW_COUNTS = PROHIBITED | {
    "error_if_else",
    "holding_with_live_gap_check",
    "within_tolerance_mentions",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    splits = {}
    hashes = {}
    failures = {}
    seen = {k: {"train": set(), "validation": set()} for k in ("id", "episode", "seed", "image")}
    for name in ("train", "validation"):
        hashes[name + ".jsonl.xz"] = hashlib.sha256(
            (args.directory / (name + ".jsonl.xz")).read_bytes()
        ).hexdigest()
        total = Counter()
        with lzma.open(args.directory / f"{name}.jsonl.xz", "rt") as f:
            for line in f:
                row = json.loads(line)
                if row["id"] in seen["id"][name]:
                    raise ValueError(f"Duplicate row {row['id']}")
                for k in ("id", "episode", "seed"):
                    seen[k][name].add(row[k])
                seen["image"][name].update(audit(row, total, failures))
        splits[name] = dict(sorted(total.items()))
    overlap = {k: len(v["train"] & v["validation"]) for k, v in seen.items()}
    report = {"sha256": hashes, "splits": splits, "overlap": overlap, "failures": failures}
    (args.directory / "content-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if failures or any(overlap.values()) or not all(s["rows"] for s in splits.values()):
        raise SystemExit("Failed content/split audit")


if __name__ == "__main__":
    main()
