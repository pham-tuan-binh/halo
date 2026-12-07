"""Compare delivered turns to their original SFT transcripts, before any Astra builder edit."""

import argparse
import ast
import hashlib
import json
import lzma
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

BASE = Path("runs/frontier-astra/v6c")
WRIST_STAGES = {tag + "-scratch": tag for tag in ("v7w", "v7w2")}
WRIST_ROWS = {
    tag: BASE / (stage + "-inputs") / (stage + "-rows.xz") for tag, stage in WRIST_STAGES.items()
}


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
    return stage, row.get("source_id", row["id"]) if stage in WRIST_STAGES else row["id"]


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


def check_wrist_images(original, delivered, episode, tag):
    root = (
        PurePosixPath("/home/gcpuser/abc-runs")
        / ("teacher-" + WRIST_STAGES[tag])
        / "scratch/sft/images"
    )
    if isinstance(original["content"], str):
        return 0
    n = 0
    for a, b in zip(original["content"], delivered["content"], strict=True):
        if a["type"] != "image":
            continue
        relative = PurePosixPath(a["image"]).relative_to(root)
        if (
            len(relative.parts) != 3
            or relative.parts[:2] != (episode, "images")
            or relative.suffix != ".png"
            or b["image"] != f"/MIX/images/{tag}/{relative}"
        ):
            raise ValueError(f"Invalid {tag} source image mapping {a} -> {b}")
        n += 1
    return n


def trace_observations(ms):
    """Extract recorded post-cell robot-state text; camera root or policy prose cannot affect it."""
    states = []
    for turn in ms[3::2]:
        text = "\n".join(p["text"] for p in turn["content"] if p["type"] == "text")
        _, sep, tail = text.partition("# Robot state\n")
        if not sep:
            raise ValueError("Source cell lacks recorded robot state")
        states.append(tail.partition("\n\n")[0])
    return states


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
    if stage in WRIST_STAGES:
        if delivered.get("source_episode", delivered["episode"]) != original["episode"]:
            raise ValueError(f"Wrong {stage} source episode for {delivered['id']}")
        for field in ("row_kind", "task", "seed", "family", "rung", "sdk_profile"):
            if delivered[field] != original[field]:
                raise ValueError(f"Changed source {field} for {delivered['id']}")
    old = json.loads(original["messages"])
    new = json.loads(delivered["messages"])
    counts = Counter(rows=1)
    if stage in WRIST_STAGES and len(new) != len(old):
        raise ValueError(f"Incomplete {stage} transcript: {delivered['id']}")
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
            if stage in WRIST_STAGES:
                counts["source_image_paths_exactly_mapped"] += check_wrist_images(
                    a, b, original["episode"], stage
                )
            counts["matched_" + a["role"] + "_inputs"] += 1
            continue
        if stage in WRIST_STAGES and a != b:
            raise ValueError(f"Changed original {stage} assistant reply at {delivered['id']}/{i}")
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


def audit(out, strict, native_workers=0):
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
    inputs += [(path, tag) for tag, path in WRIST_ROWS.items()]
    wrist_episodes = {
        r.get("source_episode", r["episode"])
        for (tag, _), (_, r) in dest.items()
        if tag in WRIST_STAGES
    }
    native_rows = [
        (split, r)
        for (tag, _), (split, r) in dest.items()
        if tag in WRIST_STAGES and native_workers
    ]
    held_observations = defaultdict(list)
    wrist_tags = {tag for tag, _ in dest if tag in WRIST_STAGES}
    held_prefix_sha = {}
    if out.name in {"stage1", "stage2", "stage2b"}:
        for file in sums:
            base = BASE / "executed" / file
            held_prefix_sha[file] = digest(base)
            with base.open("rb") as original, (out / file).open("rb") as candidate:
                for chunk in iter(lambda: original.read(1 << 20), b""):
                    if candidate.read(len(chunk)) != chunk:
                        raise ValueError(f"Missing byte-identical executed-base prefix: {file}")
    if out.name == "stage2":
        manifest = json.loads((out / "build.json").read_text())
        if not manifest["provisional"]:
            excluded = BASE / "v7w2-inputs/exclude-strict.txt"
            if digest(excluded) != manifest["sources"][excluded.name]:
                raise ValueError("Strict-displacement exclusions changed since intake")
            exclude_ids = {s.strip() for s in excluded.read_text().splitlines() if s.strip()}
            if retained := {i for t, i in dest if t == "v7w2-scratch"} & exclude_ids:
                raise ValueError(f"Excluded wrist row retained: {min(retained)}")
    if out.name == "stage2b":
        manifest = json.loads((out / "build.json").read_text())
        for relative, expected_sha in manifest["sources"].items():
            if digest(BASE / relative) != expected_sha:
                raise ValueError(f"Stage 2b source changed after selection: {relative}")
        approved = set((out / "approved-v7w.txt").read_text().splitlines())
        excluded = {
            tag: set((out / ("exclude-" + stage + ".txt")).read_text().splitlines())
            for tag, stage in WRIST_STAGES.items()
        }
        pairs = set()
        for (tag, rid), (split, r) in dest.items():
            if tag not in WRIST_STAGES:
                continue
            pair = r["task"], r["seed"]
            if (
                pair in pairs
                or rid in excluded[tag]
                or (tag == "v7w-scratch" and rid not in approved)
            ):
                raise ValueError(f"Duplicate scene or excluded wrist source {r['id']} in {split}")
            pairs.add(pair)
    wrist_input_sha = {tag: digest(WRIST_ROWS[tag]) for tag in wrist_tags}
    expected = {"stage1": "v7w-scratch", "stage2": "v7w2-scratch"}.get(out.name)
    if expected and wrist_tags != {expected}:
        raise ValueError(f"Expected only {expected} additions, found {wrist_tags}")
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
                counts = by_split[split][row["mix_tag"]]
                count_row(original, row, counts, strict_goals=strict)
                if (
                    original.get("row_kind") != "episode"
                    or original["episode"] not in wrist_episodes
                ):
                    continue
                if tag not in WRIST_STAGES:
                    held_observations[original["episode"]].append(
                        trace_observations(json.loads(original["messages"]))
                    )
                    continue
                prior = held_observations.get(original["episode"], [])
                if prior:
                    states = trace_observations(json.loads(row["messages"]))
                    for previous in prior:
                        if not any(a != b for a, b in zip(previous, states, strict=False)):
                            raise ValueError(
                                f"No distinct recorded post-cell state in overlapping {tag} source: {row['id']}"
                            )
                    counts["source_episode_collisions_with_distinct_recorded_state"] += 1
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
    if native_workers:
        if not native_rows:
            raise ValueError("Native wrist audit requested for a build without wrist additions")
        from native_provenance import audit_native  # noqa: PLC0415

        report["native_wrist"] = audit_native(out, native_rows, native_workers, pieces)
    if held_prefix_sha:
        report["byte_identical_executed_base_prefix_sha256"] = held_prefix_sha
    for tag, sha in wrist_input_sha.items():
        if digest(WRIST_ROWS[tag]) != sha:
            raise ValueError(f"{tag} source changed during audit")
        report[WRIST_STAGES[tag] + "_source_sha256"] = sha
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
    p.add_argument(
        "--native-workers",
        type=int,
        default=0,
        help="Also stream native wrist episode records using this many local workers",
    )
    args = p.parse_args()
    audit(args.directory, args.require_source_code, args.native_workers)
