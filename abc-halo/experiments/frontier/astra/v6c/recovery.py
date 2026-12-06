"""Count executed misses, current-view reacquisitions and evaluator-verified outcomes in order."""

import argparse
import hashlib
import json
import lzma
import re
from collections import Counter
from pathlib import Path

from common import state, user_text

GRASP = {"grasp_lift", "carry_to", "full"}
PICKUP = {"check", "low", "verify", "probe", "approach", "go", "probe1", "servo"}
DIRECT_CLOSE = re.compile(r"robot\.gripper\(\*\*\{(?:ARM|OTHER): 0(?:\.0)?\}\)")
FRESH = re.compile(r"(?m)^\w+ = \([\d., -]+\)  # (?:target in this view|read again)$")
MISS = re.compile(
    r"(?:fingers closed to|Gap) ([\d.]+) mm(?: means a miss|, so they hold nothing|: nothing between them)",
    re.I,
)
GAP_PRINT = re.compile(r"(?mi)^(?:finger gap(?: after lifting)?|receiver gap) \(mm\): ([\d.]+)$")


def records(root, v7):
    data = {}
    src = [
        (p.stem if p.stem.startswith("v6b-") else "v6-" + p.stem, p) for p in root.glob("*.jsonl")
    ]
    src += [(p.name.removesuffix("-records.xz"), p) for p in v7.glob("v7-*-records.xz")]
    for stage, path in src:
        with lzma.open(path, "rt") if path.suffix == ".xz" else path.open() as f:
            for line in f:
                r = json.loads(line)
                info = r.get("teacher") or {}
                data[stage, r["id"]] = (
                    r.get("phases", []),
                    info.get("arm"),
                    (r.get("summary") or {}).get("settled_success"),
                )
    return data


def current_observation(msg):
    parts = msg["content"]
    cams = {p["image"].rsplit("_", 1)[-1].split(".")[0] for p in parts if p["type"] == "image"}
    return user_text(msg), cams


def audit_episode(row, record):
    ms = json.loads(row["messages"])
    phases, arm, passed = record
    replies = [m["content"] for m in ms if m["role"] == "assistant"]
    obs = [current_observation(m) for m in ms if m["role"] == "user"]
    complete = row.get("trajectory_complete") is not False
    if not complete:
        # A retained prefix does not demonstrate outcomes in its excluded suffix.
        assert len(replies) <= len(phases), row["id"]
        phases = phases[: len(replies)]
        passed = False
    assert len(replies) == len(phases) == len(obs), (row["id"], len(replies), len(phases))
    assert isinstance(passed, bool), row["id"]
    grasp = row["rung"] in GRASP
    if not arm:
        am = re.search(r"\bARM(?:, OTHER)? = ['\"](left|right)", replies[0])
        arm = am[1] if am else None
    c = Counter(episodes=1, grasp_episodes=int(grasp), incomplete_prefixes=int(not complete))
    empty_after_lift = set()
    failed = set()
    negatives = set()
    target_reads = set()
    xy_actions = set()
    hand_z = []
    held = set()
    receiver_failures = set()
    for i, (reply, phase, (text, cams)) in enumerate(zip(replies, phases, obs, strict=True)):
        prose, _, code = reply.partition("```python")
        code = code.rsplit("```", 1)[0]
        hand = state(text, arm) if arm else None
        hand_z.append(hand[0][2] if hand else None)
        if phase == "wrist_grasp":
            assert "wrist" in cams, row["id"]
            c["wrist_preclose_turns"] += 1
            if DIRECT_CLOSE.search(code):
                c["wrist_preclose_positive"] += 1
            else:
                assert (
                    "closing now would miss" in prose
                    or "Not lined up: the wrist" in prose
                    or "Three times the wrist view" in reply
                ), (row["id"], reply)
                negatives.add(i)
                if "does not show" in prose and "at all" in prose:
                    c["negative_explicitly_absent"] += 1
                elif "not between the fingers" in prose:
                    c["negative_explicitly_offcentre"] += 1
                if i + 1 < len(obs):
                    assert re.search(r"\(p\[0\], p\[1\], \w+\)", code), row["id"]
                    c["negative_commanded_rise_at_same_xy"] += 1
        if i:
            lastcode = replies[i - 1].partition("```python")[2]
            previous_closed = bool(DIRECT_CLOSE.search(lastcode)) and (
                phase == "grasp"
                or "close enough\n" in text
                or re.search(r"(?m)^finger gap \(mm\):", text)
            )
            # State after a close-and-lift can show an empty grasp but cannot establish
            # whether the item was missed at contact or slipped during that same cell.
            measured = GAP_PRINT.search(text)
            if previous_closed and (
                (measured and float(measured[1]) <= 4) or (hand and hand[1] <= 4)
            ):
                failed.add(i)
            if re.search(
                r"(?m)^the (?:left|right) gripper missed; the (?:left|right) one still holds it$",
                text,
            ):
                receiver_failures.add(i)
            if MISS.search(prose):
                # A slip after a standalone lift is a later failure, not a failed close.
                if previous_closed:
                    failed.add(i)
                else:
                    empty_after_lift.add(i)
            if previous_closed and i not in failed:
                held.add(i)
        # Assignment must be to the pick target, never the destination or carried coordinate.
        fresh = (
            phase in PICKUP
            and "top" in cams
            and any(
                not line.startswith("goal_px =") and FRESH.fullmatch(line)
                for line in code.splitlines()
            )
        )
        if fresh:
            target_reads.add(i)
            if i + 1 < len(obs) and re.search(r"(?m)^motions \([1-9]\d*\):", obs[i + 1][0]):
                branch = (
                    "correcting"
                    if re.search(r"(?m)^correcting$", obs[i + 1][0])
                    else "close enough"
                )
                if re.search(r"(?m)^" + branch + "$", obs[i + 1][0]):
                    selected = (
                        code.split("else:", 1)[-1]
                        if branch == "correcting"
                        else code.split("else:", 1)[0]
                    )
                    if re.search(
                        r"(?:go|goto|move_to|step_to)\(\([^\n]+err\[0\][^\n]+err\[1\]", selected
                    ):
                        xy_actions.add(i)
    misses = failed | receiver_failures | negatives
    for label, indices in (
        ("empty_close", failed),
        ("negative_wrist", negatives),
        ("either_miss", misses),
        ("empty_after_lift", empty_after_lift),
        ("including_lift_slips", misses | empty_after_lift),
        ("receiver_miss", receiver_failures),
    ):
        c[label + "_turns"] = len(indices)
        c[label + "_episodes"] = int(bool(indices))
        c[label + "_native_pass"] = int(bool(indices) and passed)
        clear = False
        fresh_later = False
        adjusted = False
        for i in indices:
            stop = min((j for j in held if j > i), default=len(replies))
            after = {j for j in target_reads if i < j < stop}
            fresh_later |= bool(after)
            clear_reads = {
                j
                for j in after
                if hand_z[i] is not None and hand_z[j] is not None and hand_z[j] > hand_z[i]
            }
            clear |= bool(clear_reads)
            adjusted |= bool(clear_reads & xy_actions)
        c[label + "_then_fresh_pick_read"] = int(fresh_later)
        c[label + "_then_fresh_pick_read_and_pass"] = int(fresh_later and passed)
        c[label + "_then_raised_fresh_pick_read"] = int(clear)
        c[label + "_then_raised_fresh_pick_read_and_pass"] = int(clear and passed)
        c[label + "_then_raised_read_xy_adjustment"] = int(adjusted)
    if grasp:
        c["grasp_fresh_pick_read_after_turn2"] = int(any(i >= 2 for i in target_reads))
    c["wrist_preclose_episodes"] = int(c["wrist_preclose_turns"] > 0)
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--v6-records", type=Path, default=Path("data/teacher-v6b/records"))
    ap.add_argument("--v7-records", type=Path, default=Path("runs/frontier-astra/v6c/revised"))
    args = ap.parse_args()
    rec = records(args.v6_records, args.v7_records)
    report = {}
    for split in ("train", "validation"):
        path = args.directory / (split + ".jsonl.xz")
        with path.open("rb") as fh:
            sha = hashlib.file_digest(fh, "sha256").hexdigest()
        all_counts = Counter()
        by_tag = {}
        by_rung = {}
        examples = []
        with lzma.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["row_kind"] != "episode":
                    continue
                tag = r["mix_tag"]
                c = audit_episode(r, rec[tag, r["episode"]])
                all_counts.update(c)
                by_tag.setdefault(tag, Counter()).update(c)
                by_rung.setdefault(r["rung"], Counter()).update(c)
                if c["either_miss_then_raised_fresh_pick_read_and_pass"]:
                    examples.append(r["id"])
        report[split] = {
            "sha256": sha,
            "total": all_counts,
            "by_source": by_tag,
            "by_rung": by_rung,
            "success_examples": examples,
        }
        print(split, dict(all_counts), flush=True)
    (args.directory / "recovery.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
