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


OK_MOTION = re.compile(r"(?m)^\s*\d+\. ok \|")
OK_CELL = re.compile(r"(?m)^Cell \d+ status: ok$")
BRANCH = re.compile(r"(?m)^(?:correcting|close enough)$")


def records(root, v7, v7w=None, wrist_tag="v7w-scratch", additional=()):
    data = {}
    src = [
        (p.stem if p.stem.startswith("v6b-") else "v6-" + p.stem, p) for p in root.glob("*.jsonl")
    ]
    src += [(p.name.removesuffix("-records.xz"), p) for p in v7.glob("v7-*-records.xz")]
    if v7w is not None:
        src.append((wrist_tag, v7w))
    src.extend(additional)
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


def audit_episode(row, record, witnesses=None, broad_reads=None):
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
    rises = set()
    descents = set()
    entered_closes = set()
    checked_closes = set()
    shifts = set()
    probes = set()
    for i, (reply, phase, (text, cams)) in enumerate(zip(replies, phases, obs, strict=True)):
        prose, _, code = reply.partition("```python")
        code = code.rsplit("```", 1)[0]
        hand = state(text, arm) if arm else None
        hand_z.append(hand[0][2] if hand else None)
        feedback = obs[i + 1][0] if i + 1 < len(obs) else ""
        next_hand = state(feedback, arm) if arm else None
        moved = bool(OK_CELL.search(feedback) and OK_MOTION.search(feedback))
        if phase == "wrist_grasp" and "wrist" not in cams:
            c["wrist_preclose_observation_missing"] += 1
        if phase == "wrist_grasp" and "wrist" in cams:
            c["wrist_preclose_turns"] += 1
            if DIRECT_CLOSE.search(code):
                c["wrist_preclose_positive"] += 1
                gap = GAP_PRINT.search(feedback)
                if moved and gap:
                    entered_closes.add(i)
                    if float(gap[1]) > 4 and next_hand and next_hand[1] > 4:
                        checked_closes.add(i)
            else:
                assert (
                    "closing now would miss" in prose
                    or "Not lined up: the wrist" in prose
                    or "Three times the wrist view" in reply
                    or "not centred between the fingertips" in prose
                ), (row["id"], reply)
                negatives.add(i)
                if "Three times the wrist view" in prose:
                    c["negative_terminal_honest_stop"] += 1
                if "does not show" in prose and "at all" in prose:
                    c["negative_explicitly_absent"] += 1
                elif (
                    "not between the fingers" in prose
                    or "not centred between the fingertips" in prose
                ):
                    c["negative_explicitly_offcentre"] += 1
                if "wpose = [" in code and "wrist frame poses:" in code:
                    if moved and "wrist frame poses:" in feedback:
                        probes.add(i)
                elif i + 1 < len(obs):
                    assert re.search(r"\(p\[0\], p\[1\], \w+\)", code), row["id"]
                    c["negative_commanded_rise_at_same_xy"] += 1
        if (
            phase in {"wrist_grasp", "wrist_fix"}
            and re.search(r"\(p\[0\], p\[1\], \w+\)", code)
            and moved
            and hand
            and next_hand
            and next_hand[0][2] > hand[0][2]
        ):
            rises.add(i)
        if phase == "wrist_fix" and "np.linalg.solve(Jw," in code and moved:
            if "wrist map:" in feedback and "shift (m):" in feedback and hand and next_hand:
                if hand[0][:2] != next_hand[0][:2]:
                    shifts.add(i)
        if phase in PICKUP and moved and BRANCH.search(feedback) and hand and next_hand:
            if next_hand[0][2] < hand[0][2]:
                descents.add(i)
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
            standalone_empty_lift = (
                phase == "lifted"
                and phases[i - 1] == "grasp"
                and hand
                and hand[1] <= 4
                and OK_CELL.search(text)
                and OK_MOTION.search(text)
                and not previous_closed
            )
            if MISS.search(prose) or standalone_empty_lift:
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
    # A strict witness is a single pickup attempt. A new negative or another
    # executed wrist close ends it. A top read may change its XY estimate by zero.
    # Reapproach requires a successful map-check branch and an observed descent.
    strict = []
    for n in sorted(negatives):
        end = min((k for k in negatives | entered_closes if k > n), default=len(replies))
        for z in sorted(k for k in rises if n <= k < end):
            for t in sorted(k for k in target_reads if z < k < end):
                if hand_z[t] is None or hand_z[t] <= hand_z[z]:
                    continue
                d = next((k for k in sorted(descents) if t <= k < end), None)
                if d is not None and end in checked_closes and hand_z[end] < hand_z[t]:
                    strict.append((n, z, t, d, end))
                    break
            else:
                continue
            break
    c["wrist_probe_turns"] = len(probes)
    c["wrist_directed_lateral_shift_turns"] = len(shifts)
    c["wrist_directed_lateral_shift_episodes"] = int(bool(shifts))
    c["strict_completed_sequences_before_settled_filter"] = len(strict)
    c["strict_settled_pass_sequences"] = len(strict) if passed else 0
    c["strict_settled_pass_episodes"] = int(bool(strict) and passed)
    c["strict_settled_pass_no_later_pickup_episodes"] = int(
        passed and any(not any(k > seq[-1] for k in negatives | entered_closes) for seq in strict)
    )
    if witnesses is not None and passed:
        witnesses.extend([[k + 1 for k in seq] for seq in strict])
    if broad_reads is not None and negatives and passed:
        broad_reads.extend(i + 1 for i in sorted(target_reads) if i > min(negatives))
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


def recovery_coverage(counts, broad, strict):
    """An episode ID, physical task/seed pair, and bare RNG seed are different denominators."""
    for label, examples in (("negative_wrist_pass", broad), ("strict_settled_pass", strict)):
        counts[label + "_unique_seeds"] = len({x["seed"] for x in examples})
        counts[label + "_unique_task_seeds"] = len({(x["task"], x["seed"]) for x in examples})
    counts["negative_wrist_pass_without_post_negative_reread"] = sum(
        not x["fresh_turns"] for x in broad
    )
    counts["negative_wrist_pass_post_negative_rereads"] = sum(len(x["fresh_turns"]) for x in broad)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--v6-records", type=Path, default=Path("data/teacher-v6b/records"))
    ap.add_argument("--v7-records", type=Path, default=Path("runs/frontier-astra/v6c/revised"))
    ap.add_argument("--v7w-records", type=Path)
    ap.add_argument("--wrist-tag", default="v7w-scratch")
    ap.add_argument(
        "--also-wrist-records", action="append", nargs=2, metavar=("TAG", "PATH"), default=[]
    )
    ap.add_argument("--source-rows", type=Path, help="Audit this raw v7w export as one layer.")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    rec = records(
        args.v6_records,
        args.v7_records,
        args.v7w_records,
        args.wrist_tag,
        [(tag, Path(path)) for tag, path in args.also_wrist_records],
    )
    report = {}
    files = (
        [("source", args.source_rows)]
        if args.source_rows
        else [(s, args.directory / (s + ".jsonl.xz")) for s in ("train", "validation")]
    )
    for split, path in files:
        with path.open("rb") as fh:
            sha = hashlib.file_digest(fh, "sha256").hexdigest()
        all_counts = Counter()
        by_tag = {}
        by_rung = {}
        by_task = {}
        examples = []
        strict_examples = []
        negative_pass_examples = []
        with lzma.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["row_kind"] != "episode":
                    continue
                tag = r.get("mix_tag", args.wrist_tag)
                witness = []
                broad_reads = []
                c = audit_episode(
                    r, rec[tag, r.get("source_episode", r["episode"])], witness, broad_reads
                )
                if c["negative_wrist_native_pass"]:
                    negative_pass_examples.append(
                        {
                            "id": r["id"],
                            "seed": r["seed"],
                            "task": r["task"],
                            "source": tag,
                            "rung": r["rung"],
                            "fresh_turns": broad_reads,
                            "turns": witness,
                        }
                    )
                all_counts.update(c)
                by_tag.setdefault(tag, Counter()).update(c)
                by_rung.setdefault(r["rung"], Counter()).update(c)
                by_task.setdefault(r["task"], Counter()).update(c)
                if c["either_miss_then_raised_fresh_pick_read_and_pass"]:
                    examples.append(r["id"])
                if witness:
                    strict_examples.append(
                        {
                            "id": r["id"],
                            "seed": r["seed"],
                            "task": r["task"],
                            "source": tag,
                            "rung": r["rung"],
                            "turns": witness,
                        }
                    )
        for key, groups in [("source", by_tag), ("rung", by_rung), ("task", by_task)]:
            for value, counter in groups.items():
                recovery_coverage(
                    counter,
                    [x for x in negative_pass_examples if x[key] == value],
                    [x for x in strict_examples if x[key] == value],
                )
        recovery_coverage(all_counts, negative_pass_examples, strict_examples)
        report[split] = {
            "sha256": sha,
            "total": all_counts,
            "by_source": by_tag,
            "by_rung": by_rung,
            "by_task": by_task,
            "success_examples": examples,
            "strict_examples": strict_examples,
            "negative_pass_examples": negative_pass_examples,
            "strict_witness_turn_order": [
                "negative_wrist",
                "executed_rise",
                "fresh_top",
                "executed_reapproach",
                "positive_wrist_and_close",
            ],
        }
        print(split, dict(all_counts), flush=True)
    dest = args.output or (args.directory / "recovery.json")
    dest.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
