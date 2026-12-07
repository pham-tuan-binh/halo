"""Intake rules for the mixed v7w2 / independently checked v7w recovery build."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from common import state, user_text
from recovery import DIRECT_CLOSE, OK_CELL, OK_MOTION
from split import is_validation
from verify_content import audit

SAME_XY_RISE = re.compile(r"\(p\[0\], p\[1\], \w+\)")


def approach_checks(native, row):
    messages = json.loads(row["messages"])
    arm = native["teacher"]["arm"]
    peak = current = 0
    pending_negative = False
    closed = repeated = False
    for i, phase in enumerate(native["phases"]):
        code = messages[2 * i + 2]["content"].partition("```python\n")[2]
        if closed and phase in {"check", "wrist_grasp"}:
            repeated = True
        if phase in {"grasp", "wrist_grasp"} and DIRECT_CLOSE.search(code):
            closed = True
            current = 0
            pending_negative = False
            continue
        if phase == "check":
            current += 1
            peak = max(current, peak)
        if phase == "wrist_grasp":
            pending_negative = True
        if pending_negative and phase in {"wrist_grasp", "wrist_fix"} and SAME_XY_RISE.search(code):
            after_i = 2 * i + 3
            if after_i >= len(messages):
                continue
            before = state(user_text(messages[2 * i + 1]), arm)
            feedback = user_text(messages[after_i])
            after = state(feedback, arm)
            if (
                before
                and after
                and OK_CELL.search(feedback)
                and OK_MOTION.search(feedback)
                and after[0][2] > before[0][2]
            ):
                current = 0
                pending_negative = False
    return peak, repeated


def max_approach_checks(native, row):
    return approach_checks(native, row)[0]


def intake_stage2b(provisional):
    from intake import (  # noqa: PLC0415
        BASE,
        HELD,
        digest,
        normalize_images,
        outcome,
        rows,
        write_mixed_splits,
    )
    from recovery import audit_episode, records  # noqa: PLC0415
    from verify_provenance import trace_observations  # noqa: PLC0415

    out = BASE / "stage2b"
    out.mkdir(exist_ok=True)
    sources = ("v7w2", "v7w")
    held_counts = {s: Counter() for s in HELD}
    held_ids = set()
    held_pairs = set()
    held_recovery_pairs = set()
    motions = defaultdict(list)
    candidates = []
    log = {s: Counter() for s in sources}
    sources_sha = {}
    for stage in sources:
        directory = BASE / (stage + "-inputs")
        src = directory / (stage + "-rows.xz")
        rec = directory / (stage + "-records.xz")
        tok = directory / "tokens.json"
        for p in (src, rec, tok):
            sources_sha[str(p.relative_to(BASE))] = digest(p)
        records_for_source = {r["id"]: r for r in rows(rec)}
        tokens = {r["id"]: r["tokens"] for r in json.loads(tok.read_text())["per_row"]}
        tag = stage + "-scratch"
        stage_ids = []
        for r in rows(src):
            rid = r["id"]
            native = records_for_source[r["episode"]]
            assert (native["task"], native["seed"]) == (r["task"], r["seed"])
            if not 0 <= r["seed"] < 10000:
                raise ValueError(rid)
            kind = outcome(native)
            if stage == "v7w" and r["family"] not in {"spell", "relative", "clutter"}:
                log[stage]["outside earlier-source families"] += 1
                continue
            if (
                r["sdk_profile"] != "minimal_v2_unaided"
                or r.get("redacted")
                or r.get("unseen_image_readings")
            ):
                log[stage]["profile, redaction, or unseen image"] += 1
                continue
            if tokens[rid] + 1 > 24576:
                log[stage]["runtime token limit"] += 1
                continue
            if r["n_images"] > 24:
                log[stage]["runtime image limit"] += 1
                continue
            n_checks, repeated = approach_checks(native, r)
            if n_checks >= 6:
                log[stage]["six checks in one pickup approach"] += 1
                continue
            if (
                kind != "success"
                or native["summary"]["settled_success"] is not True
                or native["summary"]["terminal_reason"] != "agent_done"
            ):
                log[stage]["ineligible outcome: " + kind] += 1
                continue
            r.update(
                mix_tag=tag,
                mix_source="teacher-" + stage + "/scratch/sft-c3",
                source_id=rid,
                source_episode=r["episode"],
                tokens_exact=tokens[rid],
            )
            met = audit_episode(
                r,
                (native["phases"], native["teacher"]["arm"], native["summary"]["settled_success"]),
            )
            if met["wrist_preclose_observation_missing"]:
                log[stage]["pre-close wrist observation missing"] += 1
                continue
            negative_pass = bool(met["negative_wrist_native_pass"])
            if stage == "v7w" and not negative_pass:
                log[stage]["earlier source lacks negative-through-pass"] += 1
                continue
            bad = {}
            audit(r, Counter(), bad)
            if bad:
                for flag in bad:
                    log[stage]["content: " + flag] += 1
                    if negative_pass:
                        log[stage]["negative-pass content: " + flag] += 1
                continue
            if repeated:
                log[stage]["eligible source reapproached after first close"] += 1
            stage_ids.append(rid)
            candidates.append(
                (stage, kind, negative_pass, bool(met["strict_settled_pass_episodes"]), r)
            )
        if provisional:
            path = out / ("provisional-" + stage + ".txt")
            tmp = path.with_suffix(".tmp")
            tmp.write_text("".join(i + "\n" for i in sorted(stage_ids)))
            tmp.replace(path)
    eligible = Counter(
        (stage, "validation" if is_validation(r["seed"]) else "train", negative, strict, r["rung"])
        for stage, _, negative, strict, r in candidates
    )
    if provisional:
        snapshot = {
            "candidates": {"/".join(map(str, k)): v for k, v in sorted(eligible.items())},
            "dispositions": log,
        }
        (out / "provisional-counts.json").write_text(json.dumps(snapshot, indent=2) + "\n")
        print(snapshot)
        return

    def reviewed_ids(filename):
        p = out / filename
        sources_sha[str(p.relative_to(BASE))] = digest(p)
        return set(p.read_text().splitlines())

    rejected = {stage: reviewed_ids("exclude-" + stage + ".txt") for stage in sources}
    for stage in sources:
        measured_path = out / ("provisional-native-" + stage + ".json")
        observed_path = out / ("source-" + stage + ".json")
        for report in (measured_path, observed_path):
            sources_sha[str(report.relative_to(BASE))] = digest(report)
        measured = {r["id"]: r["reads"] for r in json.loads(measured_path.read_text())}
        expected = {
            r["id"]: set(r["fresh_turns"])
            for r in json.loads(observed_path.read_text())["source"]["negative_pass_examples"]
        }
        if set(rejected[stage]) != {
            rid for rid, checks in measured.items() if any(r["xyz_m"] > 0.01 for r in checks)
        }:
            raise ValueError(
                f"{stage} native exclusion list disagrees with measured XYZ displacements"
            )
        for origin, _, negative, _, r in candidates:
            if origin != stage or not negative:
                continue
            rid = r["source_id"]
            checked = {w["turn"] for w in measured.get(rid, [])}
            if not checked or checked != expected.get(rid):
                raise ValueError(f"Incomplete {stage} native post-negative target readings: {rid}")
    w1_approved = reviewed_ids("approved-v7w.txt")
    candidate_pairs = {(r["task"], r["seed"]) for _, _, _, _, r in candidates}
    metadata = records(Path("data/teacher-v6b/records"), BASE / "revised")
    for split, checksum in HELD.items():
        base = BASE / "executed" / (split + ".jsonl.xz")
        assert digest(base) == checksum
        for r in rows(base):
            held_ids.add(r["id"])
            held_counts[split][r["row_kind"]] += 1
            if r["row_kind"] != "episode":
                continue
            pair = r["task"], r["seed"]
            held_pairs.add(pair)
            if pair not in candidate_pairs:
                continue
            post = trace_observations(json.loads(r["messages"]))
            if post:
                motions[pair].append(post)
            info = metadata.get((r["mix_tag"], r["episode"]))
            if (
                info
                and info[2]
                and "wrist_grasp" in info[0]
                and audit_episode(r, info)["negative_wrist_native_pass"]
            ):
                held_recovery_pairs.add(pair)

    # Rank the completed negative-through-pass first, and prefer the revised source on ties.
    # The native-validated v7w source can supply a recovery where v7w2 has a non-recovery.
    candidates.sort(key=lambda entry: (not entry[2], entry[0] != "v7w2", entry[-1]["source_id"]))
    used_pairs = set()
    additions = defaultdict(list)
    details = {s: Counter() for s in HELD}
    admitted = []
    for stage, _, negative, strict, r in candidates:
        rid = r["source_id"]
        pair = r["task"], r["seed"]
        split = "validation" if is_validation(r["seed"]) else "train"
        if rid in rejected[stage]:
            log[stage]["native displacement over 1cm"] += 1
            continue
        if stage == "v7w" and rid not in w1_approved:
            log[stage]["earlier source wrist not independently approved"] += 1
            continue
        if pair in held_recovery_pairs:
            log[stage]["already a held settled wrist recovery for task/seed"] += 1
            continue
        post = trace_observations(json.loads(r["messages"]))
        if any(
            post and all(a == b for a, b in zip(post, previous, strict=False))
            for previous in motions[pair]
        ):
            log[stage]["same physical trajectory in held task/seed"] += 1
            continue
        if pair in used_pairs:
            log[stage]["duplicate added task/seed"] += 1
            continue
        used_pairs.add(pair)
        if pair in held_pairs:
            details[split]["added rows sharing a held non-recovery task/seed"] += 1
            details[split]["added negative-pass rows sharing a held non-recovery task/seed"] += int(
                negative
            )
        tag = stage + "-scratch"
        normalize_images(
            r, tag, Path("/home/gcpuser/abc-runs") / ("teacher-" + stage) / "scratch/sft/images"
        )
        r["id"] = tag + "/" + rid
        r["episode"] = tag + "/" + r["source_episode"]
        additions[split].append(r)
        log[stage]["kept"] += 1
        details[split][stage + " negative-pass"] += int(negative)
        details[split][stage + " strict"] += int(strict)
        details[split]["full negative-pass"] += int(negative and r["rung"] == "full")
        details[split]["full strict"] += int(strict and r["rung"] == "full")
        admitted.append(
            {
                "source": stage,
                "source_id": rid,
                "id": r["id"],
                "task": pair[0],
                "seed": pair[1],
                "split": split,
                "negative_pass": negative,
                "strict": strict,
                "rung": r["rung"],
            }
        )
    by_split, hashes = write_mixed_splits(out, additions, held_counts, held_ids)
    for name, checksum in sources_sha.items():
        if digest(BASE / name) != checksum:
            raise ValueError(f"Input changed during Stage 2b selection: {name}")
    result = {
        "base": HELD,
        "sha256": hashes,
        "sources": sources_sha,
        "dispositions": log,
        "splits": by_split,
        "recovery_and_overlap": details,
        "approach_check_rule": "Count only pickup check phases. Start a fresh count at an actual wrist/direct close or a negative wrist reporting a same-XY rise with successful motion and an observed rise. Continue through subsequent attempts. Reject six checks in one approach.",
    }
    (out / "selected-native.jsonl").write_text("".join(json.dumps(x) + "\n" for x in admitted))
    (out / "build.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
