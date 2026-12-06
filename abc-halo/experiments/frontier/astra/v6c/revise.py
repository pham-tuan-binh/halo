"""Merge the reviewed rows, preferring successfully verified wrist episodes from the same reset."""

import hashlib
import json
import lzma
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from build import BASE, CAP, CounterGemma, guard_carry_stops, image_parts, probe_first
from restore_starts import prepare as prepare_start
from restore_traj import detect_backward_probe
from restore_traj import prepare as prepare_traj
from split import is_validation

OUT = BASE / "revised"


def rows(path):
    with lzma.open(path, "rt") if path.suffix == ".xz" else path.open() as handle:
        yield from map(json.loads, handle)


def reviewed_sources():
    for split in ("train", "validation"):
        for row in rows(BASE / "fixed" / (split + ".jsonl.xz")):
            yield "fixed", row
    for stage in ("student", "bottle"):
        for row in rows(OUT / f"v7-{stage}.jsonl.xz"):
            row["mix_tag"] = "v7-" + stage
            yield "v7", row
    for row in rows(BASE / "source.jsonl"):
        yield "v6c", row


def key(row):
    return (row["row_kind"], row["episode"] if row["row_kind"] == "episode" else row["id"])


def main():
    tok = CounterGemma()
    account = defaultdict(Counter)
    tags = defaultdict(Counter)
    coverage = defaultdict(Counter)
    seen = {}
    ids = set()
    with ExitStack() as stack:
        output = {
            s: stack.enter_context(lzma.open(OUT / f"{s}.tmp", "wt", preset=2))
            for s in ("train", "validation")
        }
        for source, row in reviewed_sources():
            tag = row["mix_tag"]
            split = "validation" if is_validation(row["seed"]) else "train"
            log = account[f"{source}/{tag}/{split}"]
            previous = seen.get(key(row))
            if previous:
                log["already represented by " + previous] += 1
                continue
            if row["sdk_profile"] != "minimal_v2_unaided":
                log["aided"] += 1
                continue
            if row.get("unseen_image_readings") or row.get("redacted"):
                log["unseen or redacted"] += 1
                continue
            ms = json.loads(row["messages"])
            if row["row_kind"] == "episode" and detect_backward_probe(row, ms):
                log["probe XY back-solved from expert grasp"] += 1
                continue
            if source != "fixed":
                if tag in {"v7-student", "v7-bottle", "v6-student", "v6-bottle", "v6-goal"}:
                    ok, reason = prepare_start(row, ms)
                elif tag in {"v6-traj", "v6b-v5"}:
                    ok, reason = prepare_traj(row, ms)
                else:
                    ok, reason = probe_first(ms), "relative probe"
                if not ok:
                    log[reason] += 1
                    continue
                if row["rung"] == "carry_to" and guard_carry_stops(ms) is None:
                    log["ambiguous carry stop"] += 1
                    continue
                if source == "v7":
                    if not any("wrist" in part["image"] for part in image_parts(ms)):
                        log["no wrist observation"] += 1
                        continue
                    stage = tag.removeprefix("v7-")
                    for part in image_parts(ms):
                        rel = Path(part["image"]).relative_to(
                            f"/home/gcpuser/abc-runs/teacher-v7/{stage}/sft/images"
                        )
                        part["image"] = str(Path("/MIX/images") / tag / rel)
                    row["mix_source"] = "teacher-v7/" + stage + "/sft-c3"
                row["messages"] = json.dumps(ms, ensure_ascii=False)
                row["tokens_exact"] = tok.count(ms)
                if row["tokens_exact"] + 8 > CAP:
                    log["length"] += 1
                    continue
            assert not 10000 <= row["seed"] < 30000
            assert row["id"] not in ids, row["id"]
            ids.add(row["id"])
            seen[key(row)] = tag
            output[split].write(json.dumps(row, ensure_ascii=False) + "\n")
            log["included"] += 1
            tags[split][tag] += 1
            if row["row_kind"] == "episode" and row["rung"] == "full":
                coverage[split][
                    tag
                    + "/"
                    + row["task"]
                    + ("/prefix" if row.get("trajectory_complete") is False else "")
                ] += 1
        # Add distinct existing, grounded perception tasks so retaining more actions
        # does not silently change the requested action-to-perception ratio.
        pool = defaultdict(list)
        for row in rows(Path("data/gemma-warm/train.jsonl")):
            if (
                row["row_kind"] != "perception"
                or row["sdk_profile"] != "minimal_v2_unaided"
                or row.get("redacted")
                or row.get("unseen_image_readings")
                or row["id"] in ids
                or 10000 <= row["seed"] < 30000
                or row["tokens_exact"] + 8 > CAP
            ):
                continue
            split = "validation" if is_validation(row["seed"]) else "train"
            pool[split].append(row)
        for split, choices in pool.items():
            qa = tags[split]["gwarm"]
            need = round((sum(tags[split].values()) - qa) * 0.35 / 0.65) - qa
            for row in sorted(choices, key=lambda r: hashlib.sha256(r["id"].encode()).digest())[
                : max(0, need)
            ]:
                assert row["id"] not in ids
                ids.add(row["id"])
                ms = json.loads(row["messages"])
                for part in image_parts(ms):
                    rel = Path(part["image"]).relative_to("abc-halo/data/gemma-warm/images")
                    part["image"] = str(Path("/MIX/images/gwarm") / rel)
                row.update(
                    messages=json.dumps(ms, ensure_ascii=False),
                    mix_tag="gwarm",
                    mix_source="gemma-warm/additional-perception",
                )
                output[split].write(json.dumps(row, ensure_ascii=False) + "\n")
                tags[split]["gwarm"] += 1
                account[f"additional/gwarm/{split}"]["included"] += 1
    digest = {}
    for split in output:
        p = OUT / f"{split}.jsonl.xz"
        (OUT / f"{split}.tmp").replace(p)
        digest[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    report = {"account": account, "tags": tags, "full": coverage, "sha256": digest}
    (OUT / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
