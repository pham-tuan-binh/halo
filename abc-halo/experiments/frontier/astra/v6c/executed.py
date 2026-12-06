"""Build the E base using only recorded programs; prefer whole safe source trajectories."""

import ast
import hashlib
import json
import lzma
from collections import Counter, defaultdict
from pathlib import Path

from build import BASE, CounterGemma, code, image_parts
from revise import OUT as REVISED
from revise import rows
from split import is_validation
from verify_content import holding_calls

OUT = BASE / "executed"


def lookup():
    sources = {}
    for tag, path in [
        (None, BASE / "source.jsonl"),
        ("v7-scratch", BASE / "fixed/v7-scratch.jsonl.xz"),
        ("v7-student", REVISED / "v7-student.jsonl.xz"),
        ("v7-bottle", REVISED / "v7-bottle.jsonl.xz"),
    ]:
        for r in rows(path):
            if r["row_kind"] == "episode" and r["sdk_profile"] == "minimal_v2_unaided":
                sources[tag or r["mix_tag"], r["id"]] = r["messages"]
    return sources


def unsafe(source):
    if "done('Placed" in source and "released and clear" in source:
        return "immediate unobserved placement claim"
    for conditions in holding_calls(ast.parse(source)):
        if not (
            "gripper_width_m" in source and any(t in {"w > 0.004", "w > 0.005"} for t in conditions)
        ):
            return "holding claim without live grip test"
    return None


def run():
    src = lookup()
    tok = CounterGemma()
    OUT.mkdir(exist_ok=True, parents=True)
    account = defaultdict(Counter)
    sha = {}
    for split in ["train", "validation"]:
        qa = []
        n_actions = 0
        with lzma.open(OUT / (split + ".tmp"), "wt", preset=2) as out:
            for row in rows(REVISED / (split + ".jsonl.xz")):
                if row["row_kind"] == "perception":
                    qa.append(row)
                    continue
                tag = row["mix_tag"]
                stats = account[split + "/" + tag]
                old = json.loads(src[tag, row["id"]])
                ms = json.loads(row["messages"])
                if tag == "v6-goal":
                    # Reinsert the complete original stage below.
                    continue
                changed = False
                for i in range(2, len(ms), 2):
                    original = code(old[i])
                    if original == code(ms[i]):
                        continue
                    reason = unsafe(original)
                    if reason:
                        stats["prefix: " + reason] += 1
                        ms = ms[: i - 1]
                        row["trajectory_complete"] = False
                        changed = True
                        break
                    # A sound source program takes precedence over any rewritten program.
                    ms[i] = old[i]
                    stats["restored sound source cells"] += 1
                    changed = True
                if changed:
                    assert len(ms) >= 3
                    assert all(
                        code(m) == code(old[i])
                        for i, m in enumerate(ms)
                        if m["role"] == "assistant"
                    )
                    row["source_turn"] = row["turn"]
                    row["n_assistant"] = row["turn"] = (len(ms) - 1) // 2
                    row["n_images"] = len(image_parts(ms))
                    row["messages"] = json.dumps(ms, ensure_ascii=False)
                    row["tokens_exact"] = tok.count(ms)
                    assert row["tokens_exact"] + 8 <= 24576
                stats["kept"] += 1
                n_actions += 1
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            for row in rows(BASE / "source.jsonl"):
                if row["mix_tag"] != "v6-goal" or is_validation(row["seed"]) != (
                    split == "validation"
                ):
                    continue
                assert row["sdk_profile"] == "minimal_v2_unaided"
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_actions += 1
                account[split + "/v6-goal"]["kept whole from source"] += 1
            keep = round(n_actions * 0.35 / 0.65)
            if len(qa) < keep:
                existing = {r["id"] for r in qa}
                choices = [
                    r
                    for r in rows(Path("data/gemma-warm/train.jsonl"))
                    if r["row_kind"] == "perception"
                    and r["sdk_profile"] == "minimal_v2_unaided"
                    and not r.get("redacted")
                    and not r.get("unseen_image_readings")
                    and r["id"] not in existing
                    and not 10000 <= r["seed"] < 30000
                    and r["tokens_exact"] + 8 <= 24576
                    and is_validation(r["seed"]) == (split == "validation")
                ]
                choices.sort(key=lambda r: hashlib.sha256(r["id"].encode()).digest())
                for row in choices[: keep - len(qa)]:
                    ms = json.loads(row["messages"])
                    for part in image_parts(ms):
                        rel = Path(part["image"]).relative_to("abc-halo/data/gemma-warm/images")
                        part["image"] = str(Path("/MIX/images/gwarm") / rel)
                    row.update(
                        messages=json.dumps(ms, ensure_ascii=False),
                        mix_tag="gwarm",
                        mix_source="gemma-warm/additional-perception",
                    )
                    qa.append(row)
            assert len(qa) >= keep
            # Keep original v6c perception membership wherever possible; downsample
            # the extra warm questions by the same stable ranking as the previous build.
            qa.sort(
                key=lambda r: (
                    r["mix_source"] == "gemma-warm/additional-perception",
                    hashlib.sha256(r["id"].encode()).digest(),
                )
            )
            for row in qa[:keep]:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            account[split + "/gwarm"]["kept"] = min(keep, len(qa))
        dest = OUT / (split + ".jsonl.xz")
        (OUT / (split + ".tmp")).replace(dest)
        sha[dest.name] = hashlib.sha256(dest.read_bytes()).hexdigest()
    (OUT / "build.json").write_text(
        json.dumps({"changes": account, "sha256": sha}, indent=2) + "\n"
    )
    print(dict(sha), flush=True)


if __name__ == "__main__":
    run()
