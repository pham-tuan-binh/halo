"""Reconcile the teacher's loose settled-success numerator and the Stage 2 intake."""

import json
from collections import Counter, defaultdict

from intake import BASE, audit, checks_before_close, outcome, rows
from intake_recovery import max_approach_checks
from split import is_validation
from verify_provenance import trace_observations

GATES = [
    "wrong_claim",
    "no_stop",
    "runtime_token_limit",
    "unseen_image",
    "image_count_limit",
    "wrong_profile",
    "redacted",
    "reserved_seed",
    "six_checks",
    "give_up_or_other_outcome",
    "duplicate_held_trace",
    "content_findings",
    "not_strict",
    "displacement",
]


def main():
    data = BASE / "v7w2-inputs"
    out = BASE / "stage2b"
    out.mkdir(parents=True, exist_ok=True)
    natives = {
        r["id"]: r
        for r in rows(data / "v7w2-records.xz")
        if "wrist_not_lined_up" in (r.get("events") or [])
        and r["summary"].get("settled_success") is True
    }
    raw = {r["episode"]: r for r in rows(data / "v7w2-rows.xz") if r["episode"] in natives}
    tokens = {
        r["id"]: r["tokens"] for r in json.loads((data / "tokens.json").read_text())["per_row"]
    }
    stage2 = BASE / "stage2"
    s2 = json.loads((stage2 / "source-recovery.json").read_text())
    strict = {r["id"] for r in s2["source"]["strict_examples"]}
    excluded = set((data / "exclude-strict.txt").read_text().splitlines())
    updated_exclusions = out / "exclude-v7w2.txt"
    excluded_2b = set(updated_exclusions.read_text().splitlines())
    accepted = set()
    old = defaultdict(list)
    for split in ["train", "validation"]:
        for r in rows(BASE / "executed" / (split + ".jsonl.xz")):
            if r["row_kind"] == "episode" and r["episode"] in raw:
                old[r["episode"]].append(trace_observations(json.loads(r["messages"])))
        accepted.update(
            r["source_id"]
            for r in rows(stage2 / (split + ".jsonl.xz"))
            if r["mix_tag"] == "v7w2-scratch"
        )
    detail = []
    for name, n in natives.items():
        kind = outcome(n)
        result = {
            "episode": name,
            "task": n["task"],
            "family": n["family"],
            "seed": n["seed"],
            "outcome": kind,
            "split": "validation" if is_validation(n["seed"]) else "train",
        }
        if name not in raw:
            assert kind in ("no_stop", "wrong_claim")
            result.update(gates=[kind], new_gates=[kind])
            detail.append(result)
            continue
        r = raw[name]
        rid = r["id"]
        r.update(mix_tag="v7w2-scratch", tokens_exact=tokens[rid])
        findings = {}
        audit(r, Counter(), findings)
        recorded = trace_observations(json.loads(r["messages"]))
        tests = {
            "runtime_token_limit": tokens[rid] + 1 > 24_576,
            "unseen_image": bool(r["unseen_image_readings"]),
            "image_count_limit": r["n_images"] > 24,
            "redacted": bool(r["redacted"]),
            "wrong_profile": r["sdk_profile"] != "minimal_v2_unaided",
            "reserved_seed": not 0 <= r["seed"] < 10_000,
            "six_checks": checks_before_close(n) >= 6,
            "give_up_or_other_outcome": kind != "success",
            "duplicate_held_trace": any(
                all(a == b for a, b in zip(ref, recorded, strict=False)) for ref in old[name]
            ),
            "content_findings": bool(findings),
            "not_strict": rid not in strict,
            "displacement": rid in excluded,
        }
        gates = [k for k in GATES if tests.get(k)]
        new_checks = max_approach_checks(n, r)
        tests["six_checks"] = new_checks >= 6
        tests["displacement"] = rid in excluded_2b
        assert (not set(gates) - {"not_strict"}) == (rid in accepted), (rid, gates, findings)
        result.update(
            row=rid,
            runtime_tokens=tokens[rid] + 1,
            old_checks=checks_before_close(n),
            max_approach_checks=new_checks,
            gates=gates,
            new_gates=[k for k in GATES if tests.get(k)],
            content=list(findings),
        )
        detail.append(result)
    (out / "teacher-735-ids.jsonl").write_text("".join(json.dumps(r) + "\n" for r in detail))
    report = {}
    for f in ["all", *sorted({r["family"] for r in detail})]:
        group = [r for r in detail if f == "all" or r["family"] == f]
        rep = {
            "native": len(group),
            "exported": sum("row" in r for r in group),
            "unconditional": dict(Counter(k for r in group for k in r["gates"])),
        }
        for field in ("gates", "new_gates"):
            first = Counter(r[field][0] if r[field] else "kept" for r in group)
            remain = len(group)
            counts = {}
            for k in GATES:
                remain -= first[k]
                counts[k] = {"removed": first[k], "remaining": remain}
            rep[field] = counts
            rep[field + "_kept_by_split"] = Counter(r["split"] for r in group if not r[field])
        report[f] = rep
    (out / "teacher-735-funnel.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["all"]), flush=True)


if __name__ == "__main__":
    main()
