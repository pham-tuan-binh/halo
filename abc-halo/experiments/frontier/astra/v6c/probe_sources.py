"""Apply the backwards-probe detector to the original sources before any filtering."""

import json
from collections import Counter, defaultdict

from build import BASE
from restore_traj import detect_backward_probe
from revise import OUT, rows


def main():
    counts = defaultdict(Counter)
    stages = [(None, BASE / "source.jsonl"), ("v7-scratch", BASE / "fixed/v7-scratch.jsonl.xz")]
    stages.extend(("v7-" + stage, OUT / f"v7-{stage}.jsonl.xz") for stage in ("student", "bottle"))
    for stage, path in stages:
        for row in rows(path):
            if row["row_kind"] != "episode":
                continue
            group = counts[stage or row["mix_tag"]]
            group["episodes"] += 1
            if detect_backward_probe(row, json.loads(row["messages"])):
                group["matched"] += 1
                if row["sdk_profile"] == "minimal_v2_unaided":
                    group["unaided_matched"] += 1
                    group["unaided_full_handover_matched"] += int(row["task"] == "handover")
    (OUT / "probe-sources.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
