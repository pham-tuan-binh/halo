#!/usr/bin/env python
"""Compare regenerated teacher episode records with published ones, id by id.

    python3 abc-halo/infra/sft/compare_records.py regenerated/episodes.jsonl published/episodes.jsonl

For every regenerated id: is its line byte-identical to the published one, and is it identical once the fields
that cannot repeat across runs are removed (wall-clock seconds, the host's run directory)? Prints the counts and
every other field that differs. Exit status 1 when any record differs beyond those fields. Standard library.
"""

from __future__ import annotations

import json
import sys

#: Fields that measure the host, not the episode.
_VOLATILE = {("wall_s",), ("summary", "wall_time_s"), ("summary", "run_dir")}


def _flatten(value, path=()):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _flatten(v, (*path, k))
    else:
        yield path, value


def main() -> None:
    new_path, old_path = sys.argv[1], sys.argv[2]
    old = {}
    for line in open(old_path):
        old[json.loads(line)["id"]] = line.rstrip("\n")
    n = same_bytes = same = 0
    diffs: dict[str, int] = {}
    for line in open(new_path):
        line = line.rstrip("\n")
        rec = json.loads(line)
        if rec["id"] not in old:
            print(f"missing from published: {rec['id']}")
            diffs["<id not published>"] = diffs.get("<id not published>", 0) + 1
            continue
        n += 1
        same_bytes += line == old[rec["id"]]
        a = dict(_flatten(rec))
        b = dict(_flatten(json.loads(old[rec["id"]])))
        keys = sorted(k for k in a.keys() | b.keys() if k not in _VOLATILE and a.get(k) != b.get(k))
        same += not keys
        for k in keys:
            diffs[".".join(k)] = diffs.get(".".join(k), 0) + 1
    print(
        json.dumps(
            {
                "compared": n,
                "byte_identical": same_bytes,
                "identical_but_wall_time_and_run_dir": same,
                "other_differing_fields": diffs,
            }
        )
    )
    sys.exit(1 if same < n or diffs else 0)


if __name__ == "__main__":
    main()
