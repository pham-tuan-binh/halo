"""selfwin stage 1a: the rollout scenes, a train-split draw from a new generator seed with every exclusion checked.

    python3 scenes.py --draw DRAW/train.jsonl --excl EXCL --judged JUDGED --out OUT [--seed 3141] [--name scenes] [--also F ...]

DRAW is ``make_dataset.py --splits train`` at the new generator seed (selfwin/draw.sh writes it). A scene is the
pair (task, seed) the env resets from. Dropped, each counted in ``OUT/exclusions.json``:
  - any scene of the fixed rows (generator seeds 1602, 1603, 1604: EXCL/fixed_*.jsonl);
  - any scene a judged-eval seed 1-3 draws (JUDGED/s<N>-{eval,heldout}/*.jsonl, the judged eval's own commands);
  - any held-out task (tier ``heldout``: sort_lego, dish_rack, spell agi/bair/xdof), a non-``mild`` perturbation,
    an aided profile, or an instruction naming a held-out object;
  - any scene the teacher played (EXCL/episodes.jsonl, the published set's source) or the RL run sampled from
    (EXCL/pool-c12.jsonl, long12's pool), so every scene is new to the model.
Writes ``OUT/scenes.jsonl`` (the kept rows, shuffled with random.Random(seed)) and ``OUT/exclusions.json``.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import random
from pathlib import Path

from abc_rl.tasks import tasks_in

HELDOUT_WORDS = ("lego", "dish rack", "rack")


def _rows(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def _scenes(rows: list[dict]) -> set[tuple[str, int]]:
    return {(r["task"], int(r["seed"])) for r in rows}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--draw", required=True, type=Path)
    p.add_argument("--excl", required=True, type=Path)
    p.add_argument("--judged", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--name", default="scenes", help="Output OUT/<name>.jsonl and OUT/<name>-exclusions.json.")
    p.add_argument("--seed", type=int, default=3141)
    p.add_argument("--also", nargs="*", default=[], type=Path, help="Earlier selfwin scene files (the pilot's): excluded too.")
    a = p.parse_args()

    heldout_tasks = {t.name for t in tasks_in("heldout")}
    sources = {
        "fixed rows (1602 / 1603 / 1604)": set().union(
            *(_scenes(_rows(a.excl / f"{n}.jsonl")) for n in ("fixed_eval", "fixed_rungs2", "fixed_full"))
        ),
        "judged-eval seeds 1-3 (fresh eval and held-out)": set().union(
            *(_scenes(_rows(f)) for f in sorted(glob.glob(str(a.judged / "s*-*" / "*.jsonl"))))
        ),
        "teacher episodes (published set's source)": _scenes(_rows(a.excl / "episodes.jsonl")),
        "RL long12 pool": _scenes(_rows(a.excl / "pool-c12.jsonl")),
        "earlier selfwin scenes": set().union(set(), *(_scenes(_rows(f)) for f in a.also)),
    }
    judged_files = sorted(glob.glob(str(a.judged / "s*-*" / "*.jsonl")))
    if len(judged_files) != 6:
        raise SystemExit(f"expected 6 judged item files (seeds 1-3 x eval/heldout), found {judged_files}")

    draw = _rows(a.draw)
    counts: dict[str, int] = collections.Counter()
    kept, seen = [], set()
    for r in draw:
        key = (r["task"], int(r["seed"]))
        why = None
        if r["task"].split(".")[0] in heldout_tasks or r["task"] in heldout_tasks or r.get("tier") != "core":
            why = "held-out task"
        elif r["perturbation"] != "mild":
            why = "perturbation not mild"
        elif r["sdk_profile"] != "minimal_v2_unaided":
            why = "aided profile"
        elif any(w in r["prompt"].lower() for w in HELDOUT_WORDS):
            why = "instruction names a held-out object"
        elif key in seen:
            why = "repeat scene"
        else:
            why = next((name for name, s in sources.items() if key in s), None)
        if why:
            counts[why] += 1
            continue
        seen.add(key)
        kept.append(r)
    random.Random(a.seed).shuffle(kept)

    # The check, asserted on what is written: no kept scene is in any excluded set.
    final = _scenes(kept)
    overlap = {name: len(final & s) for name, s in sources.items()}
    if any(overlap.values()):
        raise SystemExit(f"exclusion failed: {overlap}")

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / f"{a.name}.jsonl", "w") as f:
        for r in kept:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    report = {
        "draw": str(a.draw),
        "draw_sha256": hashlib.sha256(a.draw.read_bytes()).hexdigest(),
        "drawn": len(draw),
        "dropped": dict(counts),
        "kept": len(kept),
        "kept_sha256": hashlib.sha256((a.out / f"{a.name}.jsonl").read_bytes()).hexdigest(),
        "excluded_set_sizes": {name: len(s) for name, s in sources.items()},
        "overlap_after": overlap,
        "judged_item_files": {
            Path(f).parent.name: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in judged_files
        },
        "kept_by_rung": dict(collections.Counter(r["rung"] for r in kept)),
        "kept_by_family": dict(collections.Counter(r["family"] for r in kept)),
        "seed_range": [min(int(r["seed"]) for r in kept), max(int(r["seed"]) for r in kept)],
    }
    (a.out / f"{a.name}-exclusions.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
