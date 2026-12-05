"""Saved model episodes: the replies a served model wrote in an eval, replayable without a GPU.

An eval run (``baseline-sample/rollouts/rollouts.py``) leaves ``trajectories.jsonl`` (messages,
images trimmed), ``episodes.*.jsonl`` (task, seed, perturbation, profile, outcome) and the
``contract.yaml`` it ran under. ``build`` joins them into a small JSONL, one record per episode
with the model's replies and the contract text. Replaying a record re-executes every recorded
cell in the simulator under that contract, so the images, the video and the score come back
(``verify`` checks the score matches the recorded one).

    python -m abc_space.saved build --eval-dir <run>/eval/step726/main --label "arm (b) step 726" \\
        --out saved_episodes.jsonl --n 16
    python -m abc_space.saved verify saved_episodes.jsonl --limit 4
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def _assistant_texts(messages: list[dict[str, Any]]) -> list[str]:
    out = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        c = m.get("content")
        out.append(c if isinstance(c, str) else "".join(p.get("text", "") for p in c or []))
    return out


def build_records(eval_dir: Path, label: str, n: int, seed: int = 0) -> list[dict[str, Any]]:
    """Up to ``n`` episodes of an eval run, half successes and half failures where both exist,
    multi-turn episodes first."""
    contract = (eval_dir / "contract.yaml").read_text()
    meta: dict[tuple[str, int], dict[str, Any]] = {}
    for path in sorted(glob.glob(str(eval_dir / "episodes*.jsonl"))):
        with open(path) as fh:
            for line in fh:
                rec = json.loads(line)
                meta[(str(rec["group"]), int(rec["sample"]))] = rec
    records = []
    with open(eval_dir / "trajectories.jsonl") as fh:
        for line in fh:
            t = json.loads(line)
            if t.get("type") == "meta" or "messages" not in t:
                continue
            m = meta.get((str(t["group"]), int(t["sample"])))
            if m is None or m.get("invalid") or m.get("generation_error"):
                continue
            records.append(
                {
                    "id": f"{t['group']}-s{t['sample']}",
                    "label": label,
                    "task": m["task"],
                    "seed": int(m["seed"]),
                    "perturbation": m.get("perturbation") or "none",
                    "sdk_profile": m.get("sdk_profile"),
                    "recorded": {
                        "objective": m.get("objective"),
                        "success": m.get("success"),
                        "turns": m.get("turns"),
                        "terminal_reason": m.get("terminal_reason"),
                    },
                    "replies": _assistant_texts(t["messages"]),
                    "contract_yaml": contract,
                }
            )
    rng = random.Random(seed)
    rng.shuffle(records)
    records.sort(key=lambda r: -min(len(r["replies"]), 4))
    wins = [r for r in records if r["recorded"]["success"]]
    losses = [r for r in records if not r["recorded"]["success"]]
    picked = wins[: (n + 1) // 2] + losses[: n // 2]
    picked += [r for r in records if r not in picked][: n - len(picked)]
    return picked


def load_records(path: str | Path) -> list[dict[str, Any]]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def contract_file(record: dict[str, Any], directory: Path) -> Path:
    """The record's contract written where ``TrainingContract.load`` can read it."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "contract.yaml"
    path.write_text(record["contract_yaml"])
    return path


def replay(record: dict[str, Any], out_dir: Path) -> Iterator[dict[str, Any]]:
    """Stream the record's episode re-executed in the simulator (``live.stream_episode`` events)."""
    from .live import EpisodeRequest, RecordedController, stream_episode  # noqa: PLC0415

    req = EpisodeRequest(
        contract=str(contract_file(record, out_dir)),
        task=record["task"],
        seed=record["seed"],
        perturbation=record["perturbation"],
        sdk_profile=record.get("sdk_profile") or "minimal_v2_unaided",
    )
    yield from stream_episode(
        req, RecordedController("recorded", replies=record["replies"]), out_dir
    )


def _verify(path: str, limit: int) -> int:
    bad = 0
    for record in load_records(path)[:limit]:
        with tempfile.TemporaryDirectory() as tmp:
            final = next(e for e in replay(record, Path(tmp)) if e["kind"] in ("final", "error"))
        got = (final.get("outcome") or {}).get("improvement")
        want = record["recorded"]["objective"]
        same = final["kind"] == "final" and got is not None and abs(got - float(want)) < 1e-6
        bad += not same
        print(
            f"{record['id']}: recorded {want} replayed {got} turns {final.get('turns')} {'ok' if same else 'DIFFERS'}"
        )
    return 1 if bad else 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--eval-dir", type=Path, required=True)
    b.add_argument("--label", required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--n", type=int, default=16)
    v = sub.add_parser("verify")
    v.add_argument("path")
    v.add_argument("--limit", type=int, default=4)
    args = p.parse_args()
    if args.cmd == "build":
        recs = build_records(args.eval_dir, args.label, args.n)
        with open(args.out, "a") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        print(f"wrote {len(recs)} records to {args.out}")
    else:
        raise SystemExit(_verify(args.path, args.limit))


if __name__ == "__main__":
    main()
