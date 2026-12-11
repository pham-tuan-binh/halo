"""selfwin stage 1b, per rollout chunk: every episode's outcome, and each settled success as a training row.

    python3 wins.py RESULTS_JSON OUT [--prefix ABS]

RESULTS_JSON is a judged-eval ``results.json`` (``--items`` run). Writes, under OUT:
  - ``episodes.jsonl``: one line per episode (scene, outcome, turns, cells, tokens; no messages);
  - ``rows.jsonl``: one row per successful episode in the published `sft` row format: ``messages`` a JSON string of
    the chat exactly as the env sent it (system and assistant text, user parts text / ``{"type": "image",
    "image": path}``), cut after the last assistant reply; the env's final result message is not part of a row;
  - ``images/<episode>/tNN_KKK.png``: the PNG bytes of each image part, unchanged from the episode's data URIs.
The filters (no bad cell, the median-turn cut, the scans) run over all chunks in ``rows.py``. Standard library only.
"""

from __future__ import annotations

import argparse
import ast
import base64
import json
from pathlib import Path

DATA_URL = "data:image/png;base64,"


def _info(sample: dict) -> dict:
    i = sample["trajectory"]["info"]
    return ast.literal_eval(i) if isinstance(i, str) else i


def _messages(raw: list[dict], images_dir: Path, rel: str) -> tuple[list[dict], int]:
    """The chat up to its last assistant reply, image data URIs written out as PNG files."""
    last = max(i for i, m in enumerate(raw) if m["role"] == "assistant")
    out, n_img, turn = [], 0, 0
    for m in raw[: last + 1]:
        c = m["content"]
        if m["role"] == "assistant":
            turn += 1
        if isinstance(c, str):
            if m["role"] == "user":
                c = [{"type": "text", "text": c}]
            out.append({"role": m["role"], "content": c})
            continue
        if m["role"] != "user":
            out.append({"role": m["role"], "content": "".join(p["text"] for p in c)})
            continue
        parts = []
        for p in c:
            if p["type"] == "text":
                parts.append({"type": "text", "text": p["text"]})
                continue
            url = p["image_url"]["url"]
            if not url.startswith(DATA_URL):
                raise ValueError(f"not a PNG data URI: {url[:40]!r}")
            n_img += 1
            name = f"t{turn + 1:02d}_{n_img:03d}.png"
            images_dir.mkdir(parents=True, exist_ok=True)
            (images_dir / name).write_bytes(base64.b64decode(url[len(DATA_URL):]))
            parts.append({"type": "image", "image": f"{rel}/{name}"})
        out.append({"role": "user", "content": parts})
    return out, n_img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--prefix", default=None, help="Absolute folder the image paths start with (default OUT).")
    a = p.parse_args()
    prefix = (a.prefix or str(a.out.resolve())).rstrip("/")
    a.out.mkdir(parents=True, exist_ok=True)
    n = wins = 0
    with open(a.out / "episodes.jsonl", "w") as ep, open(a.out / "rows.jsonl", "w") as rows:
        for entry in json.loads(a.results.read_text()):
            for s in entry["samples"]:
                n += 1
                info = _info(s)
                o = info.get("abc_outcome") or {}
                abc = info.get("abc") or {}
                sl = info.get("slices") or {}
                rm = o.get("rung_metrics") or {}
                pert = abc.get("perturbation")
                episode = f"selfwin-{abc.get('task')}-s{abc.get('seed')}"
                rec = {
                    "episode": episode,
                    "task": abc.get("task"),
                    "seed": abc.get("seed"),
                    "family": sl.get("family"),
                    "rung": sl.get("rung"),
                    "perturbation": pert.get("preset") if isinstance(pert, dict) else pert,
                    "sdk_profile": abc.get("sdk_profile"),
                    "success": bool(s.get("success")),
                    "reward": s.get("reward"),
                    "error": s.get("error"),
                    "end": o.get("terminal_reason"),
                    "ever_success": o.get("ever_success"),
                    "invalid_reason": o.get("invalid_reason"),
                    "cells": o.get("cells"),
                    "no_code_turns": o.get("no_code_turns"),
                    "physics_steps": o.get("physics_steps"),
                    "dist_m": (rm.get("tool_distance_m") or {}).get("any"),
                    "moved_m": rm.get("max_displacement_m"),
                    **{k: (s.get("stats") or {}).get(k) for k in ("generations", "completion_tokens", "length_capped", "empty_turns")},
                }
                ep.write(json.dumps(rec) + "\n")
                if not rec["success"] or rec["error"]:
                    continue
                messages, n_img = _messages(s["trajectory"]["messages"], a.out / "images" / episode, f"{prefix}/images/{episode}")
                n_asst = sum(m["role"] == "assistant" for m in messages)
                row = {
                    "messages": json.dumps(messages),
                    "id": episode,
                    "episode": episode,
                    "task": rec["task"],
                    "seed": rec["seed"],
                    "turn": n_asst,
                    "row_kind": "episode",
                    "family": rec["family"],
                    "rung": rec["rung"],
                    "perturbation": rec["perturbation"],
                    "sdk_profile": rec["sdk_profile"],
                    "origin": "selfwin",
                    "n_assistant": n_asst,
                    "n_images": n_img,
                }
                rows.write(json.dumps(row) + "\n")
                wins += 1
    print(json.dumps({"episodes": n, "wins": wins, "out": str(a.out)}))


if __name__ == "__main__":
    main()
