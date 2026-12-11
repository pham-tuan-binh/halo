"""Step 8, cut into training examples: rows from the kept episodes, perception questions, the seed split.

``make_rows`` renders each kept episode as one row under the training contract (every image kept, no turn count),
counts its exact Gemma tokens, and drops rows over the token limit or with a reading of an image past the
contract's image cap. ``make_perception`` asks single-image questions about this run's own frames, labelled from
the simulator. ``split_by_seed`` sends every row of a validation seed to validation.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def contract_env(cfg: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """The environment settings and turn cap rows are rendered with (the training contract's)."""
    c = yaml.safe_load((ROOT / cfg["contract"]).read_text())
    kwargs = dict(c["environment_kwargs"])
    kwargs.pop("max_length_cutoff_recoveries", None)
    return kwargs, int(c["max_turns"])


def count_tokens(cfg: dict[str, Any], rows_file: Path, out_file: Path) -> dict[str, int]:
    """Exact Gemma tokens per row id (``dataset/scripts/count_tokens.py``: template + image processor)."""
    t = cfg["tokens"]
    cmd = [
        sys.executable,
        str(ROOT / "dataset/scripts/count_tokens.py"),
        "--rows",
        str(rows_file),
        "--out",
        str(out_file),
        "--model",
        t["model"],
        "--revision",
        t["revision"],
        "--template",
        str(ROOT / t["template"]),
        "--image-size",
        t["image_size"],
        "--per-row",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return {r["id"]: r["tokens"] for r in json.loads(out_file.read_text())["per_row"]}


def make_rows(
    run_dirs: list[Path], rows_dir: Path, cfg: dict[str, Any], workers: int
) -> tuple[list[dict], dict[str, int]]:
    """One row per episode folder (a whole episode, or a prefix cut from one) that fits the token limit and
    the image cap, and what was dropped."""
    from abc_rl.adapters.sft_abc_code import write_rows

    kwargs, max_turns = contract_env(cfg)
    write_rows(
        run_dirs,
        rows_dir,
        environment_kwargs=kwargs,
        max_turns=max_turns,
        history_redaction=0.0,
        workers=workers,
        full_episode=True,
        require_seen_images=False,
    )
    tokens = count_tokens(cfg, rows_dir / "train.jsonl", rows_dir / "tokens.json")
    rows, dropped = [], {"over max tokens": 0, "reading of an image past the image cap": 0}
    for line in (rows_dir / "train.jsonl").open():
        row = json.loads(line)
        row["tokens_exact"] = tokens[row["id"]]
        if row["tokens_exact"] > int(cfg["selection"]["max_tokens"]):
            dropped["over max tokens"] += 1
        elif row.get("unseen_image_readings"):
            dropped["reading of an image past the image cap"] += 1
        else:
            rows.append(row)
    return rows, dropped


def make_perception(
    episodes: list[str], n_rows: int, cfg: dict[str, Any], out: Path, workers: int
) -> list[dict]:
    """``n_rows`` single-image questions drawn from the frames of ``episodes`` (true labels)."""
    from abc_rl.adapters.sft_perception import write_perception

    if n_rows <= 0:
        return []
    p = cfg["perception"]
    kwargs, max_turns = contract_env(cfg)
    pdir = out / "perception"
    write_perception(
        [out / "episodes" / e for e in episodes],
        pdir,
        environment_kwargs=kwargs,
        max_turns=max_turns,
        per_turn=int(p["per_turn"]),
        seed=int(cfg["generator_seed"]),
        kinds=p["kinds"],
        workers=workers,
    )
    rows = [json.loads(line) for line in (pdir / "perception.jsonl").open()]
    random.Random(int(cfg["generator_seed"])).shuffle(rows)
    rows = rows[:n_rows]
    picked = pdir / "picked.jsonl"
    picked.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tokens = count_tokens(cfg, picked, pdir / "tokens.json")
    for r in rows:
        r["tokens_exact"] = tokens[r["id"]]
    return rows


def split_by_seed(rows: list[dict], cfg: dict[str, Any], data: Path) -> dict[str, int]:
    """Write ``train.jsonl`` / ``validation.jsonl``: a row goes where its episode's seed belongs."""
    every = int(cfg["seeds"]["validation_every"])
    data.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "validation": 0}
    with (data / "train.jsonl").open("w") as tr, (data / "validation.jsonl").open("w") as va:
        for r in rows:
            split = "validation" if int(r["seed"]) % every == 0 else "train"
            (va if split == "validation" else tr).write(json.dumps({**r, "split": split}) + "\n")
            counts[split] += 1
    return counts
