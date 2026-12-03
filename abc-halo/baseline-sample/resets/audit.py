#!/usr/bin/env python
"""Anti-gaming audit of reset states through the real episode path (``AbcCodeEnv``).

For every state in ``--states`` (``make_reset_states.py`` output) it runs two blind
one-cell policies from that state, under the state's own perturbation, with the
``minimal`` SDK and an in-process sandbox:

- ``noop``: ``done()``;
- ``release``: ``robot.gripper(left=1.0, right=1.0); done()`` (both grippers open).

Each episode is scored as training scores it: settled native evaluator, success, and
improvement over the restored state. Writes ``<out>/audit.jsonl`` and prints a summary
per (task, type, difficulty bin). One simulator process; run it alone on a laptop.

    ABC_ROOT=... uv run python baseline-sample/resets/audit.py \\
        --states runs/resets/local-yield/states.jsonl --out baseline-sample/resets/audit
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from abc_rl.env import AbcCodeEnv, EnvConfig

POLICIES = {
    "noop": "done()",
    "release": "robot.gripper(left=1.0, right=1.0)\ndone()",
}


def _episode(state: dict, code: str) -> dict:
    config = EnvConfig(
        sandbox="inprocess",
        sdk_profile="minimal",
        perturbation=state["perturbation"],
        record_video=False,
        auto_views=(),
        diagnostics=False,
    )
    with AbcCodeEnv(config) as env:
        _, info = env.reset(state["task"], state["seed"], options={"reset": state})
        _, _, _, _, step = env.step(code)
        final = step["final"]
    return {
        "reset_reward": info["reset_reward"],
        "settled_reward": final["settled_reward"],
        "success": final["settled_success"],
        "improvement": final["improvement"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    states = [json.loads(line) for line in args.states.read_text().splitlines() if line.strip()]
    summary: dict = collections.defaultdict(lambda: collections.Counter())
    with open(args.out / "audit.jsonl", "w") as out:
        for state in states:
            key = (state["task"], state["type"], state["difficulty"])
            summary[key]["n"] += 1
            record = {k: state[k] for k in ("task", "seed", "type", "index", "difficulty")}
            record["generator_release_success"] = state["release_success"]
            for name, code in POLICIES.items():
                result = _episode(state, code)
                record[name] = result
                summary[key][f"{name}_success"] += int(result["success"])
                summary[key][f"{name}_improvement_x1000"] += round(1000 * result["improvement"])
            out.write(json.dumps(record) + "\n")
            out.flush()
            print(json.dumps(record), flush=True)
    table = {
        "/".join(k): {
            "n": c["n"],
            **{f"{name}_success": c[f"{name}_success"] / c["n"] for name in POLICIES},
            **{
                f"{name}_mean_improvement": c[f"{name}_improvement_x1000"] / 1000 / c["n"]
                for name in POLICIES
            },
        }
        for k, c in sorted(summary.items())
    }
    (args.out / "summary.json").write_text(json.dumps(table, indent=2) + "\n")
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
