#!/usr/bin/env python
"""Write the config a pilot run trains from: the generated rows, the step size in groups, the rollout servers.

    python train_config.py SRC DST --rows <train.jsonl> [--trainers N] [--servers M] [--groups G]

Halo reads list fields (``dataset``, ``rollout_server_configs``) only from the YAML, so train/rl.sh trains from a copy.
``--groups G`` sets the optimizer step to G groups of ``num_generations``: ``gradient_accumulation_steps`` is per
rank, so it becomes G x num_generations / N and must divide whole. With M > 1 servers on ports 8000.. the copy lists
them with weight-sync group ports 51216.. . Comments and every other key stay as they are. Standard library only.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--rows", required=True)
    p.add_argument("--trainers", type=int, default=1)
    p.add_argument("--servers", type=int, default=1)
    p.add_argument("--groups", type=int, default=None)
    args = p.parse_args()
    text = args.src.read_text()
    text, n = re.subn(r"^dataset:\n(- .*\n)+", f"dataset:\n- {args.rows}\n", text, flags=re.M)
    if n != 1:
        raise SystemExit(f"{args.src} has no top-level dataset list")
    gen = int(re.search(r"^num_generations: (\d+)", text, flags=re.M).group(1))
    if args.groups:
        episodes = args.groups * gen
        if episodes % args.trainers or (episodes // args.trainers) % gen:
            raise SystemExit(f"{args.groups} groups of {gen} do not split whole over {args.trainers} ranks")
        text, n = re.subn(
            r"^gradient_accumulation_steps: \d+.*$",
            f"gradient_accumulation_steps: {episodes // args.trainers}  # {args.groups} groups x {gen} over "
            f"{args.trainers} rank(s)",
            text,
            flags=re.M,
        )
        if n != 1:
            raise SystemExit(f"{args.src} has no gradient_accumulation_steps")
    if args.servers > 1:
        if re.search(r"^rollout_server_configs:", text, flags=re.M):
            raise SystemExit(f"{args.src} already lists rollout_server_configs")
        text += "rollout_server_configs:\n" + "".join(
            f'- {{url: "http://localhost:{8000 + i}", group_port: {51216 + i}}}\n' for i in range(args.servers)
        )
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    args.dst.write_text(text)
    print(f"config {args.dst} rows={args.rows} trainers={args.trainers} servers={args.servers} groups={args.groups}")


if __name__ == "__main__":
    main()
