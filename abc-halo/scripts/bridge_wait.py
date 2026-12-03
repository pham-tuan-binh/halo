#!/usr/bin/env python3
"""Block until the VLM file bridge has a pending request, then print its directory.

Usage: python infra/bridge_wait.py <bridge_dir> [--timeout-s 1800] [--poll-s 0.5]

Prints the oldest pending ``req_NNNN`` directory (no ``response.md``, no
``ABANDONED``) and exits 0, prints ``DONE`` and exits 0 when the DONE file
exists and nothing is pending, or prints ``TIMEOUT`` and exits 2. Stdlib only.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path


def pending_requests(bridge_dir: Path) -> list[Path]:
    """Request directories still waiting for a response, oldest first."""
    requests = [p for p in bridge_dir.glob("req_*") if p.is_dir() and p.name[4:].isdigit()]
    return sorted(
        (
            p
            for p in requests
            if not (p / "response.md").exists() and not (p / "ABANDONED").exists()
        ),
        key=lambda p: int(p.name[4:]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bridge_dir", type=Path)
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    parser.add_argument("--poll-s", type=float, default=0.5)
    args = parser.parse_args()
    deadline_s = time.monotonic() + args.timeout_s
    while True:
        pending = pending_requests(args.bridge_dir)
        if pending:
            print(pending[0].resolve())
            return 0
        if (args.bridge_dir / "DONE").exists():
            print("DONE")
            return 0
        if time.monotonic() > deadline_s:
            print("TIMEOUT")
            return 2
        time.sleep(args.poll_s)


if __name__ == "__main__":
    raise SystemExit(main())
