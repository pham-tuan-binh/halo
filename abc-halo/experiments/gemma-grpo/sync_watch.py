#!/usr/bin/env python
"""Does the trainer's weight sync reach the rollout server? Poll the served model's prompt log-probs of one fixed text
(vLLM /v1/completions, prompt_logprobs) every few seconds while a run trains, one JSON line per answer; the weights
change exactly when the sum moves beyond the spread of repeated answers on unchanged weights.

    python sync_watch.py --url http://localhost:8000 --out <watch.jsonl> --until <file that appears when training ends>
    python sync_watch.py --report <watch.jsonl>

Standard library only, so it runs on the host beside the containers.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

TEXT = (
    "<|turn>user\nThe camera shows the left gripper above a red cube. Move the gripper 5 cm toward the cube.<turn|>\n"
    "<|turn>model\n```python\npose = robot.left.pose()\nrobot.left.move_to(pose.offset(dx=0.05))\n"
    "show(camera.front())\n```<turn|>\n"
)


def _post(url: str, body: dict) -> dict:
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def _served(url: str) -> str:
    with urllib.request.urlopen(f"{url}/v1/models", timeout=30) as response:
        return json.load(response)["data"][0]["id"]


def watch(url: str, out: Path, until: Path, every: float) -> None:
    model = _served(url)
    with out.open("a") as sink:
        while not until.exists():
            t = time.time()
            try:
                answer = _post(
                    f"{url}/v1/completions",
                    {
                        "model": model,
                        "prompt": TEXT,
                        "max_tokens": 1,
                        "prompt_logprobs": 0,
                        "temperature": 1.0,
                    },
                )
                lps = [
                    next(iter(d.values()))["logprob"]
                    for d in answer["choices"][0]["prompt_logprobs"]
                    if d
                ]
                sink.write(
                    json.dumps({"t": t, "tokens": len(lps), "sum": sum(lps), "lps": lps}) + "\n"
                )
            except Exception as error:  # a server pausing for a sync answers late or not at all
                sink.write(json.dumps({"t": t, "error": repr(error)[:200]}) + "\n")
            sink.flush()
            time.sleep(max(0.0, every - (time.time() - t)))


def report(path: Path) -> None:
    """Distinct served versions in time order: when each first answered, how often, and its max |Δ| per token from the
    first."""
    answers = [a for a in map(json.loads, path.read_text().splitlines()) if "lps" in a]
    versions: list[dict] = []
    for a in answers:
        if not versions or a["lps"] != versions[-1]["lps"]:
            versions.append({"first": a["t"], "lps": a["lps"], "answers": 0})
        versions[-1]["answers"] += 1
    base = versions[0]["lps"]
    for v in versions:
        gap = max(abs(x - y) for x, y in zip(v["lps"], base, strict=True))
        print(
            json.dumps(
                {
                    "first_utc": time.strftime("%H:%M:%S", time.gmtime(v["first"])),
                    "answers": v["answers"],
                    "sum": round(sum(v["lps"]), 4),
                    "max_abs_delta_vs_first": round(gap, 4),
                }
            )
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--out", type=Path)
    p.add_argument("--until", type=Path)
    p.add_argument("--every", type=float, default=10.0)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report:
        report(args.report)
    else:
        watch(args.url, args.out, args.until, args.every)


if __name__ == "__main__":
    main()
