#!/usr/bin/env python
"""Run `one` (the one-teacher-version training set) against w1 (step 2678) and v6e (step 3462), paired on the fixed
eval rows, plus the wrist table and the general check.

    python3 abc-halo/experiments/one/analyze.py --one-step <N> [--json out.json] > results/analysis.md

Tables: ``../gemma-v6d/analyze.py``'s report (final pass and claim precision per suite and mode, the judged eval on the
cap-20 contract, settled pass / false claims / bare done('Holding …') / 20-turn loops per task, AssertionError turns),
``../gemma-v6e/analyze.py``'s wrist table (looks before closing, negative and positive calls and what follows a
negative, closes that come back empty after a positive call, what follows an empty close), and
``abc-halo/general_check`` (published template) for base, w1, v6e and one.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("v6e", _HERE.parent / "gemma-v6e" / "analyze.py")
v6e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v6e)
v6d, R, SUITES = v6e.v6d, v6e.R, v6e.SUITES
NAMES = ("w1", "v6e", "one")
PAIRS = (("one", "w1"), ("one", "v6e"))
GENERAL = R / "general-check"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--one-step", type=int, required=True)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    rr = v6d.runs(2673, 2675)
    for name, root, step in (("v6e", R / "gemma-v6e/abc-gv6e/eval", 3462), ("one", R / "one/abc-one/eval", a.one_step)):
        rr[name] = {"std": {s: root / f"step{step}" / s for s in SUITES},
                    "dep7": {s: root / f"step{step}-deploy7" / s for s in SUITES},
                    "dep20": {s: root / f"step{step}-deploy20" / s for s in SUITES}}
    judged = {"w1": R / "gemma-v6c/judged-cap20/judged/step2678-merged",
              "v6e": R / "gemma-v6e/abc-gv6e/judged/step3462-merged",
              "one": R / f"one/abc-one/judged/step{a.one_step}-merged"}
    out = v6d.report(rr, judged, NAMES, PAIRS)
    out.update(v6e.wrist_table(rr, NAMES))
    dirs = [GENERAL / "v6evm/base-hub", GENERAL / "w1vm/step2678-hub", GENERAL / "v6evm/step3462-hub",
            GENERAL / f"one/step{a.one_step}-hub"]
    print("\n**General check (published template), paired to base:** base, w1, v6e, one\n")
    print(subprocess.run(["python3", str(_HERE.parent.parent / "general_check/run.py"), "compare",
                          *map(str, (d for d in dirs if d.exists()))], capture_output=True, text=True).stdout)
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
