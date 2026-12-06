"""Select recorded full-task rows without training the teacher's back-solved first XY."""

import re

_RELEASE = re.compile(r"(?m)^    done\('Placed .+; released and clear\.'\)$")
_RELEASE_PLAN = "set it down, open the fingers, rise and call done()"
_PROBE_OFFSET = re.compile(
    r"(?m)^\w+\(\((\w+)\[0\]\[0\] \+ ([-\d.]+), \1\[0\]\[1\] \+ ([-\d.]+), [-\d.]+\)\)$"
)


# The two in-tree implementations of DemoPolicy._probe_steps emit either
# a saved-log origin plus two "live pose + vector" motions, or the generic
# teacher's probe_fast program with an advance description of the landing.
# For the latter we also check _probe_plan's calibration envelope independently
# of its comments and identifiers. A tuple alone cannot prove hidden provenance.
_LANDING = re.compile(
    r"ends? just short of it|leaves the gripper just short of it|"
    r"ending a few centimetres short of it|last view has gripper and object side by side",
    re.I,
)
_FAST_FIRST = re.compile(
    r"(?m)^\w+\(\(s\[0\](?: ([+-]) ([\d.]+))?, s\[1\](?: ([+-]) ([\d.]+))?, [\d.]+\)"
)


def detect_backward_probe(row, ms):
    """Identify the goal-derived probe patterns across sources, regardless of source ID."""
    if row.get("row_kind") != "episode":
        return False
    first = next(m["content"] for m in ms if m["role"] == "assistant")
    prose, _, code = first.partition("```python\n")
    if _LANDING.search(prose):
        return True
    if (
        _PROBE_OFFSET.search(code)
        and len(re.findall(r"(?m)^\w+\(\w+\(\) \+ \[[^\]]+\]\)$", code)) >= 2
    ):
        return True
    fast = _FAST_FIRST.search(code)
    arm = re.search(r"(?m)^ARM = '(left|right)'$", code)
    if fast and arm:
        sx, x, sy, y = fast.groups()
        dx = float(x or 0) * (-1 if sx == "-" else 1)
        dy = float(y or 0) * (-1 if sy == "-" else 1)
        inward = dy if arm[1] == "right" else -dy
        return not (0 <= dx <= 0.05 and 0 <= inward <= 0.06)
    return False


def prepare(row, ms):
    """Return (eligible, reason). Leave actual motion and measured feedback intact."""
    if row["sdk_profile"] != "minimal_v2_unaided":
        return False, "aided profile"
    if row.get("redacted") or row.get("unseen_image_readings"):
        return False, "missing observation"
    if detect_backward_probe(row, ms) or row["mix_tag"] == "v6-traj":
        return False, "probe path back-solved from expert grasp"
    if row["mix_tag"] != "v6b-v5":
        raise ValueError(f"Unexpected trajectory source {row['mix_tag']}")

    prefix = False
    for idx, message in enumerate(ms):
        if message["role"] != "assistant":
            continue
        prose, sep, code = message["content"].partition("```python\n")
        if "done('Placed" not in code:
            continue
        if not sep or len(_RELEASE.findall(code)) != 1 or _RELEASE_PLAN not in prose:
            return False, "unknown release template"
        # All earlier executions continued, so their release branch was not
        # taken. A final release remains a useful supervised action prefix:
        # the automatic next top observation is not in the source SFT row.
        code = _RELEASE.sub("    print('Released and retreated; inspect the next top view.')", code)
        prose = prose.replace(
            _RELEASE_PLAN, "set it down, open the fingers, rise and inspect the next top view"
        )
        message["content"] = prose + sep + code
        prefix |= idx == len(ms) - 1
    row["trajectory_complete"] = not prefix
    return True, "release action prefix" if prefix else "final visual goal check"
