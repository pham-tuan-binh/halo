"""Restore observed student and bottle probes, and very close goal-start stopping examples."""

import ast
import json
import math
import re
from functools import cache
from pathlib import Path

from common import reply, state, user_text

GOAL_RECORDS = Path("data/teacher-v6b/records/goal.jsonl")
MOVE_NAMES = {"go", "step_to", "move_to", "goto"}


@cache
def measured_goal_stops():
    """Read only the teacher's after-episode verdict and actual number of executed steps."""
    verified = set()
    with GOAL_RECORDS.open() as records:
        for line in records:
            rec = json.loads(line)
            summary = rec.get("summary") or {}
            if (
                summary.get("terminal_reason") == "agent_done"
                and summary.get("settled_success") is True
                and summary.get("turns") == 1
                and summary.get("physics_steps") == 0
                and str(rec.get("done_message") or "").startswith("The ")
            ):
                verified.add(rec["id"])
    return verified


def goal_stop(row, messages, code):
    if len(messages) != 3:
        return False, "goal motion used a camera scale unavailable at reset"
    if row["episode"] not in measured_goal_stops():
        return False, "goal outcome or zero motion unverified"

    # The first teacher cell reads the target and hand from the delivered top view.
    # Its constant camera Jacobian is discarded, including its claim in centimetres.
    arm_match = re.search(r"^ARM = '(left|right)'$", code, re.M)
    height_match = re.search(r"^\w+ = (\d+\.\d+)  # height of its top$", code, re.M)
    image_pairs = [
        ast.literal_eval(n.value)
        for n in ast.parse(code).body
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Tuple)
    ]
    if not arm_match or not height_match or len(image_pairs) != 2:
        return False, "unrecognized goal readings"
    target, hand = image_pairs
    if not all(
        len(pair) == 2 and all(type(v) is int and 0 <= v <= 1000 for v in pair)
        for pair in image_pairs
    ):
        return False, "invalid goal image readings"
    arm, height = arm_match[1], float(height_match[1])
    s = state(user_text(messages[1]), arm)
    if not s:
        return False, "goal lacks hand state"
    position, gap = s
    # Account for tool state rounded to 1 mm and finger gap to 0.1 mm in the text.
    if not (
        math.dist(target, hand) <= 5
        and gap > 80.1
        and height / 2 + 0.00051 <= position[2] <= height + 0.015 - 0.00051
    ):
        return False, "goal fails conservative image/height/open-hand check"

    plan = (
        f"The target centre reads {target} and the open {arm} grasp point reads {hand} in the "
        f"top image. I’ll check their separation in image units and the tool height against an "
        f"estimated object height of {height * 100:g} cm. If the check fails, I’ll make room and "
        "probe the local camera scale before correcting."
    )
    cell = f"""ARM = '{arm}'
target_uv = {target!r}
hand_uv = {hand!r}
image_delta = np.subtract(target_uv, hand_uv)
est_height = {height!r}
hand_state = getattr(robot.state(), ARM)
x, y, z = hand_state.pose.position
gap = hand_state.gripper_width_m
if np.hypot(*image_delta) <= 5 and est_height / 2 <= z <= est_height + 0.015 and gap >= 0.080:
    done(f'Open {arm} grasp point aligned with the target: {{np.hypot(*image_delta):.1f}} image units apart, tool z {{z:.3f}} m.')
else:
    try:
        robot.move(**{{ARM: (x, y, max(z, 0.15)), ARM + '_gripper': 1.0}})
        probe_start = tuple(getattr(robot.state(), ARM).pose.position)
        show(robot.look('top'), 'probe start')
        dx = 0.04 if probe_start[0] <= 0.4 else -0.04
        robot.move(**{{ARM: (probe_start[0] + dx, probe_start[1], probe_start[2])}})
        probe_end = tuple(getattr(robot.state(), ARM).pose.position)
        print('probe poses:', probe_start, probe_end)
    except UnreachableError as exc:
        print('probe blocked:', exc)
    show(robot.look('top'), 'current view')"""
    messages[2]["content"] = reply(plan, cell)
    return True, "restored zero-motion image-space goal check"


def prepare(row, ms):
    """Edit a supported source row in place; preserve its actually executed motions."""
    content = ms[2]["content"]
    plan, sep, rest = content.partition("```python\n")
    if not sep:
        return False, "missing first Python cell"
    code = rest.split("\n```", 1)[0]
    if row["mix_tag"] == "v6-goal":
        return goal_stop(row, ms, code)

    # The leading metric sentence uses the simulator's object-hand displacement.
    # Only the two image readings survive, followed by the planned relative probe.
    obs = re.search(r"(?<=\. )(?:I read the target at |Target at ).+", plan, re.S)
    if not obs or len(ms) < 5 or "np.linalg.lstsq" not in ms[4]["content"]:
        return False, "start lacks grounded readings and measured map"
    tree = ast.parse(code)
    moves = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) in MOVE_NAMES
    ]
    if (
        len(moves) != 3
        or "robot.state()" not in code
        or not all(
            call.args and isinstance(call.args[0], ast.Tuple) and len(call.args[0].elts) == 3
            for call in moves
        )
    ):
        return False, "unrecognized start probe"
    first, *later = [tuple(map(ast.unparse, call.args[0].elts)) for call in moves]
    if first[:2] != ("s[0]", "s[1]") or not isinstance(moves[0].args[0].elts[2], ast.Constant):
        return False, "first probe does not retain measured xy"
    axes = []
    for x, y, z in later:
        varied = [i for i, v in enumerate((x, y)) if v != f"p[{i}]"]
        if z != "p[2]" or len(varied) != 1:
            return False, "nonlocal subsequent start probe"
        i = varied[0]
        delta = re.fullmatch(rf"p\[{i}\] [+-] ([\d.]+)", (x, y)[i])
        if not delta or not 0 < float(delta[1]) <= 0.05:
            return False, "nonlocal subsequent start probe"
        axes.append(i)
    if set(axes) != {0, 1}:
        return False, "start probe is not two-axis"
    ms[2]["content"] = obs[0].strip() + "\n\n" + sep + rest
    return True, "restored local probe and image readings"
