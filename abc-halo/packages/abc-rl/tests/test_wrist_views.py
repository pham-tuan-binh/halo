"""Wrist views: the segmentation probe finds the object between the open fingers, and the
teacher-v7 cells show the acting arm's wrist camera where a grasp or release is judged."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
from abc_harness.geometry import top_down  # noqa: E402
from abc_rl.backend import AbcBackend  # noqa: E402
from abc_rl.teacher.cells import WRIST_SHOW, CellWriter, Style  # noqa: E402
from abc_rl.teacher.interface import get_interface  # noqa: E402
from abc_rl.teacher.visibility import geoms_of, segment, top_view, wrist_view  # noqa: E402


def test_segmentation_sees_the_fingers_and_the_object_between_them():
    b = AbcBackend("put_relative", 1, enable_depth=False)
    try:
        pose = {"position": [0.35, 0.2, 0.08], "quat": list(top_down(0.0))}
        b.execute([{"left": {"pose": pose}}])
        seg = segment(b, "left_wrist")
        model = b.cameras.model
        for side in ("left", "right"):
            assert np.isin(seg, list(geoms_of(model, f"left_link_{side}_finger"))).sum() > 1000
        w = wrist_view(b, "relative_obj_01", "left")
        assert w["fingers_seen"] and w["between_px"] > 100 and w["between_px"] <= w["px"]
        # The arm is right above the object: the top camera loses it, the bare view does not.
        t = top_view(b, "relative_obj_01")
        assert t["px_without_arms"] > 100 and t["visible"] < 0.25
    finally:
        b.close()


def test_wrist_cells_show_the_acting_arms_wrist_camera():
    w = CellWriter(
        Style.sample(np.random.default_rng(0)), get_interface("minimal_v2_unaided"), "left"
    )
    for cell in (
        w.close_here(0.1),
        w.close_here(None),
        w.release_here("0.12"),
        w.lift(0.1, wrist=True),
    ):
        assert WRIST_SHOW in cell
    assert WRIST_SHOW not in w.lift(0.1)
    reopen = w.open_and_look()  # an empty close: reopen where it is and look again, never lift
    assert (
        "robot.gripper(**{ARM: 1.0})" in reopen and WRIST_SHOW in reopen and "p[2] +" not in reopen
    )
    lifting = w.close_here(0.1)  # a close lifts only when the gap shows something held
    assert lifting.index("if w > 0.005:") < lifting.index("p[2] + 0.1")
    assert "robot.gripper(**{ARM: 0.0})" in w.close_here(None)
    assert "robot.gripper(**{ARM: 1.0})" in w.release_here("0.12")
    assert WRIST_SHOW in w.lower_and_look("0.05") and "gripper" not in w.lower_and_look("0.05")
