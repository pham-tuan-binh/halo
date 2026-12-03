"""``minimal_v2``: position-only moves pick a reachable orientation, ``reachable`` plans only,
and the profile hides calibration exactly as ``minimal`` does."""

from __future__ import annotations

import math

import numpy as np
import pytest
from abc_harness import FakeBackend
from abc_harness import contract as C
from abc_harness.geometry import quat_to_matrix, top_down
from abc_harness.orientation import AUTO_ORIENTATIONS, auto_orientation_order
from abc_harness.sandbox.server import BackendServer, Refusal
from abc_harness.session import HarnessSession

_DOWN = dict(AUTO_ORIENTATIONS)["down"]
_TILT30 = dict(AUTO_ORIENTATIONS)["tilt30"]


def _approach(quat) -> tuple[float, ...]:
    return tuple(round(float(v), 3) for v in quat_to_matrix(quat)[:, 2])


class _TiltedFarOut(FakeBackend):
    """FakeBackend whose arms cannot point straight down beyond x = 0.5."""

    def __init__(self) -> None:
        super().__init__()
        self.check_calls = 0

    def _unreachable(self, waypoints):
        for i, wp in enumerate(waypoints):
            for arm in C.ARMS:
                t = getattr(wp, arm)
                if t is None or t.pose is None:
                    continue
                pointing_down = _approach(t.pose.quat)[2] < -0.95
                if t.pose.position[0] > 0.5 and pointing_down:
                    failure = {"waypoint": i, "arm": arm, "reason": "orientation_unreachable"}
                    return self._result("unreachable", "orientation", 0, 0.0, 0, failure)
        return super()._unreachable(waypoints)

    def check(self, waypoints):
        self.check_calls += 1
        return super().check(waypoints)


def _session(backend=None, profile: str = "minimal_v2") -> HarnessSession:
    return HarnessSession(backend or FakeBackend(), sandbox="inprocess", sdk_profile=profile)


def test_position_only_move_points_down_where_it_can():
    with _session() as s:
        r = s.run_cell("robot.move(left=(0.35, 0.2, 0.1))\nprint(robot.state().left.pose.quat)")
    assert r.status == "ok", r.error
    assert _approach(s.backend.poses["left"].quat) == (0.0, 0.0, -1.0)


def test_position_only_move_tilts_forward_where_down_is_unreachable():
    backend = _TiltedFarOut()
    with _session(backend) as s:
        r = s.run_cell("robot.move(left=(0.6, 0.2, 0.1))")
    assert r.status == "ok", r.error
    approach = _approach(backend.poses["left"].quat)
    assert approach == _approach(_TILT30)
    assert approach[0] > 0  # tilted toward +x


def test_explicit_orientation_is_kept_and_refused_when_unreachable():
    backend = _TiltedFarOut()
    with _session(backend) as s:
        r = s.run_cell("robot.move(left=Pose((0.6, 0.2, 0.1), top_down(0.0)))")
    assert r.status == "unreachable"
    assert backend.execute_calls == 0 or r.motions[0].physics_steps == 0
    assert backend.poses["left"].position == (0.30, 0.25, 0.25)


def test_dict_target_with_quat_keeps_it():
    with _session() as s:
        r = s.run_cell(
            "q = top_down(math.pi / 2)\n"
            "robot.move_waypoints([{'left': {'position': (0.35, 0.2, 0.1), 'quat': q}}])"
        )
    assert r.status == "ok", r.error
    assert _approach(s.backend.poses["left"].quat) == (0.0, 0.0, -1.0)
    closing = quat_to_matrix(s.backend.poses["left"].quat)[:, 1]
    assert abs(abs(closing[0]) - 1.0) < 1e-6


def test_current_orientation_is_tried_first():
    yaw180 = dict(AUTO_ORIENTATIONS)["down_yaw180"]
    order = [name for name, _ in auto_orientation_order(yaw180)]
    assert order[0] == "down_yaw180"
    assert sorted(order) == sorted(name for name, _ in AUTO_ORIENTATIONS)
    assert [name for name, _ in auto_orientation_order((1.0, 0.0, 0.0, 0.0))] == [
        name for name, _ in AUTO_ORIENTATIONS
    ]


def test_out_of_reach_position_executes_nothing_and_says_so():
    backend = FakeBackend()
    with _session(backend) as s:
        r = s.run_cell("robot.move(left=(2.0, 0.0, 0.1))")
    assert r.status == "unreachable"
    assert r.physics_steps == 0 and backend.physics_steps == 0
    assert "Nothing was executed" in r.error
    assert "(+2.000, +0.000, +0.100)" in r.error


def test_out_of_reach_reason_names_the_closest_point():
    class _Far(FakeBackend):
        def _unreachable(self, waypoints):
            failure = {
                "waypoint": 0,
                "arm": "left",
                "reason": "out_of_reach",
                "nearest_reachable_position": [0.6, 0.0, 0.1],
            }
            return self._result("unreachable", "far", 0, 0.0, 0, failure)

    with _session(_Far()) as s:
        r = s.run_cell("robot.move(left=(0.9, 0.0, 0.1))")
    assert r.status == "unreachable"
    assert "out of reach" in r.error and "(+0.600, +0.000, +0.100), 30.0 cm away" in r.error


def test_reachable_plans_without_moving_or_spending_budget():
    backend = FakeBackend()
    with _session(backend) as s:
        r = s.run_cell(
            "print(robot.reachable('left', (0.35, 0.2, 0.1)), robot.reachable('left', (2, 0, 0.1)),"
            " robot.reachable('right', (0.35, -0.2, 0.1), top_down(0.0)))"
        )
    assert r.status == "ok", r.error
    assert r.stdout.strip() == "True False True"
    assert backend.physics_steps == 0 and backend.execute_calls == 0
    assert backend.poses["left"].position == (0.30, 0.25, 0.25)


def test_reachable_refuses_an_unknown_arm():
    with _session() as s:
        r = s.run_cell("robot.reachable('middle', (0.3, 0.0, 0.1))")
    assert r.status == "error" and "Expected arm" in r.error


def test_minimal_still_refuses_a_target_without_orientation():
    server = BackendServer(FakeBackend(), profile="minimal")
    wp = [{"left": {"pose": {"position": [0.35, 0.2, 0.1], "quat": None}}}]
    with pytest.raises(Refusal, match="quat"):
        server.handle("execute", {"waypoints": wp})
    with pytest.raises(Refusal, match="not available"):
        server.handle("check", {"arm": "left", "position": [0.3, 0.0, 0.1]})


def test_minimal_position_only_move_keeps_the_current_orientation():
    backend = FakeBackend()
    backend.poses["left"] = C.Pose((0.30, 0.25, 0.25), top_down(math.pi / 2))
    with _session(backend, "minimal") as s:
        r = s.run_cell("robot.move(left=(0.35, 0.2, 0.1))")
    assert r.status == "ok", r.error
    closing = quat_to_matrix(backend.poses["left"].quat)[:, 1]
    assert abs(abs(closing[0]) - 1.0) < 1e-6


def test_v2_needs_a_backend_that_can_plan():
    class _NoCheck(FakeBackend):
        check = None

    with pytest.raises(ValueError, match="check"):
        BackendServer(_NoCheck(), profile="minimal_v2")


@pytest.mark.parametrize(
    "expression",
    [
        "robot.look('top').intrinsics",
        "robot.look('top').cam_to_workspace",
        "robot.look('top').depth",
        "robot.look('top').pixel_to_world(1, 1)",
        "robot.info()",
    ],
)
def test_v2_hides_calibration(expression):
    with _session() as s:
        r = s.run_cell(expression)
    assert r.status == "error" and "AttributeError" in r.error


def test_v2_look_payload_carries_no_calibration():
    with _session() as s:
        payload = s._server.handle("look", {"camera": "top"})
        with pytest.raises(Refusal, match="not available"):
            s._server.handle("info", {})
    assert set(payload) == {"camera", "rgb", "time_s"}


def test_v2_description_example_runs():
    with _session() as s:
        example = s.sdk_description.split("```python\n", 1)[1].split("```", 1)[0]
        r = s.run_cell(example)
    assert r.status == "ok", r.error
    assert r.stdout.strip() and len(r.motions) == 2


def test_marker_position_finds_each_arm_and_nothing_else():
    from abc_harness.markers import marker_position
    from abc_harness.sdk import Frame

    backend = FakeBackend(image_size=(240, 320))
    f = backend.render("top")
    frame = Frame(f.camera, f.rgb, f.intrinsics, f.cam_to_workspace)
    for arm in C.ARMS:
        u, v = frame.project(backend.poses[arm].position)
        x, y = marker_position(f.rgb, arm)
        assert abs(x - u * 1000 / 320) < 15 and abs(y - v * 1000 / 240) < 15, arm
    assert marker_position(np.zeros((240, 320, 3), np.uint8), "left") is None
    with pytest.raises(ValueError, match="arm"):
        marker_position(f.rgb, "middle")


def test_unaided_profile_has_no_aid_and_moves_like_minimal_v2():
    from abc_harness.profiles import PROFILES, UNAIDED_PROFILES

    aided, unaided = PROFILES["minimal_v2"], PROFILES["minimal_v2_unaided"]
    assert aided.aided and not unaided.aided
    assert "minimal_v2_unaided" in UNAIDED_PROFILES and "minimal_v2" not in UNAIDED_PROFILES
    assert set(aided.names) - set(unaided.names) == {"marker_position"}
    assert (aided.ops, aided.auto_orientation, aided.motion_warnings) == (
        unaided.ops,
        unaided.auto_orientation,
        unaided.motion_warnings,
    )
    with _session(profile="minimal_v2_unaided") as s:
        r = s.run_cell(
            "robot.move(left=(0.35, 0.2, 0.1))\nprint(robot.reachable('left', (2, 0, 0)))"
        )
        assert r.status == "ok" and r.stdout.strip() == "False", r.error
        r = s.run_cell("marker_position(robot.look('top'), 'left')")
        assert r.status == "error" and "NameError" in r.error
        text = s.sdk_description
    assert "marker_position" not in text and "magenta" not in text and "by eye" in text


def test_unaided_description_example_runs():
    with _session(profile="minimal_v2_unaided") as s:
        example = s.sdk_description.split("```python\n", 1)[1].split("```", 1)[0]
        r = s.run_cell(example)
    assert r.status == "ok", r.error
    assert len(r.images) == 1 and len(r.motions) == 2
