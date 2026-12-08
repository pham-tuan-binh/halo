"""Teacher pieces without the simulator: noise, cell text, map fitting, leak scan, causal edits."""

from __future__ import annotations

import ast
import math
import random

import numpy as np
import pytest
from abc_rl.teacher.cells import CellWriter, Reading, Readings, Style
from abc_rl.teacher.checks import diversity, leak_scan, perturb_cell, readings_cover_cells, skeleton
from abc_rl.teacher.interface import get_interface
from abc_rl.teacher.mapping import fit_affine, fit_jacobian, xy_under
from abc_rl.teacher.noise import NoiseConfig, ReadingNoise, load_errors


def _project(p, f=440.0, cam=(-0.16, 0.0, 0.95), tilt_deg=29.0):
    """A pinhole camera behind the robot looking forward and down, as the top camera does."""
    t = math.radians(tilt_deg)
    fwd = np.array([math.sin(t), 0.0, -math.cos(t)])
    right = np.array([0.0, -1.0, 0.0])
    down = np.cross(fwd, right)
    d = np.asarray(p, float) - np.asarray(cam)
    x, y, z = d @ right, d @ down, d @ fwd
    return (319.5 + f * x / z, 239.5 + f * y / z)


def test_noise_scale_zero_reads_the_truth():
    noise = ReadingNoise(np.random.default_rng(0), NoiseConfig(scale=0.0))
    assert noise.read("a", "object", (100.0, 200.0)) == (100.0, 200.0)


def test_noise_radius_follows_the_measured_core_errors():
    errors = load_errors()["object"]
    core = errors[errors <= 60.0]
    radii = []
    for seed in range(3000):
        noise = ReadingNoise(np.random.default_rng(seed))
        u, v = noise.read("thing", "object", (0.0, 0.0))
        radii.append(math.hypot(u, v))
    # sqrt(persist) * bias + sqrt(1 - persist) * fresh keeps the mean squared error of one answer.
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))  # noqa: E731
    assert abs(rms(radii) / rms(core) - 1.0) < 0.1


def test_a_second_look_keeps_most_of_the_error():
    noise = ReadingNoise(np.random.default_rng(3))
    a = np.array(noise.read("g", "gripper", (0.0, 0.0)))
    b = np.array(noise.read("g", "gripper", (0.0, 0.0)))
    c = np.array(ReadingNoise(np.random.default_rng(4)).read("g", "gripper", (0.0, 0.0)))
    assert np.linalg.norm(a - b) < np.linalg.norm(a - c) + 1e-9 or np.linalg.norm(a - b) < 15


def test_readings_fill_records_spans_of_their_literals():
    r = Readings()
    text = f"x = {r.slot(Reading('t', 'object', (412, 263), (410, 260)))}\nh = {r.slot(Reading('h', 'height', (0.055,), (0.05,)))}"
    filled = r.fill(text)
    for item in r.items:
        assert filled[item.span[0] : item.span[1]] == item.literal
    assert "(412, 263)" in filled and "0.055" in filled


@pytest.mark.parametrize("seed", range(12))
def test_every_cell_style_compiles(seed):
    rng = np.random.default_rng(seed)
    style = Style.sample(rng)
    for name in ("minimal", "minimal_v2", "minimal_v2_unaided"):
        w = CellWriter(style, get_interface(name), "left")
        g = lambda i: Reading(f"g{i}", "gripper", (100 + i, 200 + i), (100, 200))  # noqa: E731
        cells = [
            w.probe_first(Readings(), g(9), (0.02, -0.03, 0.12), (0.1, 0.0, 0.0), 0.0),
            w.probe_second(Readings(), g(0), g(1), (0.0, 0.1, 0.0), (0.0, 0.0, 0.05)),
            w.go_hover(
                Readings(),
                {2: g(2), 3: g(3)},
                Reading("h", "height", (0.05,), (0.05,)),
                g(8),
                0.075,
                math.pi / 2,
            ),
            w.check(Readings(), 4, g(4), None, 0.02, "done('x')", "hover", 0.9, style.refit),
            w.check(
                Readings(),
                5,
                None,
                None,
                0.02,
                w.descend_block("0.03", then_close=True),
                "0.08",
                1.0,
                False,
                rel=Reading("o", "offset", (12, -4), (10, -3)),
            ),
            w.check(
                Readings(),
                6,
                None,
                g(7),
                0.02,
                "done('x')",
                "hover",
                0.9,
                False,
                average_target=True,
            ),
            w.probe_fast(
                Readings(), g(9), g(0), (0.0, -0.02, 0.11), [(0.1, 0.0, 0.0), (0.0, 0.1, 0.0)]
            ),
            w.probe_fast(
                Readings(),
                g(9),
                g(0),
                (0.0, 0.0, 0.11),
                [(0.03, 0.0, 0.0), (0.0, 0.03, 0.0)],
                rise=0.03,
            ),
            w.lift(0.1),
            w.regrasp(0.07),
            w.carry(Readings(), 4, g(4), g(5), Reading("gh", "height", (0.04,), (0.04,)), 0.15),
            w.check(
                Readings(),
                5,
                None,
                None,
                0.02,
                w.place_block("0.03", "0.1", "placed"),
                "0.15",
                0.9,
                False,
                absolute=(g(5), None),
                target_var="goal_px",
                height_var="goal_h",
            ),
            w.check(
                Readings(),
                5,
                None,
                None,
                0.02,
                "done('x')",
                "hover",
                0.9,
                False,
                absolute=(g(5), None),
                kept="carried",
            ),
            w.check(
                Readings(),
                5,
                None,
                None,
                0.02,
                w.descend_block("0.02", then_close=True, lift_m=0.1),
                "hover",
                0.9,
                False,
                absolute=(g(5), g(6)),
            ),
        ]
        for cell in cells:
            ast.parse(cell)
        kept, carried = cells[-3], cells[-2]
        assert "carried from the earlier clear view: it has not moved" in carried
        assert "# target in this view" not in carried  # only the gripper is re-read
        assert "goal_px is kept from the earlier view" in kept
        assert "np.subtract(goal_px," in kept and "(goal_h - " in kept
        assert "carried from the earlier clear view" not in kept
        assert "0.02 + 0.1" in cells[-1] and "robot.gripper(**{ARM: 0.0})" in cells[-1]


def test_map_from_four_sightings_finds_a_point_at_its_height():
    rng = np.random.default_rng(0)
    xs = [(0.2, -0.25, 0.12), (0.3, -0.25, 0.12), (0.3, -0.15, 0.12), (0.3, -0.15, 0.17)]
    us = [_project(x) for x in xs]
    target = (0.33, -0.08, 0.05)
    for fit in (fit_jacobian, lambda a, b: fit_affine(a, b)[:, :3]):
        jac = fit(xs, us)
        xy = xy_under(jac, xs[-1], us[-1], _project(target), target[2])
        assert np.hypot(*(xy - np.asarray(target[:2]))) < 0.01
    assert rng is not None


def test_leak_scan_flags_an_off_grid_privileged_constant_only():
    episode = {
        "turns": [
            {
                "turn": 1,
                "input_cell": "go((0.3127, -0.1043, 0.12))\nx = (412, 263)\n",
                "policy_output": {
                    "raw_text": "plan",
                    "teacher": {
                        "readings": [
                            {
                                "span": [32, 42],
                                "literal": "(412, 263)",
                                "name": "t",
                                "kind": "object",
                            }
                        ]
                    },
                },
            },
        ]
    }
    problems = leak_scan(
        episode, {"target_any_x_m": 0.3127, "target_any_y_m": -0.2, "cam_f_px": 412.0}
    )
    assert len(problems) == 1 and "0.3127" in problems[0]
    assert readings_cover_cells(episode) == []
    assert leak_scan(episode, {"target_any_x_m": 0.5}) == []


def test_perturbed_readings_differ_and_keep_the_cell_valid():
    cell = "a = (412, 263)\nh = 0.055\n"
    readings = [
        {"span": [4, 14], "kind": "object", "value": [412, 263]},
        {"span": [19, 24], "kind": "height", "value": [0.055]},
    ]
    out = perturb_cell(cell, readings, random.Random(0))
    ast.parse(out)
    assert "(412, 263)" not in out and "0.055" not in out


def test_skeleton_ignores_numbers_and_optionally_names():
    assert skeleton("x = go((0.1, 0.2))") == skeleton("x = go((0.3, -0.25))")
    assert skeleton("pix[3] = (1, 2)", identifiers=True) == skeleton(
        "uv[3] = (9, 8)", identifiers=True
    )
    assert skeleton("pix[3] = (1, 2)") != skeleton("uv[3] = (9, 8)")


def test_diversity_reports_phases_and_overlap():
    eps = [
        {
            "turns": [
                {
                    "input_cell": f"go(({i}.0, 1))",
                    "policy_output": {
                        "raw_text": f"plan {i} words here and there",
                        "teacher": {"phase": "probe1"},
                    },
                }
            ]
        }
        for i in range(3)
    ]
    d = diversity(eps)
    assert d["by_phase"]["probe1"]["cells"] == 3 and d["episode_5gram_jaccard_mean"] is not None


def test_v6_stop_cells_compile_and_decide_from_readings():
    from abc_rl.teacher.policy import NOMINAL_SCALE, compose_reply  # noqa: PLC0415

    w = CellWriter(
        Style.sample(np.random.default_rng(0)), get_interface("minimal_v2_unaided"), "left"
    )
    g = Reading("g", "gripper", (480, 510), (480, 510))
    t = Reading("t", "object", (500, 520), (500, 520))
    h = Reading("h", "height", (0.05,), (0.05,))
    first = w.verify0(
        Readings(),
        0,
        g,
        t,
        h,
        0.02,
        first=True,
        success="ok {np.hypot(*err):.3f}",
        scale=NOMINAL_SCALE,
    )
    later = w.verify0(Readings(), 2, g, t, h, 0.02, first=False, success="ok", scale=NOMINAL_SCALE)
    for cell in (first, later, w.gap_done("Holding the mug", 0.07)):
        ast.parse(cell)
    assert "S = np.array" in first and "S = np.array" not in later  # the scale is defined once
    assert ".append(" in first and ".append(" not in later.split("else:")[0]  # pose logged once
    assert "[2] = (480, 510)" in later
    assert "done(f'ok" in first and "else:" in first  # the stop is a branch on the readings
    place = w.place_check(
        Readings(),
        t,
        None,
        h,
        0.035,
        ok="placed {np.hypot(*err):.2f}",
        bad="Not completed: {np.hypot(*err):.2f}",
    )
    ast.parse(place)
    assert "goal_px is carried" in place and place.count("done(") == 2
    check = w.check(
        Readings(),
        4,
        None,
        None,
        0.02,
        "done('x')",
        "0.06",
        1.0,
        False,
        absolute=(g, t),
        clear_z="0.09",
    )
    ast.parse(check)
    assert check.count("0.09") == 2  # up and over before the step at the object's height
    reply = compose_reply("Plan.", "x = 1\n")
    assert reply == "Plan.\n\n```python\nx = 1\n```"


def test_execution_offset_moves_each_commanded_position_and_logs_it():
    import types  # noqa: PLC0415

    from abc_harness.contract import ArmTarget, Pose, Waypoint  # noqa: PLC0415
    from abc_rl.backend.core import AbcBackend  # noqa: PLC0415

    b = types.SimpleNamespace(execution_offset_m=0.0, _offset_rng=None, execution_offsets=[])
    wps = [
        Waypoint(left=ArmTarget(Pose((0.3, 0.1, 0.1)), 1.0)),
        Waypoint(left=ArmTarget(Pose((0.3, 0.1, 0.05)))),
    ]
    assert AbcBackend._offset_waypoints(b, wps) == wps  # off by default
    AbcBackend.set_execution_offset(b, 0.01, seed=3)
    out = AbcBackend._offset_waypoints(b, wps)
    ((dx, dy),) = b.execution_offsets  # one draw per arm and call
    assert abs(dx) <= 0.025 and abs(dy) <= 0.025 and (dx, dy) != (0.0, 0.0)
    for a, o in zip(wps, out, strict=True):
        assert o.left.pose.position == (
            a.left.pose.position[0] + dx,
            a.left.pose.position[1] + dy,
            a.left.pose.position[2],
        )
        assert o.left.gripper == a.left.gripper and o.right is None
