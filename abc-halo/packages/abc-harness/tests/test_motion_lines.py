"""Each motion's cell line is recorded beside the motion, in both sandbox modes, and nothing model-visible
changes: the printed output, the error text and the motion records are what they were without it."""

from __future__ import annotations

import pytest
from abc_harness import FakeBackend, HarnessSession
from abc_harness.contract import SessionLimits

CELL = """p = robot.state().left.pose
robot.move(left=p.offset(dz=0.02))
x = 1
robot.gripper(left=0.5)
"""


@pytest.fixture(params=("inprocess", "subprocess"))
def session(request):
    with HarnessSession(FakeBackend(), SessionLimits(cell_compute_timeout_s=5.0), sandbox=request.param) as s:
        yield s


def test_each_motion_records_the_line_that_issued_it(session) -> None:
    r = session.run_cell(CELL)
    assert r.status == "ok", r.error
    assert r.motion_lines == [2, 4]
    assert len(r.motion_lines) == len(r.motions)


def test_a_helper_from_an_earlier_cell_reports_the_calling_line(session) -> None:
    session.run_cell("def up(dz):\n    p = robot.state().left.pose\n    return robot.move(left=p.offset(dz=dz))")
    r = session.run_cell("x = 0\nup(0.01)\nup(0.02)")
    assert r.motion_lines == [2, 3]


def test_the_line_never_reaches_what_the_cell_or_the_model_reads(session) -> None:
    r = session.run_cell("r = robot.move(left=robot.state().left.pose.offset(dz=0.01))\nprint(r)")
    assert r.status == "ok", r.error
    assert "line" not in r.stdout
    assert all("line" not in m.to_dict() for m in r.motions)


def test_motion_lines_are_reset_every_cell(session) -> None:
    session.run_cell(CELL)
    assert session.run_cell("print(1)").motion_lines == []
