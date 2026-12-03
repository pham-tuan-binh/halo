"""SDK profile ``minimal_depth``: ``minimal`` plus provider depth, never calibration."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from abc_harness import FakeBackend
from abc_harness.contract import DepthProvider
from abc_harness.description import describe_sdk
from abc_harness.profiles import PROFILES
from abc_harness.sandbox.server import BackendServer
from abc_harness.session import HarnessSession


class _RgbOnly:
    """Stands for the estimator: depth from the RGB image alone."""

    needs_simulator_depth = False

    def __init__(self):
        self.calls: list[tuple[str, np.ndarray, object]] = []

    def depth(self, camera, rgb, sim_depth):
        self.calls.append((camera, rgb.copy(), sim_depth))
        return 0.5 + rgb.mean(axis=2).astype(np.float32) / 255.0

    def record(self):
        return {"source": "estimated", "estimator": "rgb-mean"}


class _FromSim:
    """Stands for ``sim``: hands the simulator's depth back."""

    needs_simulator_depth = True

    def depth(self, camera, rgb, sim_depth):
        return np.asarray(sim_depth, dtype=np.float32) * 2.0

    def record(self):
        return {"source": "sim"}


class _GarbageDepthBackend(FakeBackend):
    """A backend whose depth render is replaced by ``fill``, and which logs depth requests."""

    def __init__(self, fill: float, **kwargs):
        super().__init__(**kwargs)
        self.fill = fill
        self.depth_requests: list[bool] = []

    def render(self, camera, depth=False):
        self.depth_requests.append(bool(depth))
        frame = super().render(camera, depth)
        if frame.depth is None:
            return frame
        return dataclasses.replace(frame, depth=np.full_like(frame.depth, self.fill))


def _session(provider, backend=None, mode="inprocess") -> HarnessSession:
    return HarnessSession(
        backend or FakeBackend(), sandbox=mode, sdk_profile="minimal_depth", depth_provider=provider
    )


def test_minimal_and_full_profiles_keep_their_depth_access():
    assert PROFILES["full"].depth == "backend"
    assert PROFILES["minimal"].depth == "none"
    assert PROFILES["minimal_depth"].depth == "provider"
    assert PROFILES["minimal_depth"].names == PROFILES["minimal"].names
    assert not PROFILES["minimal_depth"].calibrated_cameras


def test_test_providers_satisfy_the_protocol():
    assert isinstance(_RgbOnly(), DepthProvider) and isinstance(_FromSim(), DepthProvider)


def test_server_requires_a_provider_exactly_for_the_provider_profile():
    with pytest.raises(ValueError, match="depth provider"):
        BackendServer(FakeBackend(), profile="minimal_depth")
    with pytest.raises(ValueError, match="depth provider"):
        BackendServer(FakeBackend(), profile="minimal", depth_provider=_RgbOnly())


@pytest.mark.parametrize("mode", ["inprocess", "subprocess"])
def test_look_with_depth_returns_the_providers_map_and_no_calibration(mode):
    provider = _RgbOnly()
    with _session(provider, mode=mode) as s:
        r = s.run_cell(
            "img = robot.look('top', depth=True)\n"
            "print(img.depth.shape, img.depth.dtype, round(float(img.depth.mean()), 4))\n"
            "print(robot.look('top').depth)\n"
            "show(img.depth, 'depth')"
        )
    assert r.status == "ok", r.error
    shape_line, none_line = r.stdout.strip().splitlines()
    _, rgb, _ = provider.calls[0]
    expected = 0.5 + rgb.mean(axis=2).astype(np.float32) / 255.0
    assert (
        shape_line == f"({rgb.shape[0]}, {rgb.shape[1]}) float32 {round(float(expected.mean()), 4)}"
    )
    assert none_line == "None"
    assert len(provider.calls) == 1  # look() without depth does not run the provider
    assert len(r.images) == 1


@pytest.mark.parametrize(
    "expression",
    [
        "robot.look('top', depth=True).intrinsics",
        "robot.look('top', depth=True).cam_to_workspace",
        "robot.look('top', depth=True).deproject(1, 1)",
        "robot.look('top', depth=True).pixel_to_world(1, 1)",
        "robot.info()",
    ],
)
def test_depth_profile_hides_calibration(expression):
    with _session(_RgbOnly()) as s:
        r = s.run_cell(expression)
    assert r.status == "error" and "AttributeError" in r.error


def test_depth_payload_carries_no_calibration():
    with _session(_RgbOnly()) as s:
        payload = s._server.handle("look", {"camera": "top", "depth": True})
        plain = s._server.handle("look", {"camera": "top"})
        with pytest.raises(Exception, match="not available"):
            s._server.handle("info", {})
    assert set(payload) == {"camera", "rgb", "time_s", "depth"}
    assert set(plain) == {"camera", "rgb", "time_s"}


def test_rgb_only_provider_never_causes_a_simulator_depth_render():
    backend = _GarbageDepthBackend(fill=7.0)
    with _session(_RgbOnly(), backend) as s:
        s._server.handle("look", {"camera": "top", "depth": True})
        s._server.handle("look", {"camera": "left_wrist", "depth": True})
    assert backend.depth_requests and not any(backend.depth_requests)


def test_rgb_only_provider_output_does_not_change_with_the_simulator_depth_buffer():
    """Swapping the ground-truth depth for garbage leaves an RGB-only source unchanged."""
    outputs = []
    for fill in (0.3, 123.0, np.nan):
        provider = _RgbOnly()
        with _session(provider, _GarbageDepthBackend(fill=fill)) as s:
            outputs.append(s._server.handle("look", {"camera": "top", "depth": True})["depth"])
        assert all(sim is None for _, _, sim in provider.calls)
    assert np.array_equal(outputs[0], outputs[1]) and np.array_equal(outputs[0], outputs[2])


def test_simulator_provider_reads_the_depth_buffer():
    backend = _GarbageDepthBackend(fill=0.75)
    with _session(_FromSim(), backend) as s:
        depth = s._server.handle("look", {"camera": "top", "depth": True})["depth"]
    assert backend.depth_requests == [True]
    assert np.all(depth == np.float32(1.5))


def test_depth_description_promises_an_uncalibrated_estimate():
    text = describe_sdk(FakeBackend().info(), profile="minimal_depth")
    for word in ("pixel_to_world", "deproject", "cam_to_workspace", "robot.info()", "Nominal"):
        assert word not in text, word
    for phrase in ("estimate, not a measurement", "no camera intrinsics or pose are provided"):
        assert phrase in text, phrase
    assert "RGB and estimated depth, uncalibrated" in text
    assert "simulator" not in text.lower()


def test_depth_description_example_runs():
    with _session(_RgbOnly()) as s:
        example = s.sdk_description.split("```python\n", 1)[1].split("```", 1)[0]
        r = s.run_cell(example)
    assert r.status == "ok", r.error
    assert len(r.images) == 1
