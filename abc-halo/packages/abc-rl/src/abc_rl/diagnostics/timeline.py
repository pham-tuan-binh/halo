"""Contact samples, thresholds and the per-episode contact timeline (plain data)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

ARMS = ("left", "right")
HELD_CODES = {0: "none", 1: "left", 2: "right", 3: "both"}


@dataclass(frozen=True)
class Thresholds:
    """Distances, heights and durations that turn contact samples into events."""

    contact_dist_m: float = 0.002  # contact counted when penetration/dist <= this
    lift_height_m: float = 0.03  # above initial resting height
    retain_s: float = 0.30  # receiver must hold this long after giver release
    pinch_grace_s: float = 0.2  # receiver touching at release may complete its pinch this late
    drop_min_s: float = 0.08  # free flight at least this long counts as a drop (~3 control steps)
    free_fall_accel_m_s2: float = 4.9  # half of g: mean downward acceleration of a real fall
    # A careful placement releases within ~1 cm of the table; a fall from the
    # exchange height (8..10 cm) loses far more.
    drop_height_m: float = 0.03
    relay_move_m: float = 0.05  # receiver drag that counts as taking the object
    both_hold_min_s: float = 0.0  # report any overlap; duration is recorded
    # Some upstream meshes (cheese_grater) get launched by inter-penetrating hulls at
    # spawn and end metres away; flag them so the seed is not read as a policy failure.
    lost_height_m: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


THRESHOLDS = Thresholds()


# --------------------------------------------------------------------------- #
# Samples and timeline (pure data)
# --------------------------------------------------------------------------- #
@dataclass
class ObjectSample:
    """One object at one control step: position, height and which arm parts touch it."""

    pos: tuple[float, float, float]  # world/workspace position of the object body
    height: float  # metres above the table surface
    touch: dict[str, frozenset[str]]  # arm -> parts in contact ({"lf", "rf", "palm", "link"})
    support: bool  # any non-gripper contact

    def touches(self, arm: str) -> bool:
        """Any part of ``arm`` touches the object."""
        return bool(self.touch.get(arm))

    def pinch(self, arm: str) -> bool:
        """Both fingers of ``arm`` touch the object."""
        parts = self.touch.get(arm) or frozenset()
        return "lf" in parts and "rf" in parts


@dataclass
class StepSample:
    """Every tracked object at one control step."""

    t: float  # simulated seconds since reset
    step: int  # physics steps since reset
    objects: dict[str, ObjectSample]
    turn: int = 0  # cell index during which the sample was taken (1-based; 0 = reset)


@dataclass
class ContactTimeline:
    """Per-object series accumulated over an episode."""

    objects: list[str] = field(default_factory=list)
    t: list[float] = field(default_factory=list)
    step: list[int] = field(default_factory=list)
    turn: list[int] = field(default_factory=list)
    pos: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    height: dict[str, list[float]] = field(default_factory=dict)
    touch_l: dict[str, list[bool]] = field(default_factory=dict)
    touch_r: dict[str, list[bool]] = field(default_factory=dict)
    pinch_l: dict[str, list[bool]] = field(default_factory=dict)
    pinch_r: dict[str, list[bool]] = field(default_factory=dict)
    support: dict[str, list[bool]] = field(default_factory=dict)

    def add(self, s: StepSample) -> None:
        """Append one sample; the object set is fixed by the first sample."""
        if not self.objects:
            self.objects = sorted(s.objects)
            for name in self.objects:
                for series in (
                    self.pos,
                    self.height,
                    self.touch_l,
                    self.touch_r,
                    self.pinch_l,
                    self.pinch_r,
                    self.support,
                ):
                    series[name] = []
        self.t.append(float(s.t))
        self.step.append(int(s.step))
        self.turn.append(int(s.turn))
        for name in self.objects:
            o = s.objects.get(name)
            if o is None:  # object vanished (should not happen); repeat last
                o = ObjectSample(
                    self.pos[name][-1] if self.pos[name] else (0.0, 0.0, 0.0),
                    self.height[name][-1] if self.height[name] else 0.0,
                    {},
                    True,
                )
            self.pos[name].append(tuple(float(v) for v in o.pos))  # type: ignore[arg-type]
            self.height[name].append(float(o.height))
            self.touch_l[name].append(o.touches("left"))
            self.touch_r[name].append(o.touches("right"))
            self.pinch_l[name].append(o.pinch("left"))
            self.pinch_r[name].append(o.pinch("right"))
            self.support[name].append(bool(o.support))

    def __len__(self) -> int:
        return len(self.t)

    def touch(self, name: str, arm: str) -> list[bool]:
        return self.touch_l[name] if arm == "left" else self.touch_r[name]

    def pinch(self, name: str, arm: str) -> list[bool]:
        return self.pinch_l[name] if arm == "left" else self.pinch_r[name]

    @staticmethod
    def from_samples(samples: Iterable[StepSample]) -> ContactTimeline:
        """Timeline holding ``samples`` in order."""
        tl = ContactTimeline()
        for s in samples:
            tl.add(s)
        return tl

    def to_dict(self) -> dict[str, Any]:
        """JSON form for ``timeline.json``: every sample, contacts as run-length bit codes.

        Code bits: 1 left touch, 2 right touch, 4 left pinch, 8 right pinch, 16 support.
        """
        objects = {}
        for name in self.objects:
            codes = [
                int(tl) | int(tr) << 1 | int(pl) << 2 | int(pr) << 3 | int(sp) << 4
                for tl, tr, pl, pr, sp in zip(
                    self.touch_l[name],
                    self.touch_r[name],
                    self.pinch_l[name],
                    self.pinch_r[name],
                    self.support[name],
                    strict=True,
                )
            ]
            runs: list[list[int]] = []
            for c in codes:
                if runs and runs[-1][1] == c:
                    runs[-1][0] += 1
                else:
                    runs.append([1, c])
            objects[name] = {
                "pos_m": [[round(v, 4) for v in p] for p in self.pos[name]],
                "height_m": [round(h, 4) for h in self.height[name]],
                "contacts": runs,
            }
        return {
            "t": [round(v, 4) for v in self.t],
            "step": list(self.step),
            "turn": list(self.turn),
            "objects": objects,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> ContactTimeline:
        """Inverse of ``to_dict``; reads a recorded ``timeline.json``."""
        tl = ContactTimeline(
            objects=sorted(d["objects"]), t=list(d["t"]), step=list(d["step"]), turn=list(d["turn"])
        )
        for name, o in d["objects"].items():
            codes = [c for count, c in o["contacts"] for _ in range(count)]
            tl.pos[name] = [tuple(p) for p in o["pos_m"]]
            tl.height[name] = list(o["height_m"])
            tl.touch_l[name] = [bool(c & 1) for c in codes]
            tl.touch_r[name] = [bool(c & 2) for c in codes]
            tl.pinch_l[name] = [bool(c & 4) for c in codes]
            tl.pinch_r[name] = [bool(c & 8) for c in codes]
            tl.support[name] = [bool(c & 16) for c in codes]
        return tl
