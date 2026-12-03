"""Runner-side contact diagnostics for grasps and handovers; never model-visible.

The native handover evaluator checks only the object's final y/z. It cannot
tell an in-air transfer from a push or a throw, nor a receiving gripper that
touched the object from one that retained it after the giver let go. Contacts
are therefore sampled at every control step (~30 Hz) and turned into a
timeline, events and a verdict.

``probe.MujocoContactProbe`` is the only part that reads MuJoCo. ``timeline``
(samples, ``ContactTimeline``), ``analysis`` (``analyze_object``,
``handover_verdict``) and ``EpisodeDiagnostics`` work on plain data, so the
event logic is tested on synthetic and recorded contact series.

Definitions (thresholds in ``Thresholds``):

touch(arm)   any geom of that arm (fingers, the ``<arm>_link_6`` palm subtree
             or the links below it) is within ``contact_dist_m`` of an object
             geom.
pinch(arm)   both fingers (left-finger subtree AND right-finger subtree) touch.
hold(arm)    pinch, with hysteresis: once held, stays held while the arm still
             touches the object (fingers slip between pinch/touch frames).
support      object touches anything that is not part of an arm (table, bin,
             other objects, world geoms). ``airborne = not support``; an object
             leaning on the other arm's forearm is still airborne.
held_by      none / left / right / both, from hold().
rest height  object centre height at the last sample before any arm first
             touches it (the whole series if none does). An object launched
             at spawn is still in the air at the first sample, so that sample
             is not its resting height.
lifted       held by some arm, airborne, and object centre at least
             ``lift_height_m`` above its rest height.
both_hold    both arms hold simultaneously (duration accumulated).
giver        arm that grasped first; receiver = the other arm.
release      a step where the giver stops touching while the receiver touches the
             object and holds it, at once or within ``pinch_grace_s``.
receiver_retained
             after a release, the receiver keeps holding for ``retain_s`` (or
             until it sets the object down while still holding it) and, alone,
             carries it clear of every support at some point. The release
             itself may happen with one end of a long object on the table.
relay        after the giver's last hold the object rested on a support with
             no arm holding it, then the receiver, alone, held it airborne at
             least ``lift_height_m`` above its rest height or moved it at least
             ``relay_move_m`` from where it rested (dragging it across the
             table in a pinch): a transfer through the table, not hand to hand.
dropped      after having been lifted, no arm holds the object for a stretch
             that starts airborne, and either (a) the object flies free of any
             contact for at least ``drop_min_s`` while accelerating downward
             at ``free_fall_accel_m_s2`` or more, or (b) it next comes to rest
             on a support at least ``drop_height_m`` below where the last hold
             ended. (b) catches an object that slides out of the fingers and
             falls while still brushing one of them. Contact sampling flickers
             when an object hangs on a finger or is lowered slowly; neither
             accelerates like a falling object nor lands lower than it was let
             go.
placed       the object rests on a support, no gripper holds it, at the end of
             the episode (after having been lifted).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .analysis import (
    _rle,
    analyze_object,
    handover_verdict,
    height_series,
    held_by_rle,
    public_analysis,
)
from .probe import MujocoContactProbe
from .timeline import (
    ARMS,
    HELD_CODES,
    THRESHOLDS,
    ContactTimeline,
    ObjectSample,
    StepSample,
    Thresholds,
)

__all__ = [
    "ARMS",
    "HELD_CODES",
    "THRESHOLDS",
    "ContactTimeline",
    "EpisodeDiagnostics",
    "MujocoContactProbe",
    "ObjectSample",
    "StepSample",
    "Thresholds",
    "analyze_object",
    "handover_verdict",
    "held_by_rle",
    "height_series",
    "public_analysis",
]


class EpisodeDiagnostics:
    """Collect contact samples over an episode and build ``info["diagnostics"]``.

    ``kinds`` comes from ``TaskSpec.diagnostics``. Events are reported per object
    (``objects.<name>.events``), for the handover (``handover.events``) and merged
    in time order with an ``object`` key (``events``).
    """

    def __init__(
        self, kinds: Sequence[str] = ("grasp",), thresholds: Thresholds = THRESHOLDS
    ) -> None:
        self.kinds = tuple(kinds)
        self.th = thresholds
        self.timeline = ContactTimeline()
        self.start_side: str | None = None

    def add(self, sample: StepSample) -> None:
        """Record one control-step sample."""
        self.timeline.add(sample)

    def summarize(
        self, native: dict[str, Any] | None = None, *, series: bool = False
    ) -> dict[str, Any]:
        """Events, verdicts and counts so far; ``series`` adds the held-by/support/height strips."""
        native = native or {}
        tl = self.timeline
        out: dict[str, Any] = {"thresholds": self.th.to_dict(), "n_samples": len(tl), "objects": {}}
        if not len(tl):
            out["available"] = False
            return out
        out["available"] = True
        analyses = {}
        for name in tl.objects:
            a = analyze_object(tl, name, self.th)
            analyses[name] = a
            entry = public_analysis(a)
            if series:
                entry["held_by"] = held_by_rle(tl, name, a)
                entry["support"] = _rle(list(a["_support"]), tl.t)
                entry["height"] = height_series(tl, name)
            out["objects"][name] = entry
        out["object_lost_at_reset"] = any(a["object_lost_at_reset"] for a in analyses.values())
        if "handover" in self.kinds and tl.objects:
            name = tl.objects[0]
            start_side = self.start_side or native.get("start_side")
            hv = handover_verdict(
                tl,
                name,
                native_success=bool(native.get("success", False)),
                start_side=start_side,
                th=self.th,
                analysis=analyses[name],
            )
            out["handover"] = hv
            out["handover_verdict"] = hv["verdict"]
        # One time-ordered list for consumers that do not want to walk objects and handover.
        merged = [
            {**e, "object": name} for name in tl.objects for e in out["objects"][name]["events"]
        ]
        if "handover" in out:
            merged += [
                {**e, "object": out["handover"]["object"]} for e in out["handover"]["events"]
            ]
        out["events"] = sorted(merged, key=lambda e: (e["t"], e["type"]))
        if "grasp" in self.kinds:
            in_bin_names = set(native.get("bottles_in_bin") or [])
            per = {}
            for name, a in analyses.items():
                short = name[: -len("_joint")] if name.endswith("_joint") else name
                per[name] = {
                    "grasped": any(a["grasped"].values()),
                    "lifted": a["lifted"],
                    "n_drops": a["n_drops"],
                    "in_bin": (short in in_bin_names)
                    if in_bin_names or "bottles_in_bin" in native
                    else None,
                }
            out["grasp"] = {
                "per_object": per,
                "n_objects": len(per),
                "n_grasped": sum(v["grasped"] for v in per.values()),
                "n_lifted": sum(v["lifted"] for v in per.values()),
                "n_dropped": sum(1 for v in per.values() if v["n_drops"]),
                "n_in_bin": native.get("num_bottles_in_bin"),
            }
        return out
