"""Scripted controllers that drive the robot only through the public SDK cells."""

from __future__ import annotations

from abc_rl.runner import register_policy

from .bottles import BottlePlacePolicy
from .handover import HandoverPolicy

register_policy("scripted:handover", lambda **kw: HandoverPolicy(**kw))
register_policy("scripted:handover_drop", lambda **kw: HandoverPolicy(fault="drop", **kw))
register_policy("scripted:bottle_place", lambda **kw: BottlePlacePolicy(**kw))

__all__ = ["BottlePlacePolicy", "HandoverPolicy"]
