"""Privileged teacher: scripted demonstrations a student could have written ("learning by cheating")."""

from __future__ import annotations

from .interface import INTERFACES, Interface, get_interface
from .noise import NoiseConfig, ReadingNoise
from .policy import TeacherConfig, TeacherPolicy
from .rules import RUNGS

__all__ = [
    "INTERFACES",
    "RUNGS",
    "Interface",
    "NoiseConfig",
    "ReadingNoise",
    "TeacherConfig",
    "TeacherPolicy",
    "get_interface",
]
