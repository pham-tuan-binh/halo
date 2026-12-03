"""Text helpers shared by every chat policy: code extraction from a reply, robot state text.

Code extraction: blocks tagged ``python``/``py`` are used, else untagged
blocks; blocks tagged with another language are ignored. Several usable blocks
are concatenated in order into one cell. An opening fence without a closing
fence (reply cut at ``max_tokens``) uses the rest of the reply. A reply with no
fence is used as-is only when it compiles and mentions ``robot`` or ``done(``.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any

from abc_harness.contract import RobotState

_OPEN_FENCE = re.compile(r"^(`{3,}|~{3,})[ \t]*([A-Za-z0-9_+.\-]*)")
_PYTHON_TAGS = frozenset({"python", "py", "python3", "py3", "ipython"})


@dataclass(frozen=True)
class Extraction:
    """Result of pulling one cell out of a model reply."""

    code: str | None
    rule: str  # single | concat | untagged | unterminated | bare | none
    n_blocks: int
    langs: tuple[str, ...]
    reasoning: str

    def meta(self) -> dict[str, Any]:
        return {"rule": self.rule, "n_blocks": self.n_blocks, "langs": list(self.langs)}


@dataclass(frozen=True)
class _Block:
    lang: str
    body: str
    start: int
    end: int
    closed: bool


def _fenced_blocks(text: str) -> list[_Block]:
    blocks: list[_Block] = []
    offset = 0
    fence = ""
    lang = ""
    start = 0
    body: list[str] | None = None
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if body is None:
            match = _OPEN_FENCE.match(stripped)
            if match:
                fence, lang, start, body = match.group(1), match.group(2).lower(), offset, []
        elif stripped and set(stripped) == {fence[0]} and len(stripped) >= len(fence):
            blocks.append(_Block(lang, "".join(body), start, offset + len(line), True))
            body = None
        else:
            body.append(line)
        offset += len(line)
    if body is not None:
        blocks.append(_Block(lang, "".join(body), start, offset, False))
    return blocks


def extract_code(text: str) -> Extraction:
    """Extract one cell from a reply by the rules in the module docstring."""
    text = text or ""
    blocks = _fenced_blocks(text)
    langs = tuple(b.lang for b in blocks)
    usable = [b for b in blocks if b.lang in _PYTHON_TAGS and b.body.strip()]
    rule = "single"
    if not usable:
        usable = [b for b in blocks if b.lang == "" and b.body.strip()]
        rule = "untagged"
    if usable:
        if not all(b.closed for b in usable):
            rule = "unterminated"
        elif len(usable) > 1:
            rule = "concat"
        code = "\n\n".join(b.body.strip("\n") for b in usable).rstrip() + "\n"
        reasoning = (text[: usable[0].start] + "\n" + text[usable[-1].end :]).strip()
        return Extraction(code, rule, len(blocks), langs, reasoning)
    stripped = text.strip()
    if not blocks and stripped and ("robot" in stripped or "done(" in stripped):
        try:
            ast.parse(stripped)
        except SyntaxError:
            pass
        else:
            return Extraction(stripped + "\n", "bare", 0, (), "")
    return Extraction(None, "none", len(blocks), langs, stripped)


def _vector(values, digits: int = 3) -> str:
    return "[" + ", ".join(f"{float(v):.{digits}f}" for v in values) + "]"


def format_robot_state(state: RobotState) -> str:
    """Model-visible robot state, one line per arm."""
    lines = []
    for name in ("left", "right"):
        arm = state.arm(name)
        lines.append(
            f"- {name} arm: tool position {_vector(arm.pose.position)} m, "
            f"quat (w,x,y,z) {_vector(arm.pose.quat)}, "
            f"gripper opening {arm.gripper:.2f} (0=closed, 1=open), "
            f"fingertip width {arm.gripper_width_m * 1000:.1f} mm"
        )
    lines.append(f"- sim time {state.time_s:.2f} s, physics steps used {state.physics_steps}")
    return "\n".join(lines)
