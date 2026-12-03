"""Frozen vision-language model as a contract.Policy.

``reset`` stores the instruction and SDK description; every ``act`` turns the
observation into a chat message, asks a ChatClient for a reply and returns one
Python cell extracted from it. No provider SDK is imported here.

Code extraction: blocks tagged ``python``/``py`` are used, else untagged
blocks; blocks tagged with another language are ignored. Several usable blocks
are concatenated in order into one cell. An opening fence without a closing
fence (reply cut at ``max_tokens``) uses the rest of the reply. A reply with no
fence is used as-is only when it compiles and mentions ``robot`` or ``done(``.
Otherwise the policy asks once more; if the second reply has no code either,
``act`` returns a no-op cell so the episode records a policy failure, and
``last_metadata["no_code"]`` is true.

History: all text is kept. Images are kept for the reset observation and the
last ``max_image_turns`` observations; older images become a text placeholder
naming the camera and cell. Observations carry no evaluator output, so none
can reach the model.
"""

from __future__ import annotations

import ast
import hashlib
import os
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from abc_harness.contract import ImageRef, Observation, RobotState

from abc_rl.adapters.base import (
    ChatClient,
    ChatResponse,
    ImagePart,
    Message,
    Part,
    ProviderError,
    TextPart,
)

# System prompt: the main lever for a frozen model. Bump the version on every edit; its
# sha256 goes into every turn's metadata. Generic manipulation guidance only, never a
# task-specific solution: the task instruction comes from the environment.
SYSTEM_PROMPT_VERSION = "vlm-sys-v1"
SYSTEM_PROMPT_TEMPLATE = """\
You control a bimanual robot by writing Python code. The robot has two 6-DoF arms ("left" and "right") with parallel-jaw grippers, mounted side by side at one edge of a table, and cameras (an overhead "top" camera and one wrist camera per arm).

# The loop
Each turn you write ONE Python cell. It runs in a persistent Python interpreter private to this episode: variables and functions you define stay available in later cells (unless a cell times out, which restarts the interpreter and loses them). After the cell runs you receive:
- the cell status: ok / error / unreachable / timeout / budget_exhausted / rejected,
- everything your code printed, and the traceback if it raised,
- the images your code requested with show(...) plus the default camera view(s), each labelled with its camera id,
- the measured robot state and the remaining budgets.
Then you write the next cell, adapting to what actually happened. The episode ends when you call done(...), when the task is detected as complete, or when a budget runs out. Budgets: a limited number of turns (cells) and a limited amount of simulated motion time; motions and waits consume motion time, perception and computation do not. A cell can, and usually should, contain several steps: perception, a motion, a check, a follow-up motion.

# How to work well
1. Look before you move. Start by inspecting the scene: print robot.state(), capture frames, and show() what you need.
2. Localise objects by computation, not by eyeballing. Images in this chat are for understanding the scene; precise coordinates must come from code. Capture `frame = robot.look("top", depth=True)` (depth may be unavailable: check `frame.depth is not None`), segment the object in `frame.rgb` / `frame.depth` with numpy (colour or brightness thresholds against the table, height above the table plane, connected regions, centroid, extent, principal axis), and convert pixels to workspace coordinates with `frame.deproject(u, v)` (uses depth) or `frame.pixel_to_world(u, v, z=<known height>)`. Use `frame.project(xyz)` to draw a predicted point back into the image. Print the numbers and show() a debug image (a mask, or `annotate(frame, points=[(u, v, "A")], grid=True)`) to confirm the segmentation found the right object.
3. Move in small, verifiable steps. A typical grasp: open the gripper, move to a pre-grasp pose a few centimetres above the object with the fingers closing across its narrow dimension, descend, close, then check before lifting. After each important motion check the returned MotionResult (`status`, `message`, `tracking_error`; a large tracking error means the arm was blocked or collided). After closing, read the measured gripper opening and `gripper_width_m` from robot.state(): fully closed means you missed; stopped partly open means something is between the fingers. Look again (top or wrist camera) to confirm before continuing.
4. Write reusable helpers early (locate an object, move above a point, grasp at a point, lift, release) and call them in later cells instead of rewriting code.
5. Handle failures. An unreachable target raises UnreachableError and nothing of that motion executes: catch it and try a different approach height or orientation, a closer point, or the other arm. If the object slipped, fell or moved, look again and re-plan instead of repeating the same motion. Motions executed before an exception in the same cell did happen.
6. Respect the workspace: each arm reaches best on its own side of the table; do not drive the gripper into the table (z = 0 is the table surface) and keep the two arms from colliding.
7. When you believe the task is complete, verify it with a fresh image and then call done("<one-line summary>"). Do not call done() without checking, and do not stop early while budget remains.

# Conventions (the SDK reference below is authoritative)
Workspace frame: metres, +x forward across the table away from the robot bases, +y to the robot's left (the left arm is at +y), +z up, z = 0 on the table surface. Orientations are quaternions (w, x, y, z); the tool +z axis is the approach direction out through the fingertips. Gripper commands are in [0, 1]: 0 = closed, 1 = open.

# Response format
Write a brief plan first (a few sentences: what you observed, what this cell does, how you will check it). Then write exactly one fenced code block:
```python
# your cell
```
Put all code for this turn in that single block and write nothing after it. Use print() for anything you want to read next turn.

# Robot SDK reference
{sdk_description}
"""

SYSTEM_PROMPT_SHA256 = hashlib.sha256(SYSTEM_PROMPT_TEMPLATE.encode()).hexdigest()

NO_CODE_REASK = (
    "Your previous reply did not contain a ```python code block, so nothing was executed. "
    "Reply again with a brief plan followed by exactly one ```python fenced code block."
)

_OPEN_FENCE = re.compile(r"^(`{3,}|~{3,})[ \t]*([A-Za-z0-9_+.\-]*)")
_PYTHON_TAGS = frozenset({"python", "py", "python3", "py3", "ipython"})


def system_prompt(sdk_description: str) -> str:
    sdk = (sdk_description or "(no SDK description provided)").strip()
    return SYSTEM_PROMPT_TEMPLATE.format(sdk_description=sdk)


def no_code_cell(reason: str) -> str:
    """A cell that only reports that the model wrote no code."""
    message = f"policy: model reply contained no Python code block ({reason})"
    return f"# {message}\nprint({message!r})\n"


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


def _image_tag(image: ImageRef, index: int) -> str:
    label = f", label {image.label!r}" if image.label else ""
    return f"[image {index}: camera {image.camera!r}{label}, t={image.time_s:.2f} s]"


def _image_data(image: ImageRef, image_dir: str | None) -> tuple[np.ndarray | None, bytes | None]:
    if image.array is not None:
        return np.asarray(image.array), None
    if image.path:
        path = image.path
        if image_dir and not os.path.isabs(path):
            path = os.path.join(image_dir, path)
        if os.path.exists(path):
            with open(path, "rb") as f:
                return None, f.read()
    return None, None


@dataclass(frozen=True)
class VLMConfig:
    """Sampling, history and retry settings of the VLM policy."""

    max_tokens: int = 4096
    temperature: float | None = None  # None leaves the provider default
    seed: int | None = None  # forwarded where the provider supports it
    max_image_turns: int = 3  # most recent observations whose images stay in context
    keep_first_images: bool = True  # also keep the reset observation's images
    max_images_per_turn: int = 6
    max_retries: int = 4  # for transient provider errors
    backoff_s: float = 2.0
    max_backoff_s: float = 60.0
    reask_on_no_code: bool = True
    physics_dt_s: float = 0.002  # converts remaining physics steps to seconds in the budget line
    image_dir: str | None = None  # resolves ImageRef.path when ImageRef.array is missing

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Turn:
    observation_turn: int
    user_parts: tuple[Part, ...]
    # (assistant reply, follow-up user text or "") in order; a re-ask adds a second pair
    replies: list[tuple[str, str]] = field(default_factory=list)


class VLMPolicy:
    """Policy that asks a chat model for each cell."""

    def __init__(
        self,
        client: ChatClient,
        config: VLMConfig | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.client = client
        self.config = config or VLMConfig()
        self.name = f"vlm:{client.provider}:{client.model}"
        self.last_metadata: dict[str, Any] = {}
        self._sleep = sleep
        self._turns: list[_Turn] = []
        self._system = system_prompt("")
        self._is_reset = False

    @property
    def metadata(self) -> dict[str, Any]:
        """Static description; the runner records it once per episode."""
        return {
            "policy": self.name,
            "client": self.client.describe(),
            "config": self.config.to_dict(),
            "prompt_version": SYSTEM_PROMPT_VERSION,
            "prompt_sha256": SYSTEM_PROMPT_SHA256,
            "system_prompt_template": SYSTEM_PROMPT_TEMPLATE,
        }

    def reset(self, observation: Observation) -> None:
        self._turns = []
        self._system = system_prompt(observation.sdk_description)
        self.last_metadata = {}
        self._is_reset = True
        new_conversation = getattr(self.client, "new_conversation", None)
        if callable(new_conversation):
            new_conversation()

    def observation_parts(self, observation: Observation, *, first: bool) -> tuple[Part, ...]:
        """User message content for one observation; each image follows its camera tag."""
        config = self.config
        text = []
        if first:
            text += [
                f"# Task\n{observation.instruction}\n",
                "Initial observation (no cell has run yet).",
            ]
        else:
            text += [
                f"# Result of cell {observation.turn}",
                f"Cell status: {observation.cell_status}",
                "Feedback:\n" + (observation.feedback.strip() or "(no output)"),
            ]
        text.append("\n# Robot state\n" + format_robot_state(observation.robot_state))
        motion_s = observation.physics_steps_remaining * config.physics_dt_s
        text.append(
            f"\n# Budgets\nTurns remaining: {observation.turns_remaining}. "
            f"Motion budget remaining: {observation.physics_steps_remaining} physics steps "
            f"(~{motion_s:.1f} s of simulated motion)."
        )
        images = list(observation.images)[: config.max_images_per_turn]
        if images:
            text.append(f"\n# Images ({len(images)})")
        parts: list[Part] = [TextPart("\n".join(text))]
        for index, image in enumerate(images, 1):
            array, png = _image_data(image, config.image_dir)
            if array is None and png is None:
                parts.append(TextPart(_image_tag(image, index) + " (image data unavailable)"))
                continue
            parts.append(TextPart(_image_tag(image, index)))
            parts.append(ImagePart(camera=image.camera, label=image.label, array=array, png=png))
        dropped = len(observation.images) - len(images)
        if dropped > 0:
            parts.append(TextPart(f"({dropped} more image(s) not attached)"))
        if first:
            parts.append(TextPart("\nWrite your first cell."))
        elif observation.turns_remaining <= 1:
            parts.append(TextPart("\nThis is your last turn: finish, verify, then call done(...)."))
        else:
            parts.append(TextPart("\nWrite the next cell."))
        return tuple(parts)

    def build_messages(self) -> list[Message]:
        """Conversation for the next request, with the image history cap applied."""
        config = self.config
        n_turns = len(self._turns)
        keep = set(range(max(0, n_turns - config.max_image_turns), n_turns))
        if config.keep_first_images and n_turns:
            keep.add(0)
        messages: list[Message] = []
        for index, turn in enumerate(self._turns):
            parts: list[Part] = []
            for part in turn.user_parts:
                if isinstance(part, ImagePart) and index not in keep:
                    label = f" {part.label!r}" if part.label else ""
                    parts.append(
                        TextPart(
                            f"(image omitted to save context: camera {part.camera!r}{label} "
                            f"from the observation after cell {turn.observation_turn})"
                        )
                    )
                else:
                    parts.append(part)
            messages.append(Message("user", tuple(parts)))
            for reply, follow_up in turn.replies:
                messages.append(Message("assistant", (TextPart(reply),)))
                if follow_up:
                    messages.append(Message("user", (TextPart(follow_up),)))
        return messages

    def _complete(self, messages: list[Message]) -> tuple[ChatResponse, int]:
        config = self.config
        retries = 0
        while True:
            try:
                response = self.client.complete(
                    self._system,
                    messages,
                    max_tokens=config.max_tokens,
                    temperature=config.temperature,
                    seed=config.seed,
                )
                return response, retries
            except ProviderError as e:
                if not e.transient or retries >= config.max_retries:
                    e.retries = retries
                    raise
                self._sleep(min(config.max_backoff_s, config.backoff_s * 2**retries))
                retries += 1

    def act(self, observation: Observation) -> str | None:
        if not self._is_reset:
            self.reset(observation)
        first = not self._turns
        turn = _Turn(observation.turn, self.observation_parts(observation, first=first))
        self._turns.append(turn)
        attempts: list[dict[str, Any]] = []
        retries = 0
        n_attempts = 2 if self.config.reask_on_no_code else 1
        for attempt in range(n_attempts):
            messages = self.build_messages()
            n_images = sum(m.n_images() for m in messages)
            try:
                response, attempt_retries = self._complete(messages)
            except ProviderError as e:
                self.last_metadata = {
                    "provider_error": str(e),
                    "provider_error_status": e.status,
                    "retries": retries + e.retries,
                    "attempts": attempts,
                    **self._sampling_meta(),
                }
                raise
            retries += attempt_retries
            extraction = extract_code(response.text)
            raw = response.raw if isinstance(response.raw, dict) else {}
            attempts.append(
                {
                    "raw_text": response.text,
                    "usage": response.usage,
                    "latency_s": response.latency_s,
                    "stop_reason": response.stop_reason,
                    "extraction": extraction.meta(),
                    "n_images_sent": n_images,
                    "request_dir": raw.get("request_dir"),
                }
            )
            if extraction.code is not None:
                turn.replies.append((response.text, ""))
                break
            follow_up = NO_CODE_REASK if attempt + 1 < n_attempts else ""
            turn.replies.append((response.text or "(empty reply)", follow_up))
        code = extraction.code
        no_code = code is None
        if no_code:
            code = no_code_cell(f"stop_reason={response.stop_reason}")
        self.last_metadata = {
            "raw_text": response.text,
            "reasoning": response.text if no_code else extraction.reasoning,
            "provider_reasoning": response.reasoning,
            "code": code,
            "extraction": extraction.meta(),
            "no_code": no_code,
            "reasked": len(attempts) > 1,
            "usage": _sum_usage(attempts),
            "latency_s": sum(a["latency_s"] for a in attempts),
            "model": response.model_id or self.client.model,
            "stop_reason": response.stop_reason,
            "n_images_sent": n_images,
            "request_dir": attempts[-1]["request_dir"],
            "retries": retries,
            "attempts": attempts if len(attempts) > 1 else [],
            **self._sampling_meta(),
        }
        return code

    def _sampling_meta(self) -> dict[str, Any]:
        config = self.config
        return {
            "sampling": {
                "temperature": config.temperature,
                "max_tokens": config.max_tokens,
                "seed": config.seed,
            },
            "prompt_version": SYSTEM_PROMPT_VERSION,
            "prompt_sha256": SYSTEM_PROMPT_SHA256,
        }


def _sum_usage(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    total: dict[str, Any] = {}
    for attempt in attempts:
        for key, value in (attempt["usage"] or {}).items():
            if isinstance(value, (int, float)):
                total[key] = total.get(key, 0) + value
            else:
                total.setdefault(key, value)
    return total


_CONFIG_FIELDS = frozenset(VLMConfig.__dataclass_fields__)
_ENV_DEFAULTS: dict[str, tuple[str, type]] = {
    "temperature": ("VLM_TEMPERATURE", float),
    "max_tokens": ("VLM_MAX_TOKENS", int),
    "seed": ("VLM_SEED", int),
    "max_image_turns": ("VLM_MAX_IMAGE_TURNS", int),
}


def make_vlm_policy(spec_rest: str = "mock", **options: Any) -> VLMPolicy:
    """Build a VLMPolicy from the spec after ``vlm:`` (see abc_rl.adapters).

    Options are split between VLMConfig fields and adapter options; other keys
    are ignored. VLM_TEMPERATURE, VLM_MAX_TOKENS, VLM_SEED and
    VLM_MAX_IMAGE_TURNS set defaults for the matching fields.
    """
    from abc_rl.adapters import client_option_names, make_chat_client, parse_spec

    config_kwargs = {k: v for k, v in options.items() if k in _CONFIG_FIELDS and v is not None}
    for key, (variable, cast) in _ENV_DEFAULTS.items():
        if key not in config_kwargs and os.environ.get(variable):
            config_kwargs[key] = cast(os.environ[variable])
    adapter = parse_spec(spec_rest)[0]
    client_kwargs = {k: v for k, v in options.items() if k in client_option_names(adapter)}
    return VLMPolicy(make_chat_client(spec_rest, **client_kwargs), VLMConfig(**config_kwargs))


def _register() -> None:
    try:
        from abc_rl.runner import register_policy
    except ImportError as e:
        # The runner imports the simulator stack; the policy stays usable without it.
        print(f"vlm register_policy skipped reason={e!r}")
        return
    register_policy("vlm", make_vlm_policy, prefix=True)


_register()
