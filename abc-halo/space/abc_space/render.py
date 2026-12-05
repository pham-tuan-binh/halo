"""HTML for the episode views. Every text is escaped (model output is untrusted); images are inline
JPEG thumbnails, so a page needs no file route and stays light on a phone."""

from __future__ import annotations

import base64
import html
import io
from functools import lru_cache
from pathlib import Path
from typing import Any

from .dataset import EpisodeView, split_reply

CSS = """
.abc-ep {font-size: 14px; line-height: 1.45; max-width: 100%; overflow-wrap: anywhere;}
.abc-turn {border: 1px solid var(--border-color-primary, #ddd); border-radius: 8px; padding: 10px;
  margin: 10px 0; background: var(--background-fill-secondary, transparent);}
.abc-turn h4 {margin: 0 0 6px 0;}
.abc-ep pre {white-space: pre-wrap; word-break: break-word; font-size: 12.5px; max-height: 420px;
  overflow: auto; padding: 8px; border-radius: 6px; background: var(--code-background-fill, #f5f5f5);
  margin: 4px 0;}
.abc-imgs {display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0;}
.abc-imgs figure {margin: 0; flex: 1 1 220px; max-width: 360px;}
.abc-imgs img {width: 100%; height: auto; border-radius: 6px; display: block;}
.abc-imgs figcaption {font-size: 12px; opacity: .8;}
.abc-ctx {font-size: 12px; margin: 4px 0;}
.abc-chip {display: inline-block; padding: 1px 6px; margin: 2px 3px 2px 0; border-radius: 10px;
  border: 1px solid currentColor; font-size: 11.5px;}
.abc-chip.in {color: #15803d;} .abc-chip.out {color: #9ca3af; text-decoration: line-through;}
.abc-score {font-weight: 600;}
.abc-ep details summary {cursor: pointer;}
"""


def esc(text: Any) -> str:
    return html.escape("" if text is None else str(text))


@lru_cache(maxsize=512)
def thumb(path: str, width: int = 480) -> str:
    """A JPEG data URI of an image file, at most ``width`` px wide."""
    from PIL import Image  # noqa: PLC0415

    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width > width:
            im = im.resize((width, round(im.height * width / im.width)))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def figure(label: str, path: str | Path | None, note: str = "") -> str:
    if path is None:
        return f"<figure><figcaption>{esc(label)} (file missing)</figcaption></figure>"
    return (
        f'<figure><img alt="{esc(label)}" src="{thumb(str(path))}">'
        f"<figcaption>{esc(label)}{esc(note)}</figcaption></figure>"
    )


def code_block(code: str | None) -> str:
    if code is None:
        return "<p><em>No ```python block: nothing was executed.</em></p>"
    return f"<pre><code>{esc(code)}</code></pre>"


def outcome_line(outcome: dict[str, Any] | None) -> str:
    if not outcome:
        return ""
    keys = ("terminal_reason", "success", "improvement", "settled_reward", "reset_reward", "turns")
    parts = [f"{k}: <b>{esc(outcome[k])}</b>" for k in keys if outcome.get(k) is not None]
    if outcome.get("phases"):
        parts.append("phases: " + esc(" → ".join(map(str, outcome["phases"]))))
    return '<p class="abc-score">' + " · ".join(parts) + "</p>"


def episode_html(view: EpisodeView, title: str = "") -> str:
    """The dataset tab's episode: per turn the observation, the images, the context marks, the
    plan, the cell and the cell's result."""
    tags = view.tags
    head = " · ".join(
        f"{k}: {esc(tags[k])}"
        for k in ("task", "seed", "perturbation", "sdk_profile", "origin", "state_bin", "contract")
        if tags.get(k) is not None
    )
    out = [f'<div class="abc-ep"><h3>{esc(title)}</h3><p>{head}</p>', outcome_line(view.outcome)]
    out.append(f"<details><summary>System prompt</summary><pre>{esc(view.system)}</pre></details>")
    for t in view.turns:
        chips = "".join(
            f'<span class="abc-chip {"in" if s.in_context else "out"}" title="'
            f'{"in the request" if s.in_context else "dropped from the request"}">'
            f"{esc(where)}: {esc(s.label.removeprefix('image: ') or 'image')}</span>"
            for where, s in t.context
        )
        n_in = sum(1 for _, s in t.context if s.in_context)
        imgs = "".join(
            figure(s.label.removeprefix("image: "), s.path if s.in_context else None)
            for s in t.images
        )
        phase = f" <small>phase {esc(t.phase)}</small>" if t.phase else ""
        out.append(
            f'<div class="abc-turn"><h4>Turn {t.turn}{phase}</h4>'
            f"<details><summary>Observation the reply answers</summary><pre>{esc(t.observation)}</pre></details>"
            f'<div class="abc-imgs">{imgs}</div>'
            f'<div class="abc-ctx">Images in the model\'s context at this turn: {n_in} of {len(t.context)} '
            f"(green = in the request, struck = dropped){chips and '<br>' + chips}</div>"
            f"<p><b>Plan.</b> {esc(t.plan)}</p>{code_block(t.code)}"
            + (
                f"<details><summary>Result of this cell</summary><pre>{esc(t.result)}</pre></details>"
                if t.result
                else "<p><em>Last turn: the result is the episode outcome above.</em></p>"
            )
            + "</div>"
        )
    out.append("</div>")
    return "".join(out)


class LiveTranscript:
    """Accumulates live-episode events into the page shown while the episode runs."""

    def __init__(self, title: str) -> None:
        self.title = title
        self.system = ""
        self.blocks: list[str] = []
        self.pending_context = ""
        self.status = "starting…"
        self.isolation = ""

    def add(self, event: dict[str, Any]) -> None:
        kind = event["kind"]
        if kind == "reset":
            self.system = event.get("system") or ""
            abc = event.get("abc") or {}
            self.status = f"reset done: {abc.get('task')} seed {abc.get('seed')}, prompt {abc.get('prompt_version')}"
            iso = event.get("isolation") or {}
            self.isolation = f"sandbox {iso.get('sandbox')}, Landlock ABI {iso.get('landlock_abi')}"
            self.blocks.append(self._observation("Task and first view", event))
        elif kind == "request":
            self.pending_context = f"images in the request: {event['images_in_context']}" + (
                f", {event['images_dropped']} dropped" if event.get("images_dropped") else ""
            )
            self.status = f"turn {event['turn']}: waiting for the reply…"
        elif kind == "reply":
            plan, code = split_reply(event.get("text") or "")
            meta = f"{event.get('latency_s')} s"
            if event.get("finish_reason") not in (None, "stop"):
                meta += f", finish_reason {event['finish_reason']}"
            self.blocks.append(
                f'<div class="abc-turn"><h4>Turn {event["turn"]}: reply</h4>'
                f'<div class="abc-ctx">{esc(self.pending_context)} · {esc(meta)}</div>'
                f"<p><b>Plan.</b> {esc(plan)}</p>{code_block(code)}</div>"
            )
            self.status = f"turn {event['turn']}: running the cell in the simulator…"
        elif kind == "result":
            self.blocks.append(
                self._observation(f"Result of cell {event['turn']} ({event.get('status')})", event)
            )
            self.status = f"turn {event['turn']} done"
        elif kind == "final":
            self.status = "finished"
        elif kind == "error":
            self.status = "failed"
            self.blocks.append(
                f'<div class="abc-turn"><b>Error.</b> <pre>{esc(event["message"])}</pre></div>'
            )

    @staticmethod
    def _observation(heading: str, event: dict[str, Any]) -> str:
        imgs = "".join(
            figure(label.removeprefix("image: "), path) for label, path in event.get("images") or []
        )
        return (
            f'<div class="abc-turn"><h4>{esc(heading)}</h4><div class="abc-imgs">{imgs}</div>'
            f"<details><summary>Text the model receives</summary><pre>{esc(event.get('text'))}</pre></details></div>"
        )

    def html(self) -> str:
        sys = (
            f"<details><summary>System prompt</summary><pre>{esc(self.system)}</pre></details>"
            if self.system
            else ""
        )
        iso = (
            f'<p class="abc-ctx">Cell isolation: {esc(self.isolation)}</p>'
            if self.isolation
            else ""
        )
        return (
            f'<div class="abc-ep"><h3>{esc(self.title)}</h3>{iso}{sys}{"".join(self.blocks)}</div>'
        )


def final_markdown(event: dict[str, Any], recorded: dict[str, Any] | None = None) -> str:
    if event["kind"] == "error":
        hint = (
            " Some scenes are rejected at reset for some seeds: try another seed."
            if "Reset failed" in event["message"]
            else ""
        )
        return f"**Episode failed:** `{event['message']}`{hint}"
    o = event.get("outcome") or {}
    lines = [
        f"**Score (improvement over reset): {o.get('improvement', 0):.3f}** · success: **{o.get('success')}** "
        f"· ended: {o.get('terminal_reason')} · turns: {event.get('turns')} · wall: {event.get('wall_s')} s",
        f"Native reward {o.get('native_reward')} (reset {o.get('reset_reward')}) · cells {o.get('cells')} "
        f"· physics steps {o.get('physics_steps')}",
    ]
    if o.get("handover_verdict") is not None:
        lines.append(f"Handover diagnostics verdict: **{o['handover_verdict']}**")
    if event.get("stopped"):
        lines.append(f"Stopped early: {event['stopped']}")
    if event.get("invalid"):
        lines.append(f"Invalid episode: {event.get('invalid_reason')}")
    if recorded:
        lines.append(
            f"Recorded in the eval: score {recorded.get('objective')}, success {recorded.get('success')}, "
            f"turns {recorded.get('turns')}"
        )
    return "  \n".join(lines)
