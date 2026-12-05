"""Lazy index over a teacher SFT set (``make_teacher_dataset.py rows`` output) for turn-by-turn review.

A set is a ``train.jsonl`` of rows whose ``messages`` column is a JSON string of OpenAI-style
messages, plus tag columns (task, rung, family, phase, ...). Rows are either one per turn
(contract v2: each row is the request of one turn and the teacher's reply) or one per episode
(contract c3: every turn in one row). Images are ``{"type": "image", "image": "<root>/images/
<episode>/images/<file>.png"}`` parts; an image the request did not carry is a text placeholder.

The index keeps byte offsets and tags only (an 11k-row, 200 MB set indexes in well under a second
and holds a few MB); a row is read from disk when an episode is opened. Sources: a local folder or
a Hugging Face dataset repo (``hf://<owner>/<repo>[@<revision>][/<subdir>]``) whose files are
fetched on first use and cached by ``huggingface_hub``.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Tag columns offered as filters when the set has them (first match order is display order).
FILTER_COLUMNS = (
    "rung",
    "family",
    "task",
    "phase",
    "perturbation",
    "origin",
    "state_bin",
    "offset_mode",
    "sdk_profile",
    "reading_source",
    "target_mode",
    "contract",
)
#: Columns kept in the index for every row (filters and the episode table).
_INDEX_COLUMNS = (*FILTER_COLUMNS, "episode", "turn", "row_kind", "seed", "redacted", "n_images")
#: Text parts Halo and the environment put where an image was dropped from a request.
DROPPED_IMAGE_TEXTS = (
    "(image omitted from older turns)",
    "(an earlier image, no longer shown)",
)
_IMAGE_REL = re.compile(r"(?:^|/)(images/[^/]+/images/[^/]+)$")
_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
_HUB_PREFIX = "hf://"


# --------------------------------------------------------------------------- sources
class Source:
    """Where a set's files live. ``path(rel)`` returns a local file path (downloading if needed)."""

    name: str

    def path(self, rel: str) -> Path | None:  # pragma: no cover - interface
        raise NotImplementedError

    def train_rel(self) -> str:
        for rel in ("sft/train.jsonl", "train.jsonl"):
            if self.exists(rel):
                return rel
        raise FileNotFoundError(f"{self.name}: no sft/train.jsonl or train.jsonl")

    def exists(self, rel: str) -> bool:  # pragma: no cover - interface
        raise NotImplementedError


class LocalSource(Source):
    def __init__(self, root: str | os.PathLike, name: str | None = None) -> None:
        self.root = Path(root).expanduser().resolve()
        self.name = name or self.root.name

    def exists(self, rel: str) -> bool:
        return (self.root / rel).is_file()

    def path(self, rel: str) -> Path | None:
        p = (self.root / rel).resolve()
        # Never read outside the set's folder, whatever a row's image path says.
        if self.root not in p.parents or not p.is_file():
            return None
        return p


class HubSource(Source):
    """A dataset repo on the Hub; files download on first use into the ``huggingface_hub`` cache."""

    def __init__(self, spec: str, name: str | None = None, token: str | None = None) -> None:
        body = spec[len(_HUB_PREFIX) :] if spec.startswith(_HUB_PREFIX) else spec
        parts = body.split("/")
        if len(parts) < 2:
            raise ValueError(f"Expected hf://<owner>/<repo>[@rev][/subdir], got {spec!r}")
        repo, _, revision = parts[1].partition("@")
        self.repo_id = f"{parts[0]}/{repo}"
        self.revision = revision or None
        self.subdir = "/".join(parts[2:]).strip("/")
        self.name = name or repo
        self._token = token
        self._files: set[str] | None = None
        self._lock = threading.Lock()

    def _rel(self, rel: str) -> str:
        return f"{self.subdir}/{rel}" if self.subdir else rel

    def _listing(self) -> set[str]:
        with self._lock:
            if self._files is None:
                from huggingface_hub import list_repo_files  # noqa: PLC0415

                self._files = set(
                    list_repo_files(
                        self.repo_id, repo_type="dataset", revision=self.revision, token=self._token
                    )
                )
            return self._files

    def exists(self, rel: str) -> bool:
        return self._rel(rel) in self._listing()

    def path(self, rel: str) -> Path | None:
        if ".." in Path(rel).parts or not self.exists(rel):
            return None
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        return Path(
            hf_hub_download(
                self.repo_id,
                self._rel(rel),
                repo_type="dataset",
                revision=self.revision,
                token=self._token,
            )
        )


def make_source(spec: str, name: str | None = None) -> Source:
    """``hf://owner/repo[@rev][/subdir]`` is a Hub dataset repo, anything else a local folder."""
    if spec.startswith(_HUB_PREFIX):
        return HubSource(spec, name, token=os.environ.get("HF_TOKEN") or None)
    return LocalSource(spec, name)


@dataclass(frozen=True)
class SetSpec:
    """One configured set: rows at ``spec``; ``images`` and ``episodes`` when they live elsewhere
    (a re-rendered row set that reuses another set's images, e.g. ``teacher-v4-c3``)."""

    name: str
    spec: str
    images: str | None = None
    episodes: str | None = None


def parse_sets(value: str) -> list[SetSpec]:
    """``name=spec[|images=spec][|episodes=spec];...`` (``ABC_SPACE_DATASETS``); a bare spec is
    named after its last path part."""
    out: list[SetSpec] = []
    for item in filter(None, (s.strip() for s in value.split(";"))):
        head, *options = [x.strip() for x in item.split("|")]
        name, sep, spec = head.partition("=")
        if not sep or spec.startswith("//"):
            spec = head
            name = (
                head[len(_HUB_PREFIX) :].split("/")[1].split("@")[0]
                if head.startswith(_HUB_PREFIX)
                else head.rstrip("/").rsplit("/", 1)[-1]
            )
        opts = dict(o.partition("=")[::2] for o in options)
        unknown = set(opts) - {"images", "episodes"}
        if unknown:
            raise ValueError(f"Unknown dataset option(s) {sorted(unknown)} in {item!r}")
        out.append(SetSpec(name.strip(), spec.strip(), opts.get("images"), opts.get("episodes")))
    return out


def open_set(spec: SetSpec) -> DatasetIndex:
    """The index of a configured set (reads the rows file once)."""
    return DatasetIndex(
        make_source(spec.spec, spec.name),
        image_source=make_source(spec.images) if spec.images else None,
        episodes_source=make_source(spec.episodes) if spec.episodes else None,
    )


# --------------------------------------------------------------------------- index
@dataclass(frozen=True)
class RowRef:
    offset: int
    length: int
    tags: dict[str, Any]


@dataclass
class EpisodeRef:
    episode: str
    rows: list[RowRef] = field(default_factory=list)

    @property
    def tags(self) -> dict[str, Any]:
        return self.rows[-1].tags

    @property
    def turns(self) -> int:
        return max(int(r.tags.get("turn") or 0) for r in self.rows)


class DatasetIndex:
    """Byte-offset index of one ``train.jsonl``; episodes group their rows by the ``episode`` tag."""

    def __init__(
        self,
        source: Source,
        *,
        image_source: Source | None = None,
        episodes_source: Source | None = None,
    ) -> None:
        self.source = source
        self.image_source = image_source
        self.episodes_source = episodes_source
        self.train_rel = source.train_rel()
        self.train_path = source.path(self.train_rel)
        if self.train_path is None:
            raise FileNotFoundError(f"{source.name}: {self.train_rel} could not be fetched")
        self.base_rel = str(Path(self.train_rel).parent) if "/" in self.train_rel else ""
        self.episodes: dict[str, EpisodeRef] = {}
        self.columns: set[str] = set()
        self.n_rows = 0
        self._build()
        self._outcomes: dict[str, dict[str, Any]] | None = None
        self._outcome_lock = threading.Lock()

    def _build(self) -> None:
        offset = 0
        with open(self.train_path, "rb") as fh:
            for line in fh:
                length = len(line)
                if line.strip():
                    row = json.loads(line)
                    self.columns.update(k for k in row if k != "messages")
                    tags = {k: row[k] for k in _INDEX_COLUMNS if k in row}
                    key = str(row.get("episode") or row.get("id") or self.n_rows)
                    tags["episode"] = key
                    self.episodes.setdefault(key, EpisodeRef(key)).rows.append(
                        RowRef(offset, length, tags)
                    )
                    self.n_rows += 1
                offset += length
        for ep in self.episodes.values():
            ep.rows.sort(key=lambda r: int(r.tags.get("turn") or 0))

    # ---------------------------------------------------------------- filters
    def filter_columns(self) -> list[str]:
        return [c for c in FILTER_COLUMNS if c in self.columns]

    def values(self, column: str) -> list[str]:
        seen = {str(ep.tags.get(column)) for ep in self.episodes.values() if column in ep.tags}
        return sorted(seen)

    def select(self, filters: dict[str, Iterable[str]] | None = None) -> list[EpisodeRef]:
        """Episodes whose (last row's) tags match every non-empty filter; ``phase`` matches any row."""
        active = {k: {str(v) for v in vs} for k, vs in (filters or {}).items() if vs}
        out = []
        for ep in self.episodes.values():
            ok = True
            for column, allowed in active.items():
                if column == "phase":
                    if not any(str(r.tags.get("phase")) in allowed for r in ep.rows):
                        ok = False
                elif str(ep.tags.get(column)) not in allowed:
                    ok = False
                if not ok:
                    break
            if ok:
                out.append(ep)
        return out

    # ---------------------------------------------------------------- rows
    def read_row(self, ref: RowRef) -> dict[str, Any]:
        with open(self.train_path, "rb") as fh:
            fh.seek(ref.offset)
            row = json.loads(fh.read(ref.length))
        if isinstance(row.get("messages"), str):
            row["messages"] = json.loads(row["messages"])
        return row

    def image_path(self, value: str) -> Path | None:
        """A row's image reference resolved inside this set (the generating host's root dropped)."""
        m = _IMAGE_REL.search(value.replace("\\", "/"))
        if m is None:
            return None
        if self.image_source is not None:
            return self.image_source.path(m.group(1))
        rel = f"{self.base_rel}/{m.group(1)}" if self.base_rel else m.group(1)
        return self.source.path(rel)

    def outcome(self, episode: str) -> dict[str, Any] | None:
        """The generator's record of the episode (``episodes.jsonl`` next to or above the rows)."""
        with self._outcome_lock:
            if self._outcomes is None:
                self._outcomes = {}
                src, rel = self.source, None
                parent = str(Path(self.base_rel).parent) if self.base_rel else ""
                for cand in (
                    f"{self.base_rel}/episodes.jsonl" if self.base_rel else "episodes.jsonl",
                    f"{parent}/episodes.jsonl" if parent not in ("", ".") else "episodes.jsonl",
                ):
                    if self.source.exists(cand):
                        rel = cand
                        break
                if self.episodes_source is not None and self.episodes_source.exists(
                    "episodes.jsonl"
                ):
                    src, rel = self.episodes_source, "episodes.jsonl"
                path = src.path(rel) if rel else None
                if path is not None:
                    with open(path, "rb") as fh:
                        for line in fh:
                            if line.strip():
                                rec = json.loads(line)
                                self._outcomes[str(rec.get("id"))] = _outcome_fields(rec)
        return self._outcomes.get(episode)

    def episode_view(self, episode: str) -> EpisodeView:
        ep = self.episodes[episode]
        rows = [self.read_row(r) for r in ep.rows]
        return build_episode_view(rows, self.image_path, self.outcome(episode))


def _outcome_fields(rec: dict[str, Any]) -> dict[str, Any]:
    s = rec.get("summary") or {}
    return {
        "terminal_reason": s.get("terminal_reason"),
        "success": s.get("settled_success", s.get("success")),
        "settled_reward": s.get("settled_reward"),
        "reset_reward": s.get("reset_reward"),
        "improvement": s.get("improvement"),
        "turns": s.get("turns"),
        "cell_statuses": s.get("cell_statuses"),
        "phases": rec.get("phases"),
        "events": rec.get("events"),
        "kept": rec.get("kept"),
        "keep_reason": rec.get("keep_reason") or rec.get("kind"),
    }


# --------------------------------------------------------------------------- episode view
@dataclass
class ImageSlot:
    """One image a user turn carried at rollout time."""

    label: str  # "[image: camera top, auto:after cell 2]" without brackets, or ""
    path: Path | None  # the file, when this request carried it and it resolves
    in_context: bool  # the request of the turn being viewed carried it


@dataclass
class TurnView:
    turn: int
    observation: (
        str  # the user turn this reply answers (task + state, or the previous cell's result)
    )
    images: list[ImageSlot]  # that user turn's images
    context: list[tuple[str, ImageSlot]]  # every image slot of the request: (where, slot)
    plan: str
    code: str | None
    phase: str | None
    result: str | None  # the next user turn's text: what this cell printed and the new state


@dataclass
class EpisodeView:
    system: str
    turns: list[TurnView]
    outcome: dict[str, Any] | None
    tags: dict[str, Any]


def split_reply(text: str) -> tuple[str, str | None]:
    """Plan text and the first ```python block (the cell), as the environment extracts it."""
    m = _CODE_BLOCK.search(text)
    if m is None:
        return text.strip(), None
    return text[: m.start()].strip(), m.group(1).rstrip()


def _user_parts(content: Any) -> tuple[str, list[tuple[str, str | None]]]:
    """A user message's text and its image slots as (label, image ref or None when dropped)."""
    if isinstance(content, str):
        return content, []
    texts: list[str] = []
    slots: list[tuple[str, str | None]] = []
    label = ""
    for part in content:
        kind = part.get("type")
        if kind == "text":
            t = part.get("text", "")
            if t.startswith("[image") and t.endswith("]"):
                label = t[1:-1]
            elif t in DROPPED_IMAGE_TEXTS:
                slots.append((label, None))
                label = ""
            else:
                texts.append(t)
        elif kind in ("image", "image_url"):
            ref = part.get("image") if kind == "image" else (part.get("image_url") or {}).get("url")
            slots.append((label, ref))
            label = ""
    return "\n".join(texts), slots


def build_episode_view(
    rows: list[dict[str, Any]],
    resolve: Any,
    outcome: dict[str, Any] | None = None,
) -> EpisodeView:
    """Turn-by-turn view of one episode from its rows.

    Turn ``k``'s request is the row whose ``k``-th assistant message is its last (per-turn rows),
    else the episode's fullest row (one row per episode): its images are what the model had in
    context at turn ``k``. Observations and results come from the fullest row.
    """
    by_turn: dict[int, dict[str, Any]] = {}
    for row in rows:
        n = sum(1 for m in row["messages"] if m.get("role") == "assistant")
        by_turn[n] = row
    full = by_turn[max(by_turn)]
    msgs = full["messages"]
    system = next((m["content"] for m in msgs if m.get("role") == "system"), "")
    if not isinstance(system, str):
        system = _user_parts(system)[0]
    assistant_idx = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
    turns: list[TurnView] = []
    for k, ai in enumerate(assistant_idx, start=1):
        request_row = by_turn.get(k)
        request = (
            request_row["messages"][: _nth_assistant(request_row["messages"], k)]
            if request_row
            else msgs[:ai]
        )
        context: list[tuple[str, ImageSlot]] = []
        last_slots: list[ImageSlot] = []
        user_no = 0
        for m in request:
            if m.get("role") != "user":
                continue
            _, slots = _user_parts(m.get("content"))
            where = "reset" if user_no == 0 else f"after cell {user_no}"
            user_no += 1
            turn_slots = []
            for label, ref in slots:
                path = (
                    resolve(ref) if isinstance(ref, str) and not ref.startswith("data:") else None
                )
                slot = ImageSlot(label, path, ref is not None)
                turn_slots.append(slot)
                context.append((where, slot))
            last_slots = turn_slots
        obs_text, _ = _user_parts(msgs[ai - 1].get("content"))
        plan, code = split_reply(_text(msgs[ai].get("content")))
        nxt = msgs[ai + 1] if ai + 1 < len(msgs) and msgs[ai + 1].get("role") == "user" else None
        turns.append(
            TurnView(
                turn=k,
                observation=obs_text,
                images=last_slots,
                context=context,
                plan=plan,
                code=code,
                phase=(request_row or full).get("phase") if request_row else None,
                result=_user_parts(nxt.get("content"))[0] if nxt else None,
            )
        )
    tags = {k: v for k, v in full.items() if k != "messages"}
    return EpisodeView(system=system, turns=turns, outcome=outcome, tags=tags)


def _nth_assistant(messages: list[dict[str, Any]], k: int) -> int:
    seen = 0
    for i, m in enumerate(messages):
        if m.get("role") == "assistant":
            seen += 1
            if seen == k:
                return i
    return len(messages)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(p.get("text", "") for p in content or [] if p.get("type") == "text")
