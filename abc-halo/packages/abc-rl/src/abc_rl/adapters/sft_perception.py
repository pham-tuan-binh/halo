"""Perception rows: single-turn questions about the top image, answered with the true readings.

Each row is the request ``AbcCodeEnvironment`` sends before some turn of a recorded
teacher episode (system prompt, and that turn's observation with its images, exactly
as at rollout time), followed by one question appended to that observation and an
assistant reply that states only what the image shows. The answers come from the
per-image truth the teacher recorded at render time (``abc_rl.teacher.truth``): the
named target's position, each gripper's grasp point, the target's offset from a
gripper, which half of the table it is on, its long-axis angle, whether a gripper
holds it, how the gripper moved between two images of the observation, and
negatives that name an object absent from the scene. Image positions use the 0-1000
image coordinates of the ``minimal_v2`` profiles. Halo trains only the reply.

``blind_baseline`` reports what a prior-only answer scores (the dataset mean for
positions and offsets, the majority for yes/no and halves), so a model's accuracy on
these rows can be read against a guess that never looks.
"""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .sft_abc_code import episode_tags, episode_views, reset_view

QUESTION_KINDS = (
    "target",
    "object",
    "grippers",
    "offset",
    "half",
    "angle",
    "held",
    "moved",
    "absent",
)
_COORDS = "Give image coordinates (x, y), each 0-1000, x from the left edge, y from the top."
#: Teacher phases whose observation is a check state (hover, close range, over the goal).
CHECK_PHASES = ("check", "low", "carry_check")
#: The target counts as hidden under a gripper this close (W, horizontal), as in the teacher.
OCCLUDED_M = 0.05
_INTRO = (
    "Before writing any code, answer from the images only; no cell runs for this answer. ",
    "Look first, code later. Answer from the images only: ",
    "Perception check (answer in words, no code): ",
)


def _cap(text: str) -> str:
    return text[0].upper() + text[1:]


def _image_parts(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message["content"]
    return [] if isinstance(content, str) else [p for p in content if p.get("type") == "image"]


def _time_of(episode: dict[str, Any]) -> dict[str, float]:
    """Trace image path -> render time, over every observation of the episode."""
    out = {}
    records = [episode["reset"]["observation"]] + [t["observation_after"] for t in episode["turns"]]
    for rec in records:
        for im in rec.get("images") or []:
            if im.get("path"):
                out[im["path"]] = float(im.get("time_s", 0.0))
    return out


def _in_view(uv: Sequence[int]) -> bool:
    return 0 <= uv[0] <= 1000 and 0 <= uv[1] <= 1000


def _words(d: Sequence[int]) -> str:
    h = f"{abs(d[0])} {'right' if d[0] > 0 else 'left'}" if d[0] else "0 sideways"
    v = f"{abs(d[1])} {'down' if d[1] > 0 else 'up'}" if d[1] else "0 up or down"
    return f"{h}, {v}"


def is_target_hidden(target: dict[str, Any] | None) -> bool:
    """The target lies within ``OCCLUDED_M`` of a grasp point and is not held (older truths: never)."""
    if target is None or target.get("held_by"):
        return False
    return min((target.get("tool_dist_m") or {}).values(), default=1.0) < OCCLUDED_M


def _qa(kind: str, truths: list[dict[str, Any]], rng: random.Random, absent: list[str]):
    """(question, answer, label) for one question kind, or None when it does not apply."""
    last = truths[-1]
    t = last["target"]
    if t is None and kind in ("target", "offset", "half", "angle", "held"):
        return None
    if kind in ("target", "offset", "angle") and is_target_hidden(t):
        return None  # taught behaviour: keep the reading from the earlier separated view
    d = t["designator"] if t is not None else ""
    if kind == "target":
        q = f"Where is {d} in the last image? {_COORDS}"
        return q, f"{_cap(d)} is at ({t['uv'][0]}, {t['uv'][1]}) in the last image.", list(t["uv"])
    if kind == "object":
        if not last["objects"]:
            return None
        o = rng.choice(last["objects"])
        q = f"Where is {o['label']} in the last image? {_COORDS}"
        return q, f"{_cap(o['label'])} is at ({o['uv'][0]}, {o['uv'][1]}).", list(o["uv"])
    if kind == "grippers":
        tl, tr = last["tools"]["left"], last["tools"]["right"]
        q = f"Where are the grasp points (between the finger pads) of the left and right grippers in the last image? {_COORDS}"

        def say(name: str, uv: Sequence[int]) -> str:
            return (
                f"the {name} gripper's grasp point is at ({uv[0]}, {uv[1]})"
                if _in_view(uv)
                else f"the {name} gripper's grasp point is outside the image"
            )

        return q, _cap(f"{say('left', tl)}; {say('right', tr)}."), [*tl, *tr]
    if kind == "offset":
        arm = rng.choice(["left", "right"])
        tool = last["tools"][arm]
        if not _in_view(tool):
            return None
        dx, dy = t["uv"][0] - tool[0], t["uv"][1] - tool[1]
        q = f"In the last image, where is {d} relative to the {arm} gripper's grasp point (target minus gripper, in image coordinates)?"
        return q, f"({dx}, {dy}): {d} is {_words((dx, dy))} of the {arm} grasp point.", [dx, dy]
    if kind == "half":
        q = f"Which half of the table is {d} on, the robot's left or the robot's right?"
        return q, f"The robot's {t['half']} half.", t["half"]
    if kind == "angle":
        if t["angle_deg"] is None:
            return None
        a = int(round(t["angle_deg"])) % 180
        q = f"At what angle does the long axis of {d} lie in the last image, in degrees from the image's horizontal, counter-clockwise (0-180)?"
        return q, f"About {a} degrees.", a
    if kind == "held":
        if t.get("named_by_hold"):
            return None  # "the bottle in the right gripper" answers itself
        arm = (
            rng.choice(t["held_by"])
            if t["held_by"] and rng.random() < 0.7
            else rng.choice(["left", "right"])
        )
        yes = arm in t["held_by"]
        q = f"Is the {arm} gripper holding {d} right now?"
        return (
            q,
            ("Yes, it is between the " + arm + " gripper's fingers.") if yes else "No.",
            "yes" if yes else "no",
        )
    if kind == "moved":
        if len(truths) < 2:
            return None
        moves = {
            a: np.subtract(truths[-1]["tools"][a], truths[0]["tools"][a]) for a in ("left", "right")
        }
        arm = max(moves, key=lambda a: float(np.hypot(*moves[a])))
        if float(np.hypot(*moves[arm])) < 5 or not (
            _in_view(truths[0]["tools"][arm]) and _in_view(truths[-1]["tools"][arm])
        ):
            return None
        dx, dy = (int(v) for v in moves[arm])
        q = f"Between the first and the last image of this observation, how far and in which direction did the {arm} gripper's grasp point move in the image (image coordinates)?"
        return q, f"({dx}, {dy}): {_words((dx, dy))}.", [dx, dy]
    if kind == "absent":
        pool = [a for a in absent if a not in last["labels"]]
        if not pool:
            return None
        name = rng.choice(pool)
        q = f"Where is {name} in the last image? {_COORDS}"
        return q, f"I do not see {name} in this image; it is not visible.", "absent"
    raise ValueError(f"Expected a kind in {list(QUESTION_KINDS)}, got {kind!r}")


#: Relative frequencies; rare kinds are asked whenever they apply.
_WEIGHTS = {
    "target": 3,
    "object": 2,
    "grippers": 3,
    "offset": 3,
    "half": 1,
    "angle": 2,
    "held": 1,
    "moved": 2,
    "absent": 1,
}


def perception_rows(
    run_dir: str | Path,
    *,
    environment_kwargs: dict[str, Any],
    max_turns: int,
    image_prefix: str,
    per_turn: int,
    absent_pool: dict[str, list[str]] | list[str],
    seed: int,
    kinds: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Question rows from every turn's observation of one recorded episode.

    ``kinds`` restricts the question kinds; check-state observations get one more question,
    weighted toward the target and the grasp points."""
    allowed = list(kinds or QUESTION_KINDS)
    unknown = sorted(set(allowed) - set(QUESTION_KINDS))
    if unknown:
        raise ValueError(f"Expected kinds in {list(QUESTION_KINDS)}, got {unknown}")
    run_dir = Path(run_dir)
    episode = json.loads((run_dir / "episode.json").read_text())
    tags = episode_tags(episode)
    times = _time_of(episode)
    rng = random.Random(f"{seed}:{run_dir.name}")
    rows, used_all = [], set()
    if episode.get("state_truth"):
        # A restored reset state: one observation, the reset view, labelled at render time.
        messages, _ = reset_view(
            run_dir,
            environment_kwargs=environment_kwargs,
            max_turns=max_turns,
            image_prefix=image_prefix,
        )
        meta = {"policy_output": {"teacher": {"image_truth": episode["state_truth"]}}}
        views: Any = [(0, meta, messages, [])]
    else:
        views = episode_views(
            run_dir,
            environment_kwargs=environment_kwargs,
            max_turns=max_turns,
            image_prefix=image_prefix,
        )
    for k, turn, messages, _used in views:
        truth = {
            float(x["time_s"]): x
            for x in ((turn.get("policy_output") or {}).get("teacher") or {}).get("image_truth")
            or []
        }
        user = messages[-1]
        parts = _image_parts(user)
        rels = [p["image"].split(f"{image_prefix}/", 1)[-1] for p in parts]
        truths = [truth.get(times.get(r, -1.0)) for r in rels]
        if not parts or any(x is None for x in truths):
            continue
        phase = ((turn.get("policy_output") or {}).get("teacher") or {}).get("phase")
        at_check = phase in CHECK_PHASES
        pool = [x for x in _WEIGHTS if x in allowed]
        weights = dict(_WEIGHTS)
        if at_check:
            weights["target"] = weights["grippers"] = 8
        if len(truths) >= 2:
            weights["moved"] = 6  # a probe observation: the gripper's motion is visible
        if (truths[-1]["target"] or {}).get("held_by"):
            weights["held"] = 8  # few states hold the target; ask whenever one does
        chosen: list[str] = []
        while len(chosen) < per_turn + at_check and pool:
            kind = rng.choices(pool, weights=[weights[x] for x in pool])[0]
            pool.remove(kind)
            pool = (
                absent_pool.get(_scene(episode), [])
                if isinstance(absent_pool, dict)
                else absent_pool
            )
            qa = _qa(kind, truths, rng, pool)
            if qa is None:
                continue
            chosen.append(kind)
            q, a, label = qa
            content = [*user["content"], {"type": "text", "text": rng.choice(_INTRO) + q}]
            convo = [
                messages[0],
                {"role": "user", "content": content},
                {"role": "assistant", "content": a},
            ]
            used_all |= set(rels)
            rows.append(
                {
                    "messages": json.dumps(convo),
                    "id": f"{run_dir.name}-t{k + 1:02d}-{kind}",
                    "episode": run_dir.name,
                    "task": episode["task"],
                    "seed": int(episode["seed"]),
                    "turn": k + 1,
                    "row_kind": "perception",
                    "source": "reset_state" if episode.get("state_truth") else "teacher_episode",
                    "question": kind,
                    "phase": phase,
                    "label": json.dumps(label),
                    **{**tags, "reading_source": "true", "noise_scale": 0.0},
                    "n_assistant": 1,
                    "n_images": len(parts),
                }
            )
    return rows, used_all


def _scene(episode: dict[str, Any]) -> str:
    """The scene an episode is set in: its task without the rung (``spell.reach`` -> ``spell``)."""
    return str(episode.get("task", "")).split(".")[0]


def label_pool(episodes: Sequence[dict[str, Any]]) -> dict[str, list[str]]:
    """Every object name seen in each scene's truths: an "absent" question names an object of the
    same kind of scene, never one that cannot be there (a bin's bottle in a scene with no bin)."""
    names: dict[str, set[str]] = defaultdict(set)
    for ep in episodes:
        for t in ep.get("turns") or []:
            for x in ((t.get("policy_output") or {}).get("teacher") or {}).get("image_truth") or []:
                names[_scene(ep)].update(x.get("labels") or [])
    return {k: sorted(v) for k, v in sorted(names.items())}


def blind_baseline(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """What a prior-only answer scores per question kind (mean answer, or the majority)."""
    by: dict[str, list[Any]] = defaultdict(list)
    for r in rows:
        label = json.loads(r["label"])
        by[r["question"]].append(label)
        if r["question"] in ("object", "target", "absent"):
            # Same question form: is the named object there at all?
            by["presence"].append("absent" if label == "absent" else "present")
    out = {}
    for kind, labels in sorted(by.items()):
        if isinstance(labels[0], list):
            a = np.asarray(labels, float)
            mean = a.mean(axis=0)
            err = np.linalg.norm((a - mean).reshape(len(a), -1, 2), axis=2).mean(axis=1)
            out[kind] = {
                "n": len(labels),
                "blind_answer": [round(float(v)) for v in mean],
                "blind_mean_error_units": round(float(err.mean()), 1),
                "blind_within_30_units": round(float((err <= 30).mean()), 3),
                "label_std_units": [round(float(v), 1) for v in a.std(axis=0)],
            }
        elif isinstance(labels[0], (int, float)):
            a = np.asarray(labels, float)
            med = float(np.median(a))
            diff = np.abs((a - med + 90) % 180 - 90)
            out[kind] = {
                "n": len(labels),
                "blind_answer": round(med),
                "blind_mean_error_deg": round(float(diff.mean()), 1),
                "blind_within_15_deg": round(float((diff <= 15).mean()), 3),
            }
        else:
            c = Counter(labels)
            top, count = c.most_common(1)[0]
            out[kind] = {
                "n": len(labels),
                "blind_answer": top,
                "blind_accuracy": round(count / len(labels), 3),
                "classes": dict(c),
            }
    return out


def _perception_job(job: tuple[str, str, str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Worker: one episode's perception rows, its images copied under ``<out_dir>/images``."""
    run_dir, out_dir, root, kw = Path(job[0]), Path(job[1]), job[2], job[3]
    prefix = f"images/{run_dir.name}"
    rows, used = perception_rows(run_dir, image_prefix=f"{root}/{prefix}", **kw)
    for rel in used:
        target = out_dir / prefix / rel
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(run_dir / rel, target)
    return rows


def write_perception(
    run_dirs: Sequence[str | Path],
    out_dir: str | Path,
    *,
    environment_kwargs: dict[str, Any],
    max_turns: int,
    per_turn: int = 2,
    seed: int = 0,
    image_root: str | None = None,
    file_name: str = "perception.jsonl",
    kinds: Sequence[str] | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Write perception rows (and the images they use) next to the episode rows; ``workers``
    processes replay episodes in parallel, rows in the order of ``run_dirs``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = image_root or str(out_dir.resolve())
    episodes = [json.loads((Path(d) / "episode.json").read_text()) for d in run_dirs]
    pool = label_pool(episodes)
    rows_all: list[dict[str, Any]] = []
    shared = {
        "environment_kwargs": environment_kwargs,
        "max_turns": max_turns,
        "per_turn": per_turn,
        "absent_pool": pool,
        "seed": seed,
        "kinds": list(kinds) if kinds else None,
    }
    jobs = [(str(d), str(out_dir), root, shared) for d in run_dirs]
    with open(out_dir / file_name, "w") as f, ProcessPoolExecutor(max(1, workers)) as ex:
        for rows in ex.map(_perception_job, jobs, chunksize=4):
            for row in rows:
                f.write(json.dumps(row) + "\n")
            rows_all += rows
    return {
        "rows": len(rows_all),
        "episodes": len(run_dirs),
        "by_question": dict(Counter(r["question"] for r in rows_all)),
        "at_check_state": sum(r["phase"] in CHECK_PHASES for r in rows_all),
        "by_profile": dict(Counter(r["sdk_profile"] for r in rows_all)),
        "by_perturbation": dict(Counter(str(r["perturbation"]) for r in rows_all)),
        "absent_label_pool": len(pool),
        "blind_baseline": blind_baseline(rows_all),
    }
