#!/usr/bin/env python
"""Probe requests: every variant of every probe state, as chat messages with image file paths.

    python abc-halo/baseline-sample/percept/build_requests.py --states <dir> --contract abc-halo/configs/grpo-pilot-9b-reach.yaml

Needs Halo importable (the ``abc-halo`` container or ``abc-halo/.venv-halo``). For each scene of ``states.py``, the
request the deployment environment sends before the teacher's first check turn is rebuilt by replaying the scene's
trace through ``AbcCodeEnvironment`` (as teacher rows are built). For each probe state the last observation is made
to show that state: its top image replaced, the acting arm's pose in the robot-state block and the last logged pose
of the printed sighting list set to the state's pose.

Variants (``variant`` field), single turn ("q", the perception rows' form: system prompt + the last observation +
one appended question) or in the episode ("h", the whole history; the model writes its check cell):
  q-off        offset question, top 640x480                 q-tgt / q-grip   absolute target / grasp-point questions
  q-off-hi     offset, top 1280x960 (and q-tgt-hi, q-grip-hi)
  q-off-crop   offset, crop of the 1280x960 view around the grasp point (1/3 of the frame) resized to 640x480;
               -s: the crop box stated, answer in full-view coordinates; -u: not stated, answer in the crop's own
  q-off-croplo the same crop cut from the 640x480 view (no new detail, only zoom), box stated
  q-off-wrist  offset in the acting wrist camera's own image coordinates
  q-off-both   offset in the top view, with the wrist image shown before it
  h-full       history as recorded                           h-redact  earlier image coordinates replaced by (?, ?)
  h-prev       h-full with the current image replaced by the previous observation's top image
  h-donor      h-full with the current image replaced by another scene's state at the same hover band
  h-tgt / h-grip       h-full plus an appended absolute question (target / grasp points)
  h-grip-prev  h-grip on the previous image
Writes ``<states>/requests.jsonl``: one line per request with its truth, and the crops under each scene.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

_INTRO = "Look first, code later. Answer from the images only: "
_COORDS = "Give image coordinates (x, y), each 0-1000, x from the left edge, y from the top."
_PAIR_INT = re.compile(r"\((\s*-?\d{1,4}\s*),(\s*-?\d{1,4}\s*)\)")
_CROP = 1.0 / 3.0


def _replay_request(scene_dir: Path, env_kwargs: dict[str, Any], max_turns: int) -> list[dict[str, Any]]:
    """The request before the turn after the last recorded one (image parts as absolute file paths)."""
    from abc_rl.adapters.sft_abc_code import _parts, build_replay_environment  # noqa: PLC0415

    run_dir = scene_dir / "trace"
    episode = json.loads((run_dir / "episode.json").read_text())
    env = build_replay_environment(env_kwargs, max_turns, run_dir, episode)
    ctx = {
        "task": episode["task"],
        "seed": episode["seed"],
        "perturbation": (episode.get("options") or {}).get("perturbation"),
        "sdk_profile": (episode.get("env_config") or {}).get("sdk_profile") or env.sdk_profile,
    }
    ids, steps = env.reset([episode["instruction"]], [ctx])
    eid, step = ids[0], steps[0]
    try:
        for turn in episode["turns"]:
            step = env.step([eid], [turn["policy_output"]["raw_text"]])[0]
        images = env._abc_episodes[env._trajectories[eid].info["abc_episode"]].env.images
        out = []
        for m in step.observation:
            content, _ = _parts(m["content"], images, str(run_dir.resolve()))
            out.append({"role": m["role"], "content": content})
        return out
    finally:
        env.cleanup([eid])
        env.close()


def _fmt(v: float, nd: int) -> str:
    return f"{v:.{nd}f}"


def _patch_state(messages: list[dict], arm: str, teacher_tool: list[float], st: dict, image: str) -> list[dict]:
    """The last observation showing probe state ``st``: image, robot-state line, last printed pose."""
    out = copy.deepcopy(messages)
    content = out[-1]["content"]
    idx = [i for i, p in enumerate(content) if p.get("type") == "image"]
    content[idx[-1]]["image"] = image
    pos = ", ".join(_fmt(v, 3) for v in st["tool"])
    quat = ", ".join(_fmt(v, 3) for v in st["quat"])
    old = "(" + ", ".join(repr(round(v, 4)) for v in teacher_tool) + ")"
    new = "(" + ", ".join(repr(round(v, 4)) for v in st["tool"]) + ")"
    hits = 0
    for p in content:
        if p.get("type") != "text":
            continue
        text, n = re.subn(
            rf"(- {arm} arm: tool position \[)[^\]]*(\] m, quat \(w,x,y,z\) \[)[^\]]*(\])",
            lambda m: f"{m.group(1)}{pos}{m.group(2)}{quat}{m.group(3)}",
            p["text"],
        )
        hits += n
        if old in text:
            text = text[::-1].replace(old[::-1], new[::-1], 1)[::-1]  # the last occurrence
        p["text"] = text
    if hits != 1:
        raise ValueError(f"Expected one robot-state line for the {arm} arm, found {hits}")
    return out


def _images(messages: list[dict]) -> list[str]:
    return [p["image"] for m in messages if isinstance(m["content"], list) for p in m["content"] if p.get("type") == "image"]


def _set_last_image(messages: list[dict], image: str, label: str | None = None) -> list[dict]:
    out = copy.deepcopy(messages)
    content = out[-1]["content"]
    i = [k for k, p in enumerate(content) if p.get("type") == "image"][-1]
    content[i]["image"] = image
    if label is not None and i > 0 and content[i - 1].get("type") == "text":
        content[i - 1]["text"] = re.sub(r"\[image: [^\]]*\]\s*$", f"[image: {label}]", content[i - 1]["text"])
    return out


def _single_turn(messages: list[dict], question: str) -> list[dict]:
    user = messages[-1]
    return [messages[0], {"role": "user", "content": [*user["content"], {"type": "text", "text": _INTRO + question}]}]


def _with_question(messages: list[dict], question: str) -> list[dict]:
    out = copy.deepcopy(messages)
    out[-1]["content"].append({"type": "text", "text": _INTRO + question})
    return out


def _redact(messages: list[dict]) -> list[dict]:
    """Earlier image coordinates (integer pairs in assistant turns) replaced by (?, ?)."""
    out = copy.deepcopy(messages)
    for m in out:
        if m["role"] != "assistant":
            continue
        if isinstance(m["content"], str):
            m["content"] = _PAIR_INT.sub("(?, ?)", m["content"])
        else:
            for p in m["content"]:
                if p.get("type") == "text":
                    p["text"] = _PAIR_INT.sub("(?, ?)", p["text"])
    return out


def _crop(src: Path, uv: list[int], dst: Path, jitter: random.Random) -> list[int]:
    """Crop of 1/3 of the frame around ``uv`` (grid units, jittered) resized to 640x480; returns the box in grid units."""
    im = Image.open(src)
    w, h = im.size
    cx = min(max(uv[0] + jitter.uniform(-60, 60), 500 * _CROP), 1000 - 500 * _CROP)
    cy = min(max(uv[1] + jitter.uniform(-60, 60), 500 * _CROP), 1000 - 500 * _CROP)
    box = [round(cx - 500 * _CROP), round(cy - 500 * _CROP), round(cx + 500 * _CROP), round(cy + 500 * _CROP)]
    px = (box[0] * w / 1000, box[1] * h / 1000, box[2] * w / 1000, box[3] * h / 1000)
    im.crop(px).resize((640, 480), Image.BICUBIC).save(dst)
    return box


def build(states: Path, contract: Path) -> None:
    cfg = yaml.safe_load(contract.read_text())
    env_kwargs = dict(cfg["environment_kwargs"])
    env_kwargs.pop("max_length_cutoff_recoveries", None)
    max_turns = int(cfg["max_turns"])
    scenes = []
    for d in sorted((states / "scenes").iterdir()):
        f = d / "scene.json"
        if f.exists():
            s = json.loads(f.read_text())
            if s.get("states") and s.get("check_turn"):
                scenes.append((d, s))
    by_hover: dict[str, list[tuple[Path, dict]]] = {}
    for d, s in scenes:
        for st in s["states"]:
            by_hover.setdefault(st["hover"], []).append((d, st))
    n = 0
    with open(states / "requests.jsonl", "w") as f:
        for d, s in scenes:
            try:
                base = _replay_request(d, env_kwargs, max_turns)
            except Exception as e:  # a trace that does not replay is skipped and counted
                print(f"replay_failed scene={d.name} {type(e).__name__}: {e}", flush=True)
                continue
            prev_image = _images(base)[-2] if len(_images(base)) >= 2 else None
            arm, des = s["arm"], s["designator"]
            rng = random.Random(f"percept-req:{d.name}")
            q_off = (
                f"In the last image, where is {des} relative to the {arm} gripper's grasp point "
                "(target minus gripper, in image coordinates)?"
            )
            q_tgt = f"Where is {des} in the last image? {_COORDS}"
            q_grip = (
                "Where are the grasp points (between the finger pads) of the left and right grippers in the last "
                f"image? {_COORDS}"
            )
            for st in s["states"]:
                top = str((d / f"{st['state']}-top.png").resolve())
                hi = str((d / f"{st['state']}-top1280.png").resolve())
                wrist = str((d / f"{st['state']}-wrist.png").resolve())
                msgs = _patch_state(base, arm, s["teacher_tool"], st, top)
                truth = st["truth"]
                common = {"scene": d.name, "state": st["state"], "arm": arm, "hover": st["hover"],
                          "dist_cm": st["dist_cm"], "visible_share": st["visible_share"],
                          "top_centre_visible": st["top_centre_visible"], "truth": truth}

                def emit(variant: str, messages: list[dict], ask: str, **extra: Any) -> None:
                    nonlocal n
                    f.write(json.dumps({**common, "variant": variant, "ask": ask, **extra, "messages": messages}) + "\n")
                    n += 1

                emit("q-off", _single_turn(msgs, q_off), "offset")
                emit("q-tgt", _single_turn(msgs, q_tgt), "target")
                emit("q-grip", _single_turn(msgs, q_grip), "grippers")
                m_hi = _set_last_image(msgs, hi)
                emit("q-off-hi", _single_turn(m_hi, q_off), "offset")
                emit("q-tgt-hi", _single_turn(m_hi, q_tgt), "target")
                emit("q-grip-hi", _single_turn(m_hi, q_grip), "grippers")
                g = truth["gripper"]
                box = _crop(Path(hi), g, d / f"{st['state']}-crop.png", rng)
                box_lo = _crop(Path(top), g, d / f"{st['state']}-croplo.png", random.Random(f"{d.name}{st['state']}"))
                crop_label = "camera top, zoomed crop"
                stated = (
                    f"The last image is a zoomed crop of the top view covering x {box[0]}-{box[2]} and y "
                    f"{box[1]}-{box[3]} of the full top view. In it, where is {des} relative to the {arm} gripper's "
                    "grasp point (target minus gripper, in image coordinates of the full top view)?"
                )
                emit("q-off-crop-s", _single_turn(_set_last_image(msgs, str((d / f"{st['state']}-crop.png").resolve()), crop_label), stated), "offset", crop=box, crop_units="full")
                unstated = "The last image is a zoomed view of the top camera around the gripper. " + q_off.replace(
                    "in image coordinates)", "in this image's own image coordinates)"
                )
                emit("q-off-crop-u", _single_turn(_set_last_image(msgs, str((d / f"{st['state']}-crop.png").resolve()), crop_label), unstated), "offset", crop=box, crop_units="crop")
                stated_lo = stated.replace(f"x {box[0]}-{box[2]} and y {box[1]}-{box[3]}", f"x {box_lo[0]}-{box_lo[2]} and y {box_lo[1]}-{box_lo[3]}")
                emit("q-off-croplo-s", _single_turn(_set_last_image(msgs, str((d / f"{st['state']}-croplo.png").resolve()), crop_label), stated_lo), "offset", crop=box_lo, crop_units="full")
                wq = (
                    f"In the last image (the {arm} wrist camera), where is {des} relative to the {arm} gripper's grasp "
                    "point (target minus gripper, in that image's coordinates)?"
                )
                emit("q-off-wrist", _single_turn(_set_last_image(msgs, wrist, f"camera {arm}_wrist"), wq), "offset", frame="wrist")
                both = copy.deepcopy(msgs)
                c = both[-1]["content"]
                i = [k for k, p in enumerate(c) if p.get("type") == "image"][-1]
                c[i - 1 : i - 1] = [{"type": "text", "text": f"[image: camera {arm}_wrist, shown]"}, {"type": "image", "image": wrist}]
                emit("q-off-both", _single_turn(both, q_off.replace("In the last image", "In the last image (the top view)")), "offset")
                emit("h-full", msgs, "cell")
                emit("h-redact", _redact(msgs), "cell")
                emit("h-tgt", _with_question(msgs, q_tgt), "target")
                emit("h-grip", _with_question(msgs, q_grip), "grippers")
                if prev_image:
                    m_prev = _set_last_image(msgs, prev_image)
                    emit("h-prev", m_prev, "cell")
                    emit("h-grip-prev", _with_question(m_prev, q_grip), "grippers")
                donors = [x for x in by_hover.get(st["hover"], []) if x[0] != d]
                if donors:
                    dd, dst = rng.choice(donors)
                    emit("h-donor", _set_last_image(msgs, str((dd / f"{dst['state']}-top.png").resolve())), "cell",
                         donor=f"{dd.name}/{dst['state']}", donor_truth=dst["truth"])
            print(f"scene={d.name} states={len(s['states'])} requests={n}", flush=True)
    print(f"requests_done n={n} scenes={len(scenes)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--states", required=True, type=Path)
    p.add_argument("--contract", required=True, type=Path)
    args = p.parse_args()
    build(args.states, args.contract)


if __name__ == "__main__":
    main()
