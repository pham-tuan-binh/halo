#!/usr/bin/env python
"""Q14 pointing probe: one single-turn question per (scene, target, image size, format) to a served VLM.

Questions, each with the scene's top-camera frame resized to ``--sizes``:

- ``point`` / ``neutral``: "where is <thing>? reply x,y" in pixels of the image as sent;
- ``point`` / ``qwen``: Qwen's grounding convention, JSON ``point_2d`` on a 0-1000 grid;
- ``lr``: left or right half of the image (objects whose centroid is >= 5 % from the middle);
- ``far``: which of two things is farther from the robot (workspace x differs by >= 5 cm).

Scoring is in 640x480 pixels. ``err_px`` is the distance from the answer to the target's
visible-pixel centroid (objects) or the tool-centre projection (grippers); ``hit`` means
the answer lies on the target's visible pixels dilated by 5 px. Image token cost per size
is measured from the server's prompt token counts with and without the image.

    python baseline-sample/probe/probe_query.py --scenes ~/q14/scenes --model Qwen/Qwen3.5-4B --out q14/qwen3.5-4b
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import os
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
from openai import AsyncOpenAI
from PIL import Image
from scipy.ndimage import binary_dilation

_SIZES = ((640, 480), (448, 336), (320, 240))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_NUM = r"-?\d+(?:\.\d+)?"


def _data_uri(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _parse_point(text: str, fmt: str, w: int, h: int) -> tuple[float, float] | None:
    """Answer -> (u, v) in the sent image's pixels; ``qwen`` answers are on a 0-1000 grid."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"point_2d\"?\s*:\s*\[\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")", text)
    if m is None:
        m = re.search(r"(" + _NUM + r")\s*,\s*(" + _NUM + r")", text)
    if m is None:
        return None
    x, y = float(m.group(1)), float(m.group(2))
    if fmt == "qwen":
        # Some models (Inkling 2) answer the point_2d format on a 0-1 grid instead of 0-1000.
        scale = 1.0 if max(x, y) <= 1.0 else 1000.0
        return x / scale * w, y / scale * h
    return x, y


def _questions(scene: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    qs = []
    objects = [
        t for t in scene["targets"] if t.get("visible_px", 0) >= 20 or t["kind"] == "gripper"
    ]
    seen_groups = set()
    for t in objects:
        group = t.get("group")
        if group in seen_groups:
            continue
        if group:
            seen_groups.add(group)
        for fmt in ("neutral", "qwen"):
            qs.append(
                {
                    "kind": "point",
                    "fmt": fmt,
                    "target": t["target"],
                    "phrase": t["phrase"],
                    "group": group,
                }
            )
        if t["kind"] == "object" and "centroid_uv" in t:
            offset = t["centroid_uv"][0] / scene["width"] - 0.5
            if abs(offset) >= 0.05:
                qs.append(
                    {
                        "kind": "lr",
                        "target": t["target"],
                        "phrase": t["phrase"],
                        "answer": "left" if offset < 0 else "right",
                    }
                )
    pairs = [
        (a, b)
        for i, a in enumerate(objects)
        for b in objects[i + 1 :]
        if a["phrase"] != b["phrase"]
    ]
    rng.shuffle(pairs)
    for a, b in pairs[:2]:
        dx = a["centre_W"][0] - b["centre_W"][0]
        if abs(dx) < 0.05:
            continue
        if rng.random() < 0.5:
            a, b, dx = b, a, -dx
        qs.append(
            {
                "kind": "far",
                "target": f"{a['target']}|{b['target']}",
                "phrase": f"(A) {a['phrase']} or (B) {b['phrase']}",
                "answer": "A" if dx > 0 else "B",
            }
        )
    return qs


def _prompt(q: dict[str, Any], w: int, h: int) -> str:
    if q["kind"] == "point" and q["fmt"] == "neutral":
        return (
            f"The image is {w}x{h} pixels. Where is {q['phrase']}? Reply with only its pixel coordinates "
            f"as x,y where x is the column counted from the left edge (0 to {w - 1}) and y is the row "
            f"counted from the top edge (0 to {h - 1}). Example: 312,145"
        )
    if q["kind"] == "point":
        return f'Point to {q["phrase"]}. Output its point coordinates in JSON format: [{{"point_2d": [x, y], "label": "target"}}]'
    if q["kind"] == "lr":
        return f"Is {q['phrase']} in the left half or the right half of the image? Answer with one word: left or right."
    return (
        "The image is the robot's overhead camera; the robot's two arms are mounted at one edge of the table. "
        f"Which is farther from the robot's arm bases: {q['phrase']}? Answer with one letter: A or B."
    )


def _score(
    q: dict[str, Any],
    text: str,
    scene: dict[str, Any],
    masks: dict[str, np.ndarray],
    w: int,
    h: int,
) -> dict[str, Any]:
    if q["kind"] in ("lr", "far"):
        word = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip().lower()
        if q["kind"] == "lr":
            got = (
                "left"
                if "left" in word and "right" not in word
                else "right"
                if "right" in word and "left" not in word
                else None
            )
        else:
            # The first letter: one provider returns every answer twice ("BB").
            m = re.match(r"\W*([ab])\1?\b", word) or re.search(r"\b([ab])\b", word)
            got = m.group(1).upper() if m else None
        return {"parsed": got is not None, "correct": got == q["answer"]}
    point = _parse_point(text, q["fmt"], w, h)
    if point is None:
        return {"parsed": False}
    out = _point_score(q, point, scene, masks, w, h)
    if q["fmt"] == "neutral":
        # Qwen models answer on their 0-1000 grounding grid even when asked for pixels.
        alt = _point_score(q, (point[0] / 1000.0 * w, point[1] / 1000.0 * h), scene, masks, w, h)
        out.update({"err_px_as1000": alt["err_px"], "hit_as1000": alt["hit"]})
    else:
        # Gemma's grounding convention is [y, x] on the same 0-1000 grid.
        x, y = point[0] / w * 1000.0, point[1] / h * 1000.0
        alt = _point_score(q, (y / 1000.0 * w, x / 1000.0 * h), scene, masks, w, h)
        out.update({"err_px_yx": alt["err_px"], "hit_yx": alt["hit"]})
    return out


def _point_score(
    q: dict[str, Any],
    point: tuple[float, float],
    scene: dict[str, Any],
    masks: dict[str, np.ndarray],
    w: int,
    h: int,
) -> dict[str, Any]:
    sx, sy = scene["width"] / w, scene["height"] / h
    u, v = point[0] * sx, point[1] * sy
    targets = [
        t
        for t in scene["targets"]
        if (t.get("group") == q["group"] if q["group"] else t["target"] == q["target"])
    ]
    best = None
    for t in targets:
        gt = t["proj_uv"] if t["kind"] == "gripper" else t.get("centroid_uv", t["proj_uv"])
        err = math.hypot(u - gt[0], v - gt[1])
        mask = masks.get(t["target"])
        ui, vi = int(round(u)), int(round(v))
        hit = bool(
            mask is not None
            and 0 <= ui < mask.shape[1]
            and 0 <= vi < mask.shape[0]
            and mask[vi, ui]
        )
        if best is None or err < best["err_px"]:
            best = {"err_px": err, "hit": hit, "u": u, "v": v}
    return {"parsed": True, **best}


async def _image_tokens(
    client: AsyncOpenAI,
    model: str,
    image: Image.Image,
    sizes: list[tuple[int, int]],
    extra: dict[str, Any],
    max_tokens: int,
) -> dict[str, int]:
    async def count(content: Any) -> int:
        r = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_tokens,
            temperature=0.0,
            extra_body=extra,
        )
        return r.usage.prompt_tokens

    base = await count([{"type": "text", "text": "Reply OK."}])
    out = {}
    for w, h in sizes:
        uri = _data_uri(image.resize((w, h), Image.BILINEAR))
        out[f"{w}x{h}"] = (
            await count(
                [
                    {"type": "image_url", "image_url": {"url": uri}},
                    {"type": "text", "text": "Reply OK."},
                ]
            )
            - base
        )
    return out


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    rows = (
        rows
        + [
            {**r, "fmt": "neutral_as1000", "err_px": r["err_px_as1000"], "hit": r["hit_as1000"]}
            for r in rows
            if r.get("fmt") == "neutral" and r.get("parsed")
        ]
        + [
            {**r, "fmt": "neutral_as1000"}
            for r in rows
            if r.get("fmt") == "neutral" and not r.get("parsed")
        ]
        + [
            {**r, "fmt": "qwen_yx", "err_px": r["err_px_yx"], "hit": r["hit_yx"]}
            for r in rows
            if r.get("fmt") == "qwen" and r.get("parsed") and "err_px_yx" in r
        ]
        + [{**r, "fmt": "qwen_yx"} for r in rows if r.get("fmt") == "qwen" and not r.get("parsed")]
    )
    keys = sorted(
        {(r["size"], r["kind"], r.get("fmt"), r.get("target_kind")) for r in rows}, key=str
    )
    for size, kind, fmt, tkind in keys:
        sel = [
            r
            for r in rows
            if (r["size"], r["kind"], r.get("fmt"), r.get("target_kind"))
            == (size, kind, fmt, tkind)
        ]
        key = "/".join(str(x) for x in (size, kind, fmt, tkind) if x is not None)
        parsed = [r for r in sel if r["parsed"]]
        rec: dict[str, Any] = {"n": len(sel), "parsed": round(len(parsed) / len(sel), 3)}
        if kind == "point":
            errs = sorted(r["err_px"] for r in parsed)
            if errs:
                rec.update(
                    {
                        "median_px": round(statistics.median(errs), 1),
                        "p90_px": round(errs[min(len(errs) - 1, int(0.9 * len(errs)))], 1),
                        "within20": round(sum(e <= 20 for e in errs) / len(sel), 3),
                        "within40": round(sum(e <= 40 for e in errs) / len(sel), 3),
                        "hit": round(sum(r["hit"] for r in parsed) / len(sel), 3),
                    }
                )
        else:
            rec["correct"] = round(sum(r["correct"] for r in sel) / len(sel), 3)
        out[key] = rec
    return out


def rescore(args: argparse.Namespace) -> None:
    """Score the saved answers again (new answer readings) without calling the model."""
    lines = (args.scenes / "scenes.jsonl").read_text().splitlines()
    scenes = {json.loads(line)["scene"]: json.loads(line) for line in lines if line.strip()}
    path = args.out / "answers.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    masks: dict[str, dict[str, np.ndarray]] = {}
    stale = ("err_px", "hit", "u", "v", "err_px_as1000", "hit_as1000", "err_px_yx", "hit_yx")
    for r in rows:
        if "error" in r:
            continue
        scene = scenes[r["scene"]]
        if r["kind"] != "point":
            w, h = (int(v) for v in r["size"].split("x"))
            r.update(_score(r, r["answer_text"], scene, {}, w, h))
            continue
        if r["scene"] not in masks:
            masks[r["scene"]] = {
                t["target"]: binary_dilation(
                    np.asarray(Image.open(args.scenes / f"{r['scene']}.{t['target']}.mask.png"))
                    > 0,
                    iterations=5,
                )
                for t in scene["targets"]
                if (args.scenes / f"{r['scene']}.{t['target']}.mask.png").exists()
            }
        w, h = (int(v) for v in r["size"].split("x"))
        for k in stale:
            r.pop(k, None)
        r.update(_score(r, r["answer_text"], scene, masks[r["scene"]], w, h))
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = json.loads((args.out / "summary.json").read_text())
    summary["results"] = _summary(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"rescored rows={len(rows)} out={args.out}")


async def main_async(args: argparse.Namespace) -> None:
    scenes = [
        json.loads(line)
        for line in (args.scenes / "scenes.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if args.limit:
        scenes = scenes[: args.limit]
    extra: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
    max_tokens = 96
    meta: dict[str, Any] = {"endpoint": args.base_url}
    if args.openrouter:
        from openrouter import client as orc  # noqa: PLC0415

        entry = orc.model_entry(args.model)
        provider = args.provider or entry.get("provider")
        extra = orc.request_options(provider=provider, reasoning=entry.get("reasoning", "off"))
        if entry.get("reasoning", "off") != "off":
            max_tokens = 4096
        args.base_url = orc.BASE_URL
        meta = {
            "endpoint": "openrouter",
            "provider": provider,
            "quantization": entry.get("quantization"),
            "reasoning": entry.get("reasoning", "off"),
            "hub_id": entry.get("hub_id"),
            "spend_before": orc.spend(),
        }
    api_key = os.environ.get("OPENROUTER_API_KEY", "") if args.openrouter else "EMPTY"
    client = AsyncOpenAI(base_url=args.base_url, api_key=api_key, timeout=300, max_retries=4)
    sizes = [tuple(int(v) for v in s.split("x")) for s in args.sizes]
    rng = random.Random(0)
    args.out.mkdir(parents=True, exist_ok=True)
    first = Image.open(args.scenes / scenes[0]["image"]).convert("RGB")
    tokens = await _image_tokens(
        client, args.model, first, sizes, extra, 1 if max_tokens == 96 else 64
    )
    print(f"image_tokens {tokens}", flush=True)
    sem = asyncio.Semaphore(args.concurrency)
    rows: list[dict[str, Any]] = []
    uris: dict[tuple[str, int, int], str] = {}

    async def ask(
        scene: dict[str, Any],
        image: Image.Image,
        masks: dict[str, np.ndarray],
        q: dict[str, Any],
        w: int,
        h: int,
    ) -> None:
        key = (scene["scene"], w, h)
        if key not in uris:
            uris[key] = _data_uri(image.resize((w, h), Image.BILINEAR))
        uri = uris[key]
        rec: dict[str, Any] = {}
        async with sem:
            try:
                r = await client.chat.completions.create(
                    model=args.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": uri}},
                                {"type": "text", "text": _prompt(q, w, h)},
                            ],
                        }
                    ],
                    max_tokens=max_tokens,
                    temperature=0.0,
                    extra_body=extra,
                )
                text = r.choices[0].message.content or ""
                if args.openrouter:
                    rec = orc.reply_record(r)
                else:
                    rec = {
                        "prompt_tokens": r.usage.prompt_tokens,
                        "completion_tokens": r.usage.completion_tokens,
                    }
            except Exception as exc:  # recorded as unparsed
                text, rec = "", {"error": f"{type(exc).__name__}: {exc}"[:200]}
        tkind = None
        if q["kind"] == "point":
            tkind = "gripper" if q["target"].endswith("gripper") else "object"
        rows.append(
            {
                "scene": scene["scene"],
                "task": scene["task"],
                "size": f"{w}x{h}",
                **{k: v for k, v in q.items() if k != "phrase"},
                "target_kind": tkind,
                "answer_text": text[:200],
                **rec,
                **_score(q, text, scene, masks, w, h),
            }
        )

    jobs = []
    for scene in scenes:
        image = Image.open(args.scenes / scene["image"]).convert("RGB")
        masks = {}
        for t in scene["targets"]:
            path = args.scenes / f"{scene['scene']}.{t['target']}.mask.png"
            if path.exists():
                masks[t["target"]] = binary_dilation(np.asarray(Image.open(path)) > 0, iterations=5)
        for q in _questions(scene, rng):
            for w, h in sizes:
                jobs.append(ask(scene, image, masks, q, w, h))
    print(f"questions={len(jobs)} scenes={len(scenes)}", flush=True)
    await asyncio.gather(*jobs)
    with open(args.out / "answers.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if args.openrouter:
        meta["spend_after"] = orc.spend()
        meta["providers_seen"] = sorted({str(r.get("provider")) for r in rows})
        meta["cost_usd"] = round(sum(r.get("cost_usd") or 0.0 for r in rows), 5)
    meta["errors"] = sum(1 for r in rows if r.get("error"))
    summary = {
        "model": args.model,
        **meta,
        "scenes": len(scenes),
        "image_tokens": tokens,
        "results": _summary(rows),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for key, rec in summary["results"].items():
        print(f"{key} {rec}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scenes", required=True, type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--sizes", nargs="+", default=[f"{w}x{h}" for w, h in _SIZES])
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--openrouter",
        action="store_true",
        help="Call OpenRouter with the model's entry in openrouter/models.json.",
    )
    p.add_argument("--provider", default=None, help="Override the pinned OpenRouter provider.")
    p.add_argument("--rescore", action="store_true", help="Re-score <out>/answers.jsonl only.")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.rescore:
        rescore(args)
    else:
        asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
