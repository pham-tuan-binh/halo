#!/usr/bin/env python
"""Publish the one-version training set: the generator's output in, a Hub-ready folder out. Nothing is uploaded.

    python -m dataset.publish.publish CONFIG STAGE [--stage STAGE_NAME] [--workers W]

Stages, in order (``--stage all`` runs them all; any one reruns from the files the previous one wrote):

    collect   the generator's OUT (config `source`)  -> STAGE/source/              the files the dataset is built from
    convert   STAGE/source                            -> STAGE/hub/<config>/*.parquet, STAGE/hub/viewer/index.json
    validate  STAGE/hub against STAGE/source          -> STAGE/hub/checks/validation.json (exits non-zero on a failure)
    card      the measured numbers                    -> STAGE/hub/README.md
    dryrun    STAGE/hub, loaded the way the Hub loads it -> STAGE/work/dryrun.json, STAGE/work/sample.html
"""

from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import html
import io
import json
import lzma
import multiprocessing as mp
import os
import random
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image

from ..select import outcome
from .card import write_card

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("collect", "convert", "validate", "card", "dryrun")
SPLITS = ("train", "validation")
#: What `collect` fetches from a gs:// source: the rows, their images, the kept episodes' records and timelines,
#: the generator's report and checks. Episode frames are left out: the rows carry the frames they read.
COLLECT_EXCLUDE = (  # gcloud mishandles character classes such as [^/]: plain .* only
    r"^episodes/.*/images/.*",
    r"^revised/.*/images/.*",
    r"^perception/perception\.jsonl$",
    r"^data/all/.*",
    r"^contamination/.*",
    r"^prefixes/.*",
)
#: Patterns no published string may contain (the secrets scan).
SECRET_PATTERNS = {
    "hf_token": r"\bhf_[A-Za-z0-9]{30,}",
    "openai_style_key": r"\bsk-[A-Za-z0-9_-]{20,}",
    "aws_key": r"\bAKIA[0-9A-Z]{16}\b",
    "google_api_key": r"\bAIza[0-9A-Za-z_-]{35}\b",
    "github_token": r"\bgh[pousr]_[A-Za-z0-9]{36}\b",
    "slack_token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    "private_key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}",
    "home_path": r"(?:/home|/Users)/[A-Za-z0-9._-]+",
    "root_or_tmp_path": r"(?<![\w.])/(?:root|tmp)/[^\s\"']+",
    "bucket_uri": r"\b(?:gs|s3)://[a-z0-9][a-z0-9._-]+",
    "private_ip": r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b",
}
#: Redactions applied to the episode records before they are published (paths of the machine that ran them).
REDACT = (
    (re.compile(r"(?:/home|/Users)/[A-Za-z0-9._-]+"), "~"),
    (re.compile(r"/tmp/[^\s\"']+"), "<tmp>"),
)


# --------------------------------------------------------------------------------------------------- helpers
def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open()]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _copy(src: str, dst: Path) -> None:
    """One file from a local path or gs:// to ``dst``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.startswith("gs://"):
        subprocess.run(["gcloud", "storage", "cp", src, str(dst)], check=True, capture_output=True)
    else:
        shutil.copyfile(src, dst)


def _scene(task: str) -> str:
    """The scene a task builds: the task name without its rung suffix (``put_relative.reach`` -> ``put_relative``)."""
    return task.split(".")[0]


def _image_parts(messages: list[dict]) -> list[str]:
    return [
        p["image"]
        for m in messages
        if isinstance(m["content"], list)
        for p in m["content"]
        if p["type"] == "image"
    ]


def _row_kind(row: dict[str, Any]) -> str:
    """episode, negative_prefix, empty_close_prefix, perception or wrist_question."""
    if row.get("question") == "wrist_between":
        return "wrist_question"
    return row["row_kind"]


class PathMap:
    """Absolute image paths of the machine that generated the rows -> paths relative to the source folder."""

    def __init__(self, source: Path, example: str):
        parts = Path(example).parts
        for i in range(1, len(parts)):
            if (source / Path(*parts[i:])).exists():
                self.prefix = str(Path(*parts[:i]))
                break
        else:
            raise SystemExit(
                f"image {example} not found under {source}: collect the image folders first"
            )

    def rel(self, path: str) -> str:
        if not path.startswith(self.prefix + "/"):
            raise SystemExit(f"image {path} is not under the run folder {self.prefix}")
        return path[len(self.prefix) + 1 :]


# --------------------------------------------------------------------------------------------------- collect
def stage_collect(cfg: dict, stage: Path) -> None:
    """Fetch the generator's output (or point at it, when it is local) and the eval items."""
    src = str(cfg["source"]).rstrip("/")
    local = stage / "source"
    if src.startswith("gs://"):
        local.mkdir(parents=True, exist_ok=True)
        excludes = [a for x in COLLECT_EXCLUDE for a in ("-x", x)]  # gcloud splits one -x on "|"
        subprocess.run(["gcloud", "storage", "rsync", "-r", *excludes, src, str(local)], check=True)
    else:
        local = Path(src).resolve()
    timelines = str(cfg["viewer_timelines"]).rstrip("/")
    if timelines != str(
        local / "episodes"
    ):  # only the timelines: records and frames come from the source
        only = ("-x", r".*/images/.*", "-x", r".*/episode\.json$", "-x", r".*/timeline\.json$")
        subprocess.run(
            ["gcloud", "storage", "rsync", "-r", *only, timelines, str(local / "episodes")],
            check=True,
        )
    for rel, want in cfg["source_sha256"].items():
        if _sha256(local / rel) != want:
            raise SystemExit(
                f"{rel}: sha256 differs from the config's {want}; not the handed-over training set"
            )
    (stage / "work").mkdir(parents=True, exist_ok=True)
    (stage / "work/source.json").write_text(
        json.dumps({"source": src, "local": str(local), "sha256": cfg["source_sha256"]}, indent=1)
    )
    items = stage / "work/eval_items"
    for name, it in cfg["eval_items"]["splits"].items():
        dst = items / f"{name}.jsonl"
        _copy(f"{cfg['eval_items']['dir'].rstrip('/')}/{it['file']}", dst)
        if _sha256(dst) != it["sha256"]:
            raise SystemExit(f"eval items {name}: sha256 differs from the config's {it['sha256']}")
    print(f"collect source={local}")


def _source(stage: Path) -> Path:
    return Path(json.loads((stage / "work/source.json").read_text())["local"])


# --------------------------------------------------------------------------------------------------- convert
def _to_hub_row(row: dict[str, Any], paths: PathMap, source: Path) -> dict[str, Any]:
    """A generator row as the Hub row: chat parts as structs, every image's PNG bytes in order, metadata as is."""
    messages, images = [], []
    for m in json.loads(row["messages"]):
        c = m["content"]
        if isinstance(c, str):
            if m["role"] == "user":
                raise SystemExit(
                    f"{row['id']}: a user turn without parts; the round trip assumes lists"
                )
            parts = [{"type": "text", "text": c}]
        else:
            if m["role"] != "user":
                raise SystemExit(
                    f"{row['id']}: a {m['role']} turn with parts; the round trip assumes text"
                )
            parts = []
            for p in c:
                if p["type"] == "text" and set(p) == {"type", "text"}:
                    parts.append({"type": "text", "text": p["text"]})
                elif p["type"] == "image" and set(p) == {"type", "image"}:
                    rel = paths.rel(p["image"])
                    images.append({"bytes": (source / rel).read_bytes(), "path": rel})
                    parts.append({"type": "image", "text": None})
                else:
                    raise SystemExit(f"{row['id']}: unknown message part {sorted(p)}")
        messages.append({"role": m["role"], "content": parts})
    meta = {k: v for k, v in row.items() if k != "messages"}
    return {**meta, "messages": messages, "images": images}


def from_hub_row(hub: dict[str, Any]) -> dict[str, Any]:
    """The inverse of ``_to_hub_row`` (image parts point at their relative paths): used by the read-back check."""
    images = iter(hub["images"])
    messages = []
    for m in hub["messages"]:
        if m["role"] != "user":
            messages.append({"role": m["role"], "content": m["content"][0]["text"]})
            continue
        parts = []
        for p in m["content"]:
            if p["type"] == "image":
                parts.append({"type": "image", "image": next(images)["path"]})
            else:
                parts.append({"type": "text", "text": p["text"]})
        messages.append({"role": "user", "content": parts})
    return messages


def _features(meta_schema: pa.Schema) -> datasets.Features:
    text_part = {"type": datasets.Value("string"), "text": datasets.Value("string")}
    feats = datasets.Features.from_arrow_schema(meta_schema)
    feats["messages"] = datasets.List(
        {"role": datasets.Value("string"), "content": datasets.List(text_part)}
    )
    feats["images"] = datasets.List(datasets.Image())
    return feats


def _write_shard(job: tuple) -> dict[str, Any]:
    """One Parquet file of one split: rows ``[lo, hi)`` of the split's jsonl, row groups of about ``rg_bytes``."""
    split, i, n, lo, hi, offsets, src_file, out_dir, source, prefix, feats_json, rg_bytes = job
    feats = datasets.Features.from_dict(json.loads(feats_json))
    schema = feats.arrow_schema
    paths = PathMap.__new__(PathMap)
    paths.prefix = prefix
    name = f"{split}-{i:05d}-of-{n:05d}.parquet"
    where, batch, size, groups = [], [], 0, 0
    with (
        open(src_file) as f,
        pq.ParquetWriter(Path(out_dir) / name, schema, compression="zstd") as w,
    ):

        def flush() -> None:
            nonlocal batch, size, groups
            if batch:
                w.write_table(pa.Table.from_pylist(batch, schema=schema), row_group_size=len(batch))
                batch, size, groups = [], 0, groups + 1

        for k in range(lo, hi):
            f.seek(offsets[k])
            row = _to_hub_row(json.loads(f.readline()), paths, Path(source))
            if set(row) - set(feats):
                raise SystemExit(
                    f"{row['id']}: fields {sorted(set(row) - set(feats))} are not in the schema"
                )
            batch.append(feats.encode_example(row))
            where.append(
                {"id": row["id"], "file": name, "row_group": groups, "index": len(batch) - 1}
            )
            size += sum(len(im["bytes"]) for im in row["images"]) + len(json.dumps(row["messages"]))
            if size >= rg_bytes:
                flush()
        flush()
    return {"file": name, "rows": hi - lo, "row_groups": groups, "where": where}


def _scan_split(
    path: Path, source: Path, paths: PathMap | None
) -> tuple[list[int], list[int], list[dict], PathMap | None]:
    """Byte offset, approximate bytes and metadata of every row of a split file."""
    offsets, sizes, metas = [], [], []
    with path.open() as f:
        while True:
            pos, line = f.tell(), f.readline()
            if not line:
                break
            row = json.loads(line)
            imgs = _image_parts(json.loads(row["messages"]))
            if paths is None and imgs:
                paths = PathMap(source, imgs[0])
            offsets.append(pos)
            sizes.append(len(line) + sum((source / paths.rel(p)).stat().st_size for p in imgs))
            metas.append({k: v for k, v in row.items() if k != "messages"})
    return offsets, sizes, metas, paths


def _redact(text: str, prefix: str) -> tuple[str, int]:
    text, n = text.replace(prefix, "."), text.count(prefix)
    for pattern, repl in REDACT:
        text, k = pattern.subn(repl, text)
        n += k
    return text, n


def _write_episodes(
    source: Path,
    hub: Path,
    sft_where: dict[str, dict],
    prefix: str,
    rows_meta: list[dict],
    splits: list[str],
) -> dict:
    """One row per episode that became an action row: its record, its state timeline and where its frames are."""
    records = {r["id"]: r for r in _jsonl(source / "episodes.jsonl")}
    out = []
    redactions = from_revised = 0
    for meta in rows_meta:
        if _row_kind(meta) != "episode":
            continue
        ep = source / "episodes" / meta["episode"]
        for f in ("episode.json", "state_timeline.bin.gz", "state_timeline.json"):
            if not (ep / f).exists():
                raise SystemExit(
                    f"{ep / f} is missing: the viewer needs every kept episode's record and timeline"
                )
        # The record the row was rendered from: the generator's revised plans when it revised them.
        revised = source / "revised" / meta["episode"] / "episode.json"
        doc, n = _redact((revised if revised.exists() else ep / "episode.json").read_text(), prefix)
        redactions += n
        from_revised += revised.exists()
        rec = records[meta["episode"]]
        out.append(
            {
                "episode": meta["episode"],
                "sft_id": meta["id"],
                "split": meta["split"],
                **{
                    k: meta.get(k)
                    for k in ("task", "family", "rung", "seed", "start_kind", "perturbation")
                },
                "outcome": outcome(rec),
                "turns": len(json.loads(doc).get("turns") or []),
                "episode_json": doc,
                "state_timeline": (ep / "state_timeline.bin.gz").read_bytes(),
                "state_timeline_index": (ep / "state_timeline.json").read_text(),
            }
        )
    if len({r["episode"] for r in out}) != len(out):
        raise SystemExit(
            "two episode rows share an episode id: the episodes config needs one row per episode"
        )
    files, where = {}, {}
    for split in splits:
        rows = [r for r in out if r["split"] == split]
        name = f"{split}-00000-of-00001.parquet"
        d = hub / "episodes"
        d.mkdir(parents=True, exist_ok=True)
        # The episodes are small (a record and a timeline); 16 per row group keeps one fetch under a few MB.
        pq.write_table(pa.Table.from_pylist(rows), d / name, compression="zstd", row_group_size=16)
        files[split] = name
        for i, r in enumerate(rows):
            where[r["episode"]] = {"file": name, "row_group": i // 16, "index": i % 16}
    sft_id = {r["episode"]: r["sft_id"] for r in out}
    index = {
        "format": "abc-halo-viewer-index/1",
        "columns": [
            "episodes file",
            "row group",
            "index in group",
            "sft file",
            "row group",
            "index in group",
        ],
        "episodes": {
            ep: [
                w["file"],
                w["row_group"],
                w["index"],
                *(sft_where[sft_id[ep]][k] for k in ("file", "row_group", "index")),
            ]
            for ep, w in where.items()
        },
    }
    (hub / "viewer").mkdir(exist_ok=True)
    (hub / "viewer/index.json").write_text(json.dumps(index, separators=(",", ":")))
    return {
        "rows": {s: sum(r["split"] == s for r in out) for s in splits},
        "redactions": redactions,
        "records_from_revised": from_revised,
    }


def _write_items(cfg: dict, stage: Path, hub: Path) -> dict:
    """The robot eval items byte for byte as rows, and the general check's items as pointers to their sources."""
    d = hub / "eval_items"
    d.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name in cfg["eval_items"]["splits"]:
        rows = _jsonl(stage / f"work/eval_items/{name}.jsonl")
        keys = list(dict.fromkeys(k for r in rows for k in r))
        pq.write_table(
            pa.Table.from_pylist([{k: r.get(k) for k in keys} for r in rows]),
            d / f"{name}.parquet",
            compression="zstd",
        )
        counts[name] = len(rows)
    sources = json.loads((ROOT / cfg["general_check"]["sources"]).read_text())
    with lzma.open(ROOT / cfg["general_check"]["items"], "rt") as f:
        items = [json.loads(line) for line in f]
    pointers = [
        {
            "id": it["id"],
            "category": it["category"],
            "source_repo": sources[it["category"]]["repo"],
            "source_revision": sources[it["category"]]["revision"],
            "source_file": sources[it["category"]]["file"],
            "source_key": it["id"].split("-", 1)[1],
            "source_license": sources[it["category"]]["license"],
        }
        for it in items
    ]
    (hub / "general_check").mkdir(exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(pointers), hub / "general_check/items.parquet", compression="zstd"
    )
    counts["general_check"] = len(pointers)
    return counts


def _copy_generator_files(cfg: dict, source: Path, hub: Path) -> list[str]:
    """The generator's report, config and check logs, published beside the data."""
    d = hub / "generator"
    d.mkdir(parents=True, exist_ok=True)
    copied = []
    for rel in (
        "data/report.json",
        "checks/check.log",
        "checks/contamination.log",
        "contamination.json",
        "config-as-run.yaml",
        "code-commit.txt",
        "handoff.json",
    ):
        if (source / rel).exists():
            shutil.copyfile(source / rel, d / Path(rel).name)
            copied.append(Path(rel).name)
    if "config-as-run.yaml" not in copied:
        shutil.copyfile(ROOT / cfg["generator_config"], d / "teacher.yaml")
        copied.append("teacher.yaml")
    return copied


def stage_convert(cfg: dict, stage: Path, workers: int) -> None:
    source = _source(stage)
    hub = stage / "hub"
    shutil.rmtree(hub, ignore_errors=True)
    (hub / "sft").mkdir(parents=True)
    paths, scans = None, {}
    for split in SPLITS:
        offsets, sizes, metas, paths = _scan_split(source / f"data/{split}.jsonl", source, paths)
        scans[split] = (offsets, sizes, metas)
    all_meta = [m for s in SPLITS for m in scans[s][2]]
    keys = list(
        dict.fromkeys(k for m in all_meta for k in m)
    )  # from_pylist alone keeps the first row's keys
    feats = _features(pa.Table.from_pylist([{k: m.get(k) for k in keys} for m in all_meta]).schema)
    present = [s for s in SPLITS if scans[s][0]]  # a small run can have no validation seed
    jobs = []
    for split in present:
        offsets, sizes, _ = scans[split]
        bounds, acc, lo = [], 0, 0
        for k, s in enumerate(sizes):
            acc += s
            if acc >= cfg["shards"]["max_bytes"]:
                bounds.append((lo, k + 1))
                lo, acc = k + 1, 0
        if lo < len(sizes):
            bounds.append((lo, len(sizes)))
        for i, (a, b) in enumerate(bounds):
            jobs.append(
                (
                    split,
                    i,
                    len(bounds),
                    a,
                    b,
                    offsets,
                    str(source / f"data/{split}.jsonl"),
                    str(hub / "sft"),
                    str(source),
                    paths.prefix,
                    json.dumps(feats.to_dict()),
                    cfg["shards"]["row_group_bytes"],
                )
            )
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        shards = pool.map(_write_shard, jobs)
    sft_where = {w["id"]: w for s in shards for w in s["where"]}
    episodes = _write_episodes(source, hub, sft_where, paths.prefix, all_meta, present)
    items = _write_items(cfg, stage, hub)
    generator_files = _copy_generator_files(cfg, source, hub)
    kinds = collections.Counter((m["split"], _row_kind(m)) for m in all_meta)
    stats = {
        "seconds": round(time.time() - t0),
        "run_prefix_replaced": paths.prefix,
        "splits": present,
        "sft": {
            "rows": {s: len(scans[s][0]) for s in present},
            "rows_by_kind": {f"{s}/{k}": n for (s, k), n in sorted(kinds.items())},
            "files": [{k: s[k] for k in ("file", "rows", "row_groups")} for s in shards],
            "ranges": {s["file"]: [j[3], j[4]] for s, j in zip(shards, jobs, strict=True)},
            "offsets": {split: scans[split][0] for split in SPLITS},
            "tokens_exact": sum(int(m.get("tokens_exact") or 0) for m in all_meta),
        },
        "episodes": episodes,
        "eval_items": items,
        "generator_files": generator_files,
    }
    (stage / "work/convert.json").write_text(json.dumps(stats, indent=1))
    print(
        f"convert sft={stats['sft']['rows']} episodes={episodes['rows']} items={items} {stats['seconds']}s"
    )


# --------------------------------------------------------------------------------------------------- validate
def _secrets(text: str, found: dict[str, list]) -> None:
    for name, pattern in SECRET_PATTERNS.items():
        for m in re.finditer(pattern, text):
            found.setdefault(name, [])
            if len(found[name]) < 50:
                found[name].append(text[max(0, m.start() - 40) : m.end() + 40])


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _ngrams(text: str, n: int = 13) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _readback_shard(job: tuple) -> dict[str, Any]:
    """Stream one Parquet file with `datasets` and compare every row with its source row, byte for byte."""
    file, split, lo, hi, offsets, src_file, source, prefix, general_grams, eval_prompts = job
    ds = datasets.load_dataset("parquet", data_files=[file], split="train", streaming=True)
    ds = ds.cast_column("images", datasets.List(datasets.Image(decode=False)))
    paths = PathMap.__new__(PathMap)
    paths.prefix = prefix
    res: dict[str, Any] = {
        "rows": 0,
        "mismatch": [],
        "images": 0,
        "image_bytes": 0,
        "image_modes": collections.Counter(),
        "png_text_chunks": 0,
        "secrets": {},
        "general_13gram_rows": [],
        "eval_prompt_rows": 0,
        "eval_prompts_seen": set(),
    }
    with open(src_file) as f:
        f.seek(offsets[lo] if lo < hi else 0)
        for _, hub in zip(range(lo, hi), ds, strict=True):
            row = json.loads(f.readline())
            res["rows"] += 1
            want = json.loads(row["messages"])
            for m in want:
                if isinstance(m["content"], list):
                    for p in m["content"]:
                        if p["type"] == "image":
                            p["image"] = paths.rel(p["image"])
            meta_ok = all(hub[key] == v for key, v in row.items() if key != "messages")
            bytes_ok = all(
                im["bytes"] == (Path(source) / im["path"]).read_bytes() for im in hub["images"]
            )
            if (
                not (from_hub_row(hub) == want and meta_ok and bytes_ok)
                and len(res["mismatch"]) < 5
            ):
                res["mismatch"].append(row["id"])
            for im in hub["images"]:
                with Image.open(io.BytesIO(im["bytes"])) as pil:
                    pil.load()
                    res["image_modes"][f"{pil.format} {pil.mode} {pil.size[0]}x{pil.size[1]}"] += 1
                    res["png_text_chunks"] += bool(
                        set(pil.info) - {"dpi", "gamma", "srgb", "aspect"}
                    )
                res["images"] += 1
                res["image_bytes"] += len(im["bytes"])
            texts = _strings({k2: v for k2, v in hub.items() if k2 != "images"})
            for t in texts:
                _secrets(t, res["secrets"])
            body = "\n".join(texts)
            if general_grams & _ngrams(body) and len(res["general_13gram_rows"]) < 20:
                res["general_13gram_rows"].append(row["id"])
            first_user = next(
                t["text"]
                for m in hub["messages"]
                if m["role"] == "user"
                for t in m["content"]
                if t["type"] == "text"
            )
            hits = {p for p in eval_prompts if p in first_user}
            res["eval_prompt_rows"] += bool(hits)
            res["eval_prompts_seen"] |= hits
    res["image_modes"] = dict(res["image_modes"])
    res["eval_prompts_seen"] = sorted(res["eval_prompts_seen"])
    if res["rows"] != hi - lo:
        res["mismatch"].append(f"{file}: {res['rows']} rows, expected {hi - lo}")
    return res


def _scan_meta(path: Path) -> list[dict]:
    return [{k: v for k, v in json.loads(line).items() if k != "messages"} for line in path.open()]


def _collisions(source: Path, metas: list[dict]) -> dict[str, Any]:
    """Episode ids that more than one spec wrote (a seed re-draw can land on another spec's id): the folder keeps
    one play, the generator reads the last record. Every published row from such an id must come from a folder
    that is the play of that last record, else its selection verdict belongs to another play."""
    by_id: dict[str, list[dict]] = collections.defaultdict(list)
    for r in _jsonl(source / "episodes.jsonl"):
        by_id[r.get("id")].append(r)
    dup = {k: v for k, v in by_id.items() if len(v) > 1}
    hit = sorted({m["episode"] for m in metas} & set(dup))
    matches_last, matches_other, matches_none = [], [], []
    for ep in hit:
        folder = json.loads((source / "episodes" / ep / "episode.json").read_text())["summary"]
        same = [
            json.dumps(r["summary"], sort_keys=True) == json.dumps(folder, sort_keys=True)
            for r in dup[ep]
        ]
        (matches_last if same[-1] else matches_other if any(same) else matches_none).append(ep)
    return {
        "specs": sum(len(v) for v in by_id.values()),
        "distinct_episode_ids": len(by_id),
        "ids_written_by_more_than_one_spec": len(dup),
        "specs_lost_to_a_collision": sum(len(v) - 1 for v in dup.values()),
        "collided_ids_behind_published_rows": len(hit),
        "folder_is_the_last_record": len(matches_last),
        "folder_is_another_record": matches_other,
        "folder_matches_no_record": matches_none,
        "ok": not matches_other and not matches_none,
    }


def _contamination(metas: list[dict], items: dict[str, list[dict]], source: Path) -> dict[str, Any]:
    """Training episodes against the eval items, on (scene, seed): the scene a task builds and the seed that
    draws it (an episode's start, perturbation and objects all follow from them)."""
    records = [
        r for r in _jsonl(source / "episodes.jsonl") if r.get("task")
    ]  # every spec, played or not
    train = {(_scene(r["task"]), int(r["seed"])) for r in records} | {
        (_scene(m["task"]), int(m["seed"])) for m in metas
    }
    train_seeds = [s for _, s in train]
    out: dict[str, Any] = {
        "key": "(scene, seed): scene = task name without its rung suffix; seed = the simulator seed",
        "training_pairs": len(train),
        "training_seed_range": [min(train_seeds), max(train_seeds)],
        "episode_records_compared": len(records),
        "rows_compared": len(metas),
        "items": {},
    }
    for name, rows in items.items():
        pairs = {(_scene(r["task"]), int(r["seed"])) for r in rows}
        seeds = [s for _, s in pairs]
        out["items"][name] = {
            "items": len(rows),
            "seed_range": [min(seeds), max(seeds)],
            "shared_scene_seed": sorted(pairs & train)[:5],
            "shared": len(pairs & train),
            "shared_seed_any_scene": len(set(seeds) & set(train_seeds)),
        }
    out["ok"] = all(
        v["shared"] == 0 and v["shared_seed_any_scene"] == 0 for v in out["items"].values()
    )
    return out


def stage_validate(cfg: dict, stage: Path, workers: int) -> None:
    source, hub = _source(stage), stage / "hub"
    conv = json.loads((stage / "work/convert.json").read_text())
    report = json.loads((source / "data/report.json").read_text())
    checks: dict[str, Any] = {}

    # Schema: one schema across the files of each config, images typed as images.
    schemas = {}
    for cfgname in ("sft", "episodes"):
        files = sorted((hub / cfgname).glob("*.parquet"))
        kinds = {str(pq.read_schema(f).remove_metadata()) for f in files}
        schemas[cfgname] = {"files": len(files), "distinct_schemas": len(kinds)}
    feats = datasets.Features.from_arrow_schema(
        pq.read_schema(next((hub / "sft").glob("*.parquet")))
    )
    schemas["sft_images_feature"] = repr(feats["images"])
    schemas["sft_columns"] = list(feats)
    schemas["ok"] = all(
        v["distinct_schemas"] == 1 for k, v in schemas.items() if k in ("sft", "episodes")
    ) and (
        isinstance(feats["images"], datasets.List)
        and isinstance(feats["images"].feature, datasets.Image)
    )
    checks["schema"] = schemas

    # Full read-back, streaming, every row against its source row; secrets and overlap scans in the same pass.
    items = {n: _jsonl(stage / f"work/eval_items/{n}.jsonl") for n in cfg["eval_items"]["splits"]}
    with lzma.open(ROOT / cfg["general_check"]["items"], "rt") as f:
        general = [json.loads(line) for line in f]
    general_grams = set().union(*(_ngrams(g["prompt"]) for g in general))
    eval_prompts = sorted({r["prompt"] for rows in items.values() for r in rows})
    jobs = []
    for shard, (lo, hi) in conv["sft"]["ranges"].items():
        split = shard.split("-")[0]
        jobs.append(
            (
                str(hub / "sft" / shard),
                split,
                lo,
                hi,
                conv["sft"]["offsets"][split],
                str(source / f"data/{split}.jsonl"),
                str(source),
                conv["run_prefix_replaced"],
                general_grams,
                eval_prompts,
            )
        )
    with mp.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_readback_shard, jobs)
    secrets: dict[str, list] = {}
    for p in parts:
        for k, v in p["secrets"].items():
            secrets.setdefault(k, []).extend(v[:5])
    modes = collections.Counter()
    for p in parts:
        modes.update(p["image_modes"])
    checks["readback_streaming"] = {
        "rows": sum(p["rows"] for p in parts),
        "rows_differing_from_source": [m for p in parts for m in p["mismatch"]],
        "images": sum(p["images"] for p in parts),
        "image_bytes": sum(p["image_bytes"] for p in parts),
        "image_formats": dict(modes),
        "png_with_text_chunks": sum(p["png_text_chunks"] for p in parts),
    }
    checks["readback_streaming"]["ok"] = not checks["readback_streaming"][
        "rows_differing_from_source"
    ]

    # Non-streaming read-back: the whole of each config through `datasets`, row counts and features.
    cache = stage / "work/hf-cache"
    nonstream = {}
    for cfgname, pattern in (("sft", "{s}-*.parquet"), ("episodes", "{s}-*.parquet")):
        files = {
            s: sorted(str(f) for f in (hub / cfgname).glob(pattern.format(s=s)))
            for s in conv["splits"]
        }
        dd = datasets.load_dataset("parquet", data_files=files, cache_dir=str(cache))
        nonstream[cfgname] = {s: dd[s].num_rows for s in conv["splits"]}
        if cfgname == "sft":
            first = dd["train"][0]
            nonstream["sft_first_row_images_decoded"] = [im.size for im in first["images"]][:3]
        del dd
    shutil.rmtree(cache, ignore_errors=True)
    ev = datasets.load_dataset(
        "parquet", data_files={n: str(hub / f"eval_items/{n}.parquet") for n in items}
    )
    nonstream["eval_items"] = {n: ev[n].num_rows for n in items}
    nonstream["ok"] = (
        nonstream["sft"] == conv["sft"]["rows"]
        and nonstream["episodes"] == conv["episodes"]["rows"]
        and nonstream["eval_items"] == {n: len(r) for n, r in items.items()}
    )
    checks["readback_non_streaming"] = nonstream

    # Counts against the generator's own report.
    metas = [m for s in conv["splits"] for m in _scan_meta(source / f"data/{s}.jsonl")]
    kinds = collections.Counter(_row_kind(m) for m in metas)
    action = sum(n for k, n in kinds.items() if k not in ("perception", "wrist_question"))
    counts = {
        "train": [conv["sft"]["rows"]["train"], report["rows"]["train"]],
        "validation": [conv["sft"]["rows"].get("validation", 0), report["rows"]["validation"]],
        "action_rows": [action, report["rows"]["action"]],
        "perception_rows": [kinds["perception"], report["rows"]["perception"]],
        "wrist_question_rows": [kinds["wrist_question"], report["wrist_questions"]["rows"]],
        "episodes_config_rows_vs_episode_rows": [
            sum(conv["episodes"]["rows"].values()),
            kinds["episode"],
        ],
    }
    checks["counts_vs_generator_report"] = {
        "pairs_[published, generator]": counts,
        "generator_episodes": report["episodes"],
        "ok": all(a == b for a, b in counts.values()),
    }

    checks["episode_id_collisions"] = _collisions(source, metas)
    checks["contamination"] = _contamination(metas, items, source)
    gen = source / "contamination.json"
    checks["contamination"]["generator_check"] = (
        json.loads(gen.read_text()) if gen.exists() else "missing"
    )
    checks["eval_prompt_text_in_training"] = {
        "what": "rows whose first user turn contains an eval item's task text verbatim (same instruction, other scene)",
        "rows": sum(p["eval_prompt_rows"] for p in parts),
        "distinct_item_prompts_seen": len(set().union(*(p["eval_prompts_seen"] for p in parts))),
        "distinct_item_prompts": len(eval_prompts),
    }
    checks["general_check_13gram_overlap"] = {
        "items": len(general),
        "rows_sharing_a_13gram": [r for p in parts for r in p["general_13gram_rows"]],
    }
    checks["general_check_13gram_overlap"]["ok"] = not checks["general_check_13gram_overlap"][
        "rows_sharing_a_13gram"
    ]

    leak = (source / "checks/check.log").read_text().strip().splitlines()[-1]
    nums = dict(re.findall(r"(\w+)=([\w.]+)", leak))
    checks["leak_scan_generator"] = {
        "line": leak,
        "ok": nums.get("episodes_with_leaks_or_span_problems") == "0",
    }

    # Secrets: the rows (above), and every other published string.
    others = {}
    t = pq.read_table(hub / "episodes")
    for col in ("episode_json", "state_timeline_index"):
        for v in t.column(col).to_pylist():
            _secrets(v, others)
    for f in [*(hub / "eval_items").glob("*.parquet"), hub / "general_check/items.parquet"]:
        for v in _strings(pq.read_table(f).to_pylist()):
            _secrets(v, others)
    for f in [*(hub / "generator").iterdir(), hub / "viewer/index.json"]:
        _secrets(f.read_text(), others)
    for k, v in others.items():
        secrets.setdefault(k, []).extend(v[:5])
    checks["secrets"] = {
        "patterns": sorted(SECRET_PATTERNS),
        "found": {k: len(v) for k, v in secrets.items()},
        "examples": {k: v[:5] for k, v in secrets.items()},
        "episode_record_redactions": conv["episodes"]["redactions"],
        "ok": not secrets,
    }
    checks["ok"] = all(v.get("ok", True) for v in checks.values() if isinstance(v, dict))
    (hub / "checks").mkdir(exist_ok=True)
    (hub / "checks/validation.json").write_text(json.dumps(checks, indent=1, default=list))
    print(
        "validate " + json.dumps({k: v.get("ok") for k, v in checks.items() if isinstance(v, dict)})
    )
    if not checks["ok"]:
        raise SystemExit(f"validation failed: see {hub / 'checks/validation.json'}")


# --------------------------------------------------------------------------------------------------- dryrun
def _sample_html(rows: list[dict], out: Path) -> None:
    """The sample rows as one readable page: every text part in full, each image as a small thumbnail."""
    parts = [
        "<!doctype html><meta charset=utf-8><title>100 training rows</title><style>body{font:14px/1.4 system-ui;"
        "max-width:1100px;margin:auto;padding:16px}pre{white-space:pre-wrap;background:#f4f4f4;padding:8px}"
        ".row{border-top:3px solid #333;margin-top:32px}.role{font-weight:bold;margin-top:12px}img{width:200px;"
        "margin:2px}</style>"
    ]
    for n, r in enumerate(rows, 1):
        meta = {k: v for k, v in r.items() if k not in ("messages", "images")}
        parts.append(
            f"<div class=row><h2>{n}. {html.escape(r['id'])}</h2><pre>{html.escape(json.dumps(meta))}</pre>"
        )
        images = iter(r["images"])
        for m in r["messages"]:
            parts.append(f"<div class=role>{m['role']}</div>")
            for p in m["content"]:
                if p["type"] == "text":
                    parts.append(f"<pre>{html.escape(p['text'])}</pre>")
                else:
                    im = next(images)
                    with Image.open(io.BytesIO(im["bytes"])) as pil:
                        buf = io.BytesIO()
                        pil.convert("RGB").resize((200, 150)).save(buf, "JPEG", quality=70)
                    parts.append(
                        f"<img title='{html.escape(im['path'])}' src='data:image/jpeg;base64,"
                        f"{base64.b64encode(buf.getvalue()).decode()}'>"
                    )
        parts.append("</div>")
    out.write_text("".join(parts))


def stage_dryrun(cfg: dict, stage: Path) -> None:
    """What the upload would send, and every config loaded through the card the way the Hub loads it."""
    hub = stage / "hub"
    files = [f for f in hub.rglob("*") if f.is_file()]
    per_folder = collections.Counter(str(f.parent.relative_to(hub)) for f in files)
    loaded = {}
    conv = json.loads((stage / "work/convert.json").read_text())
    for name, splits in (
        ("sft", conv["splits"]),
        ("episodes", conv["splits"]),
        ("eval_items", cfg["eval_items"]["splits"]),
        ("general_check", ("items",)),
    ):
        for split in splits:
            ds = datasets.load_dataset(str(hub), name, split=split, streaming=True)
            loaded[f"{name}/{split}"] = sorted(next(iter(ds)).keys())[:6]
    sample_n = int(cfg["card"]["sample_rows"])
    sft = datasets.load_dataset(str(hub), "sft", split="train", streaming=True)
    total = conv["sft"]["rows"]["train"]
    pick = set(random.Random(0).sample(range(total), min(sample_n, total)))
    sample = [
        r
        for i, r in enumerate(
            sft.cast_column("images", datasets.List(datasets.Image(decode=False)))
        )
        if i in pick
    ]
    _sample_html(sample, stage / "work/sample.html")
    with (stage / "work/sample.jsonl").open("w") as f:
        for r in sample:
            f.write(json.dumps({**r, "images": [im["path"] for im in r["images"]]}) + "\n")
    card_secrets: dict[str, list] = {}
    _secrets((hub / "README.md").read_text(), card_secrets)
    if card_secrets:
        raise SystemExit(f"the card contains {sorted(card_secrets)}: {card_secrets}")
    biggest = max(files, key=lambda f: f.stat().st_size)
    summary = {
        "files": len(files),
        "bytes": sum(f.stat().st_size for f in files),
        "largest_file": [str(biggest.relative_to(hub)), biggest.stat().st_size],
        "files_per_folder": dict(per_folder),
        "within_hub_limits": len(files) < 100_000
        and max(per_folder.values()) < 10_000
        and biggest.stat().st_size < 50_000_000_000,
        "loaded_through_card": loaded,
        "sample": {
            "rows": len(sample),
            "html": str(stage / "work/sample.html"),
            "row_indices_seed": 0,
        },
        "upload_command": f"python -m dataset.publish.upload {hub} --repo {cfg['repo_id']} --private --i-confirm-upload",
    }
    (stage / "work/dryrun.json").write_text(json.dumps(summary, indent=1))
    print("dryrun " + json.dumps({k: v for k, v in summary.items() if k != "loaded_through_card"}))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("config", type=Path)
    p.add_argument(
        "stage", type=Path, help="working folder: source/, hub/ (what would be uploaded), work/"
    )
    p.add_argument("--stage", dest="only", default="all", choices=["all", *STAGES])
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    stage = a.stage.resolve()
    for name in STAGES if a.only == "all" else (a.only,):
        print(f"stage {name} start {time.strftime('%Y-%m-%dT%H:%M:%S')}", flush=True)
        if name == "collect":
            stage_collect(cfg, stage)
        elif name == "convert":
            stage_convert(cfg, stage, a.workers)
        elif name == "validate":
            stage_validate(cfg, stage, a.workers)
        elif name == "card":
            write_card(cfg, stage)
        else:
            stage_dryrun(cfg, stage)


if __name__ == "__main__":
    main()
