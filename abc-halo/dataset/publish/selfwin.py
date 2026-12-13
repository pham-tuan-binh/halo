#!/usr/bin/env python
"""Publish the self-training wins as the ``selfwin`` config of the dataset repo, in the ``sft`` config's row format.

    python -m dataset.publish.selfwin convert TRAIN_JSONL OUT --rollouts gs://abc-one-ckpt-0/selfwin/rollouts
    python -m dataset.publish.selfwin upload OUT --repo OWNER/NAME --i-confirm-upload
    python -m dataset.publish.selfwin card OUT --repo OWNER/NAME --i-confirm-upload

``TRAIN_JSONL`` is the file stage 3 trained on (``$ROOT/sft-data/train.jsonl``): the wins (``origin == "selfwin"``)
mixed with teacher rows. Only the wins are published; the teacher rows are already in ``sft`` and their ids are listed
in ``selfwin/teacher-ids.txt``. ``convert`` works one rollout chunk at a time (copy the wins' image folders, write one
Parquet file, delete the images), so it needs the disk of the output plus one chunk. ``upload`` sends ``OUT/selfwin``
and reads the file list back; it changes nothing else in the repo. The token comes from ``HF_TOKEN`` or
``hf auth login``.
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi

from dataset.publish.publish import PathMap, _features, _image_parts, _to_hub_row

ROW_GROUP_BYTES = 64 * 1024 * 1024


def _chunk(row: dict) -> str:
    """The rollout chunk a win came from: the folder above ``images`` in its image paths."""
    parts = Path(_image_parts(json.loads(row["messages"]))[0]).parts
    return parts[parts.index("images") - 1]


def convert(train: Path, out: Path, rollouts: str) -> None:
    wins = [r for r in map(json.loads, train.open()) if r.get("origin") == "selfwin"]
    teacher = [r["id"] for r in map(json.loads, train.open()) if r.get("origin") != "selfwin"]
    by_chunk = collections.defaultdict(list)
    for r in wins:
        by_chunk[_chunk(r)].append(r)
    keys = list(dict.fromkeys(k for r in wins for k in r if k != "messages"))
    feats = _features(pa.Table.from_pylist([{k: r.get(k) for k in keys} for r in wins]).schema)
    schema = feats.arrow_schema
    example = Path(_image_parts(json.loads(wins[0]["messages"]))[0])
    paths = PathMap.__new__(PathMap)
    paths.prefix = str(Path(*example.parts[: example.parts.index("images") - 1]))
    hub, tmp = out / "selfwin", out / "images"
    hub.mkdir(parents=True, exist_ok=True)
    (hub / "teacher-ids.txt").write_text("\n".join(teacher) + "\n")
    files, n = [], len(by_chunk)
    for i, (chunk, rows) in enumerate(sorted(by_chunk.items())):
        name = f"train-{i:05d}-of-{n:05d}.parquet"
        if (hub / name).exists():
            files.append({"file": name, "chunk": chunk, "rows": len(rows)})
            continue
        (tmp / chunk / "images").mkdir(parents=True, exist_ok=True)
        urls = "\n".join(f"{rollouts}/{chunk}/images/{r['episode']}" for r in rows)
        subprocess.run(
            ["gcloud", "storage", "cp", "-r", "-I", str(tmp / chunk / "images"), "--quiet"],
            input=urls,
            text=True,
            check=True,
            capture_output=True,
        )
        part = hub / (name + ".part")
        with pq.ParquetWriter(part, schema, compression="zstd") as w:
            batch, size = [], 0
            for r in rows:
                row = _to_hub_row(r, paths, tmp)
                batch.append(feats.encode_example({k: row.get(k) for k in feats}))
                size += sum(len(im["bytes"]) for im in row["images"])
                if size >= ROW_GROUP_BYTES:
                    w.write_table(
                        pa.Table.from_pylist(batch, schema=schema), row_group_size=len(batch)
                    )
                    batch, size = [], 0
            if batch:
                w.write_table(pa.Table.from_pylist(batch, schema=schema), row_group_size=len(batch))
        part.rename(hub / name)
        shutil.rmtree(tmp / chunk)
        files.append({"file": name, "chunk": chunk, "rows": len(rows)})
        print(f"{name} chunk={chunk} rows={len(rows)}", flush=True)
    stats = {
        "rows": len(wins),
        "images": sum(len(_image_parts(json.loads(r["messages"]))) for r in wins),
        "by_rung": dict(collections.Counter(r["rung"] for r in wins)),
        "by_family": dict(collections.Counter(r["family"] for r in wins)),
        "teacher_rows_mixed_in": len(teacher),
        "run_prefix_replaced": paths.prefix,
        "files": files,
    }
    (hub / "report.json").write_text(json.dumps(stats, indent=1))
    print(f"convert rows={stats['rows']} images={stats['images']} files={len(files)}")


def upload(out: Path, repo: str) -> None:
    api = HfApi()
    report = json.loads((out / "selfwin/report.json").read_text())
    rows = sum(
        pq.ParquetFile(out / "selfwin" / f["file"]).metadata.num_rows for f in report["files"]
    )
    if rows != report["rows"]:
        raise SystemExit(
            f"refused: the Parquet files hold {rows} rows, the report says {report['rows']}"
        )
    api.upload_large_folder(
        repo_id=repo, repo_type="dataset", folder_path=str(out), allow_patterns=["selfwin/*"]
    )
    local = {
        f"selfwin/{f.name}": f.stat().st_size for f in (out / "selfwin").iterdir() if f.is_file()
    }
    remote = {
        f.path: f.size
        for f in api.list_repo_tree(repo, repo_type="dataset", path_in_repo="selfwin")
    }
    bad = sorted(k for k, v in local.items() if remote.get(k) != v)
    if bad:
        raise SystemExit(f"the Hub differs from the folder for {bad}")
    print(f"upload ok files={len(local)} rows={rows} revision={api.dataset_info(repo).sha}")


def _section(report: dict, parquet_bytes: int) -> str:
    rung = ", ".join(
        f"{k} {v:,}" for k, v in sorted(report["by_rung"].items(), key=lambda x: -x[1])
    )
    family = ", ".join(
        f"{k} {v:,}" for k, v in sorted(report["by_family"].items(), key=lambda x: -x[1])
    )
    return f"""## The model's own wins (`selfwin`)

The rows above come from the scripted teacher. These do not: they are episodes the model itself played and won.
After the SFT and RL stages the model played new scenes unaided, with only its own `done()` ending an episode. An
episode is kept when the model called `done()`, the task's own check passed on the settled final state, and the
episode took no more turns than the median win of its rung. The last training stage mixed these rows with
{report["teacher_rows_mixed_in"]:,} teacher rows from `sft`, whose ids are in `selfwin/teacher-ids.txt`.

| Config | Split | Rows |
|---|---|---|
| `selfwin` | train | {report["rows"]:,} |

- {report["images"]:,} embedded images, {parquet_bytes:,} bytes of Parquet in {len(report["files"])} files, one per
  rollout chunk (`selfwin/report.json`).
- By rung: {rung}.
- By family: {family}.
- Same fields as `sft`, with `origin = "selfwin"`. The text is the model's, not the teacher's: its readings can be
  wrong even in an episode that ends in a pass.
- These rows went through the wording, privileged-number, contamination and secret checks of the training pipeline,
  not through this card's "How it was checked" section, which covers the teacher's configs.

```python
wins = load_dataset("{{repo}}", "selfwin", split="train")
```

"""


def card(out: Path, repo: str) -> None:
    """Add the ``selfwin`` config and its section to the card on the Hub; a second run changes nothing."""
    api = HfApi()
    report = json.loads((out / "selfwin/report.json").read_text())
    size = sum((out / "selfwin" / f["file"]).stat().st_size for f in report["files"])
    text = Path(api.hf_hub_download(repo, "README.md", repo_type="dataset")).read_text()
    if "config_name: selfwin" in text:
        print("card already has selfwin")
        return
    config = "- config_name: selfwin\n  data_files:\n  - split: train\n    path: selfwin/train-*.parquet\n"
    head, body = text.split("\n---\n", 1)
    if "\n## Known limits\n" not in body or "\nconfigs:\n" not in head:
        raise SystemExit("the card's layout changed: add the config and the section by hand")
    body = body.replace(
        "\n## Known limits\n",
        "\n" + _section(report, size).replace("{repo}", repo) + "## Known limits\n",
        1,
    )
    api.upload_file(
        path_or_fileobj=(head + "\n" + config + "---\n" + body).encode(),
        path_in_repo="README.md",
        repo_id=repo,
        repo_type="dataset",
        commit_message="Card: the selfwin config",
    )
    print(f"card ok revision={api.dataset_info(repo).sha}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("train", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--rollouts", required=True, help="gs:// folder of the rollout chunks")
    for name in ("upload", "card"):
        u = sub.add_parser(name)
        u.add_argument("out", type=Path)
        u.add_argument("--repo", required=True)
        u.add_argument(
            "--i-confirm-upload", action="store_true", help="the participant approved this upload"
        )
    a = p.parse_args()
    if a.cmd == "convert":
        convert(a.train, a.out, a.rollouts)
    elif not a.i_confirm_upload:
        raise SystemExit(
            "refused: pass --i-confirm-upload once the participant has approved this upload"
        )
    elif a.cmd == "upload":
        upload(a.out, a.repo)
    else:
        card(a.out, a.repo)


if __name__ == "__main__":
    main()
