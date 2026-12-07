"""Resolve every fixed-mix image against the renderer's local or GCS image root."""

import argparse
import gzip
import hashlib
import json
import lzma
import struct
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PurePosixPath

from PIL import Image
from sources import SOURCES

REMOTE = {tag: f"gs://abc-teacher-v6-0/{root}/sft-c3" for tag, root in SOURCES.items()}
SIZE = (640, 480)


def png_size(header):
    if len(header) != 24 or header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
        raise ValueError("Invalid PNG header")
    return struct.unpack(">II", header[16:24])


def sample_pixels(data):
    with Image.open(BytesIO(data)) as image:
        if image.format != "PNG" or image.size != SIZE:
            raise ValueError(
                f"Unexpected sample format or dimensions: {image.format}, {image.size}"
            )
        extrema = image.convert("RGB").getextrema()
        if all(lo == hi for lo, hi in extrema):
            raise ValueError("Uniform sample image")
    return {"sha256": hashlib.sha256(data).hexdigest(), "rgb_extrema": extrema}


def inventory(index_dir, tag, refresh):
    path = index_dir / (tag + ".tsv.gz")
    if path.exists() and not refresh:
        return path
    prefix = REMOTE[tag] + "/images/"
    tmp = path.with_suffix(".gz.tmp")
    with (
        gzip.open(tmp, "wt", compresslevel=2) as output,
        subprocess.Popen(
            ["gcloud", "storage", "ls", "-l", prefix + "**"],
            stdout=subprocess.PIPE,
            text=True,
        ) as proc,
    ):
        for line in proc.stdout:
            parts = line.strip().split(maxsplit=2)
            if len(parts) == 3 and parts[0].isdecimal() and parts[2].endswith(".png"):
                size, _, name = parts
                if not name.startswith(prefix):
                    raise ValueError(f"Unexpected listing entry {name}")
                output.write(f"{size}\t{name[len(prefix) :]}\n")
        if proc.wait():
            raise RuntimeError(f"Failed to list {tag}")
    tmp.replace(path)
    return path


def collect(files):
    refs = defaultdict(Counter)
    splits = {}
    for file in files:
        paths = set()
        with lzma.open(file, "rt") as f:
            for line in f:
                row = json.loads(line)
                n = 0
                for message in json.loads(row["messages"]):
                    if not isinstance(message["content"], list):
                        continue
                    for part in message["content"]:
                        if part["type"] != "image":
                            continue
                        image = PurePosixPath(part["image"])
                        rel = image.relative_to("/MIX/images")
                        if len(rel.parts) < 2 or ".." in rel.parts or rel.suffix != ".png":
                            raise ValueError(f"Invalid image reference {image}")
                        tag, *components = rel.parts
                        name = "/".join(components)
                        refs[tag][name] += 1
                        paths.add(str(rel))
                        n += 1
                if n != row["n_images"] or n == 0:
                    raise ValueError(f"Image count mismatch for {row['id']}")
        for previous in splits.values():
            if previous & paths:
                raise ValueError("Image path shared between partitions")
        splits[file.name] = paths
    return refs, {file: len(paths) for file, paths in splits.items()}


def check_remote(tag, refs, index_dir, refresh):
    index = inventory(index_dir, tag, refresh)
    missing = set(refs)
    total_bytes = 0
    with gzip.open(index, "rt") as f:
        for line in f:
            size_text, name = line.rstrip("\n").split("\t", 1)
            if name not in missing:
                continue
            size = int(size_text)
            if size <= 24:
                raise ValueError(f"Empty or truncated image in {tag}/{name}")
            total_bytes += size
            missing.remove(name)
    if missing:
        raise ValueError(f"{len(missing)} missing objects for {tag}, e.g. {min(missing)}")

    stage = REMOTE[tag]
    manifest = json.loads(
        subprocess.check_output(["gcloud", "storage", "cat", stage + "/manifest.json"])
    )
    if tuple(reversed(manifest["environment_kwargs"]["image_size"])) != SIZE:
        raise ValueError(f"Unexpected image geometry in {tag} renderer manifest")
    # Decode a complete PNG from each camera represented in this source.
    samples = {}
    for name in sorted(refs):
        camera = (
            "left_wrist"
            if "left_wrist" in name
            else "right_wrist"
            if "right_wrist" in name
            else "top"
        )
        if camera not in samples:
            samples[camera] = name
    pixels = {
        camera: sample_pixels(
            subprocess.check_output(["gcloud", "storage", "cat", stage + "/images/" + name])
        )
        for camera, name in samples.items()
    }

    return {
        "references": sum(refs.values()),
        "distinct": len(refs),
        "distinct_bytes": total_bytes,
        "renderer_dimensions": SIZE,
        "sampled_headers": samples,
        "decoded_samples": pixels,
        "inventory_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
    }


def check_local(refs, root):
    total = 0
    for name in refs:
        path = root / name
        with path.open("rb") as f:
            size = png_size(f.read(24))
        if size != SIZE or path.stat().st_size <= 24:
            raise ValueError(f"Invalid image {path}: {size}")
        total += path.stat().st_size
    sample = min(refs)
    return {
        "references": sum(refs.values()),
        "distinct": len(refs),
        "distinct_bytes": total,
        "individual_headers_checked": len(refs),
        "dimensions": SIZE,
        "decoded_sample": {"name": sample, **sample_pixels((root / sample).read_bytes())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--gwarm", type=Path, default=Path("data/gemma-warm/images"))
    parser.add_argument(
        "--refresh-index",
        action="store_true",
        help="Fetch new source listings even if a previous audit cached them",
    )
    args = parser.parse_args()
    files = [args.directory / (part + ".jsonl.xz") for part in ("train", "validation")]
    refs, splits = collect(files)
    index_dir = args.directory / "image-index"
    index_dir.mkdir(exist_ok=True)
    result = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            tag: pool.submit(check_local, names, args.gwarm)
            if tag == "gwarm"
            else pool.submit(check_remote, tag, names, index_dir, args.refresh_index)
            for tag, names in refs.items()
        }
        for tag, task in futures.items():
            result[tag] = task.result()
    report = {
        "by_root": result,
        "distinct_images_per_split": splits,
        "overlap": 0,
        "compressed_sha256": {
            file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files
        },
    }
    (args.directory / "image-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
