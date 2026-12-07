"""Verify the explicit split pair and every referenced GCS object, then emit a mount manifest."""

import argparse
import base64
import hashlib
import http.client
import json
import lzma
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode

from verify_images import REMOTE, collect

WARM = "gs://abc-gwarm-data-c3-0/images/"
INSTRUCTIONS = (
    "Decompress the explicit train and validation files into separate JSONL files. Preserve the "
    "existing split. Mount or copy each source prefix at its paired mount_at path, preserving "
    "the object path suffix."
)


def objects(root, token):
    """List published metadata using the same gcloud identity as verify_images."""
    bucket, prefix = root.removeprefix("gs://").split("/", 1)
    params = {
        "prefix": prefix,
        "fields": "nextPageToken,items(name,size,md5Hash)",
        "maxResults": 1000,
    }
    conn = http.client.HTTPSConnection("storage.googleapis.com", timeout=45)
    try:
        while True:
            url = f"/storage/v1/b/{bucket}/o?" + urlencode(params)
            for attempt in range(5):
                try:
                    conn.request("GET", url, headers={"Authorization": "Bearer " + token})
                    response = conn.getresponse()
                    if response.status != 200:
                        raise RuntimeError(f"HTTP {response.status} listing {root}")
                    page = json.loads(response.read())
                    break
                except (OSError, http.client.HTTPException, RuntimeError):
                    conn.close()
                    if attempt == 4:
                        raise
                    time.sleep(0.5 * (attempt + 1))
            for item in page.get("items", []):
                yield item["name"].removeprefix(prefix), int(item["size"]), item.get("md5Hash")
            if "nextPageToken" not in page:
                break
            params["pageToken"] = page["nextPageToken"]
    finally:
        conn.close()


def verify_root(tag, refs, image_stats, local_warm, token):
    root = WARM if tag == "gwarm" else REMOTE[tag] + "/images/"
    missing = set(refs)
    total_bytes = 0
    for name, size, md5 in objects(root, token):
        if name not in missing:
            continue
        if size <= 24:
            raise ValueError(f"Truncated object {root}{name}")
        if tag == "gwarm":
            path = local_warm / name
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "md5").digest()
            if size != path.stat().st_size or base64.b64encode(digest).decode() != md5:
                raise ValueError(f"Local/remote checksum mismatch for {path}")
        total_bytes += size
        missing.remove(name)
        if not missing:
            break
    if missing:
        raise ValueError(f"{len(missing)} missing objects under {root}, including {min(missing)}")
    verified = (sum(refs.values()), len(refs), total_bytes)
    if verified != tuple(image_stats[k] for k in ("references", "distinct", "distinct_bytes")):
        raise ValueError(f"GCS inventory disagrees with image audit for {tag}")
    info = {
        "source": root,
        "mount_at": f"/MIX/images/{tag}/",
        "references": verified[0],
        "verified_remote_objects": len(refs),
        "verified_remote_bytes": total_bytes,
    }
    if tag == "gwarm":
        info.update(local_fallback=str(local_warm) + "/", local_files_matching_remote_md5=len(refs))
    return info


def split_info(path):
    with path.open("rb") as f:
        compressed = hashlib.file_digest(f, "sha256").hexdigest()
    with lzma.open(path, "rb") as f:
        raw = hashlib.sha256()
        size = 0
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            raw.update(chunk)
            size += len(chunk)
    return {
        "local": str(path.resolve()),
        "compression": "xz",
        "sha256": compressed,
        "uncompressed_sha256": raw.hexdigest(),
        "uncompressed_bytes": size,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--gwarm", type=Path, default=Path("data/gemma-warm/images"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.directory
    warm = args.gwarm.resolve()
    paths = {name: out / (name + ".jsonl.xz") for name in ("train", "validation")}
    split_data = {name: split_info(path) for name, path in paths.items()}
    digests = {path.name: split_data[name]["sha256"] for name, path in paths.items()}
    image_audit = json.loads((out / "image-audit.json").read_text())
    build = json.loads((out / "build.json").read_text())
    if digests != build["sha256"] or digests != image_audit["compressed_sha256"]:
        raise ValueError("Split files differ from the build or image audit")
    refs, _ = collect(paths.values())
    if set(refs) != set(image_audit["by_root"]):
        raise ValueError("Source tags differ from the image audit")
    token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {
            tag: pool.submit(verify_root, tag, names, image_audit["by_root"][tag], warm, token)
            for tag, names in refs.items()
        }
        mounts = {tag: futures[tag].result() for tag in sorted(futures)}
    for path in paths.values():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digests[path.name]:
                raise ValueError(f"Split changed while verifying the image roots: {path}")
    manifest = {
        "candidate": out.name,
        "verified_utc": datetime.now(UTC).isoformat(),
        "splits": split_data,
        "image_roots": mounts,
        "instructions": INSTRUCTIONS,
    }
    destination = args.output or (out / "handoff-roots.json")
    with NamedTemporaryFile("w", dir=destination.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            json.dump(manifest, tmp, indent=2)
            tmp.write("\n")
            tmp.flush()
            name.chmod(0o644)
            name.replace(destination)
        finally:
            name.unlink(missing_ok=True)
    print(f"{len(mounts)} source roots verified for {destination}")


if __name__ == "__main__":
    main()
