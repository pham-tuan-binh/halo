"""Stage the Space repository: a self-contained folder that becomes the Space with one upload.

    python abc-halo/space/build.py --out ~/abc-space-build     # from the checkout, any Python >= 3.11

A Space is its own git repo with no access to this monorepo, so the packages go in as a vendored
copy of this checkout's sources: ``vendor/halo`` (Halo's package, Apache-2.0, with its licence),
``vendor/abc_harness``, ``vendor/abc_rl``, ``vendor/abc_halo`` and ``vendor/fetch_abc.py`` (the
Docker build fetches ABC at its pinned commit with it). Contracts are copied into ``contracts/``.
``BUILD.json`` records the commit the copy came from. The folder is checked before it is written:
no symlink, no nested ``.git``, no file over 200 KB, no data or image file, nothing that looks like a
credential. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

SPACE = Path(__file__).resolve().parent
ABC_HALO = SPACE.parent
CHECKOUT = ABC_HALO.parent
PACKAGES = ABC_HALO / "packages"
#: (source, destination inside the Space).
VENDORED = (
    (CHECKOUT / "halo", "vendor/halo"),
    (PACKAGES / "abc-harness/src/abc_harness", "vendor/abc_harness"),
    (PACKAGES / "abc-rl/src/abc_rl", "vendor/abc_rl"),
    (PACKAGES / "abc-halo-env/src/abc_halo", "vendor/abc_halo"),
)
FILES = (
    (SPACE / "app.py", "app.py"),
    (SPACE / "README.md", "README.md"),
    (SPACE / "Dockerfile", "Dockerfile"),
    (SPACE / "requirements.txt", "requirements.txt"),
    (ABC_HALO / "pipeline/fetch_abc.py", "vendor/fetch_abc.py"),
    (CHECKOUT / "LICENSE", "vendor/halo-LICENSE"),
    (CHECKOUT / "APACHE-2.0.txt", "vendor/halo-APACHE-2.0.txt"),
)
#: name -> contract YAML. The first is the default in the UI; ABC_SPACE_CONTRACTS overrides.
CONTRACTS = {
    "signal-v3": ABC_HALO / "baseline-sample/signal/configs/signal-v3.yaml",
    "signal-v2-frozen": ABC_HALO / "baseline-sample/signal/configs/signal-v2-frozen.yaml",
    "grpo-pilot-9b-reach": ABC_HALO / "configs/grpo-pilot-9b-reach.yaml",
}
MAX_BYTES = 200 * 1024
_SKIP_DIRS = {"__pycache__", "tests", ".pytest_cache", ".ruff_cache"}
_DATA_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".mp4",
    ".jsonl",
    ".parquet",
    ".npz",
    ".npy",
    ".pt",
    ".safetensors",
    ".bin",
    ".tar",
    ".gz",
    ".zip",
    ".pkl",
}
_SECRET = re.compile(
    r"(hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)


def _copy_tree(src: Path, dst: Path) -> None:
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if any(part in _SKIP_DIRS for part in rel.parts) or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            raise SystemExit(f"symlink in a vendored package: {path}")
        target = dst / rel
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def check(root: Path) -> list[str]:
    """Problems that keep the folder from being published (empty when it is fine)."""
    problems = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.is_symlink():
            problems.append(f"symlink: {rel}")
        elif path.name == ".git":
            problems.append(f"nested git: {rel}")
        elif path.is_file():
            size = path.stat().st_size
            if size > MAX_BYTES:
                problems.append(f"over 200 KB ({size:,} B): {rel}")
            if path.suffix.lower() in _DATA_SUFFIXES:
                problems.append(f"data or image file: {rel}")
            if path.name.startswith(".env"):
                problems.append(f"env file: {rel}")
            text = path.read_bytes().decode("utf-8", errors="ignore")
            if _SECRET.search(text):
                problems.append(f"looks like a credential: {rel}")
    return problems


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(CHECKOUT), *args], capture_output=True, text=True, check=False
    ).stdout.strip()


def build(out: Path) -> dict:
    if out.exists():
        if not (out / "BUILD.json").is_file():
            raise SystemExit(f"{out} exists and is not an earlier build; refusing to overwrite it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    _copy_tree(SPACE / "abc_space", out / "abc_space")
    for src, dst in VENDORED:
        _copy_tree(src, out / dst)
    for src, dst in FILES:
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out / dst)
    (out / "contracts").mkdir()
    for name, src in CONTRACTS.items():
        shutil.copy2(src, out / "contracts" / f"{name}.yaml")
    dirty = _git("status", "--porcelain", "--", "halo", "abc-halo/packages", "abc-halo/space")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    record = {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(dirty),
        "files": len(files),
        "bytes": sum(p.stat().st_size for p in files),
        "sha256": hashlib.sha256(
            b"".join(p.relative_to(out).as_posix().encode() + p.read_bytes() for p in files)
        ).hexdigest(),
        "contracts": list(CONTRACTS),
    }
    (out / "BUILD.json").write_text(json.dumps(record, indent=1) + "\n")
    problems = check(out)
    if problems:
        raise SystemExit("refusing this build:\n  " + "\n  ".join(problems))
    return record


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--out", type=Path, required=True, help="Folder to write (outside the repository)."
    )
    args = p.parse_args()
    out = args.out.expanduser().resolve()
    if CHECKOUT in out.parents or out == CHECKOUT:
        raise SystemExit("--out must be outside the repository (the Space is its own repo)")
    record = build(out)
    print(json.dumps(record), file=sys.stdout)
    if record["dirty"]:
        print(
            "note: the checkout has uncommitted changes under the vendored paths", file=sys.stderr
        )


if __name__ == "__main__":
    main()
