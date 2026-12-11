#!/usr/bin/env python
"""Check the competition's repository limits; exit 1 on any violation.

    python abc-halo/pipeline/check_repo_limits.py            # tracked and addable files, history since base_commit

- no tracked file over 10 MB (the App leaves it out);
- the objects added since ``base_commit`` (history included) under 90 MB together (the rule
  says 100 MB; the lead keeps a margin);
- no symlink, submodule or nested ``.git`` under ``abc-halo/`` (tracked or addable);
- no secret-looking string in a tracked or addable file of ``abc-halo/`` or ``competition/``,
  and no tracked ``.env``.

"Addable" means untracked and not ignored: what a careless ``git add`` would take.
Standard library only; needs git.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_FILE_BYTES = 10 * 1024 * 1024
#: The rule says 100 MB; the lead keeps a 10 MB margin.
MAX_CHANGE_BYTES = 90 * 1024 * 1024
OWN_TREES = ("abc-halo/", "competition/")

SECRET_PATTERNS = {
    "huggingface token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "openai/openrouter key": re.compile(r"\bsk-(?:or-v1-|proj-)?[A-Za-z0-9_-]{32,}\b"),
    "anthropic key": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
    "github token": re.compile(
        r"\b(?:ghp|gho|ghs|ghu|ghr)_[A-Za-z0-9]{36}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b"
    ),
    "aws access key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "google api key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "slack token": re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"),
    "gcp service account": re.compile(r'"private_key_id"\s*:\s*"[0-9a-f]{20,}"'),
    "wandb key": re.compile(r"\bWANDB_API_KEY\s*=\s*['\"]?[0-9a-f]{40}\b"),
}


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout


def _files(*args: str) -> list[str]:
    return [p for p in _git("ls-files", "-z", *args).split("\0") if p]


def _base_commit() -> str | None:
    manifest = REPO_ROOT / "competition" / "submission.yaml"
    if not manifest.exists():
        return None
    m = re.search(r'^base_commit: "([0-9a-f]{40})"', manifest.read_text(), re.M)
    return m.group(1) if m else None


def check() -> list[str]:
    problems: list[str] = []
    tracked = _files()
    addable = _files("--others", "--exclude-standard")

    for path in tracked:
        full = REPO_ROOT / path
        if full.is_file() and not full.is_symlink() and full.stat().st_size > MAX_FILE_BYTES:
            problems.append(f"file over 10 MB: {path} ({full.stat().st_size / 2**20:.1f} MB)")
    for path in addable:
        full = REPO_ROOT / path
        if full.is_file() and full.stat().st_size > MAX_FILE_BYTES:
            problems.append(f"addable file over 10 MB (keep it out of git): {path}")

    for line in _git("ls-files", "-s", "abc-halo").splitlines():
        mode, _, _, path = line.split(maxsplit=3)
        if mode == "120000":
            problems.append(f"tracked symlink: {path}")
        if mode == "160000":
            problems.append(f"submodule: {path}")
    for path in tracked + addable:
        if not path.startswith("abc-halo/"):
            continue
        if (REPO_ROOT / path).is_symlink():
            problems.append(f"symlink: {path}")
        if "/.git/" in f"/{path}" or path.endswith("/.git"):
            problems.append(f"nested .git: {path}")

    for path in tracked:
        if Path(path).name == ".env" or Path(path).name.startswith(".env."):
            if not path.endswith(".env.example"):
                problems.append(f"tracked env file: {path}")
    for path in tracked + addable:
        if not path.startswith(OWN_TREES):
            continue
        full = REPO_ROOT / path
        if not full.is_file() or full.is_symlink() or full.stat().st_size > MAX_FILE_BYTES:
            continue
        try:
            text = full.read_text(errors="ignore")
        except OSError:
            continue
        for name, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                problems.append(f"secret-looking string ({name}): {path}")

    base = _base_commit()
    if base:
        sizes = _git("rev-list", "--objects", f"{base}..HEAD")
        objects = [line.split()[0] for line in sizes.splitlines() if line]
        total = 0
        if objects:
            out = subprocess.run(
                ["git", "cat-file", "--batch-check=%(objecttype) %(objectsize)"],
                cwd=REPO_ROOT,
                input="\n".join(objects),
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            total = sum(
                int(s) for t, s in (line.split() for line in out.splitlines()) if t == "blob"
            )
        limit_mb = MAX_CHANGE_BYTES / 2**20
        print(
            f"history base={base[:8]} added_blob_bytes={total} ({total / 2**20:.1f} MB; fail above {limit_mb:.0f})"
        )
        if total > MAX_CHANGE_BYTES:
            problems.append(
                f"objects added since base_commit total {total / 2**20:.1f} MB > {limit_mb:.0f} MB"
            )
    return problems


def main() -> None:
    problems = check()
    for p in problems:
        print(f"FAIL {p}")
    print(f"repo_limits {'ok' if not problems else 'failed'} problems={len(problems)}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
