"""Download ABC (our fork) at its pinned commit and its simulator assets: plain HTTPS, no git, no pip.

    python abc-halo/pipeline/fetch_abc.py --root ~/.cache/abc-halo/abc        # every sim asset package
    python abc-halo/pipeline/fetch_abc.py --source-only                      # source only (fake backend)

The source comes from GitHub's tarball endpoint for the pinned commit, so the host needs
neither git nor credentials. Assets come from ABC's own ``prepare.py`` (sha256-checked
tarballs from abc-data.timehorizons.org), called in-process with a stand-in for ``tyro``,
which ``prepare.py`` imports only to declare its CLI: nothing is installed. Standard
library only; any Python >= 3.10. A finished fetch writes ``.abc_halo_fetch.json`` and
a rerun skips what is already there.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import types
import urllib.request
from pathlib import Path

#: Our fork of amazon-far/abc (FORK_NOTES.md there); public.
ABC_REPOSITORY = "pham-tuan-binh/abc"
#: The same commit as ``abc_rl.upstream.PINNED_REVISION``.
ABC_COMMIT = "2ed89fea74c06b7dc168f94a2fd8dc900381e844"
_STAMP = ".abc_halo_fetch.json"


def default_root() -> Path:
    """``ABC_ROOT`` if set, else a per-commit directory under ``~/.cache/abc-halo``."""
    env = os.environ.get("ABC_ROOT")
    if env:
        return Path(env).expanduser()
    return Path("~/.cache/abc-halo").expanduser() / f"abc-{ABC_COMMIT[:7]}"


def _download_source(root: Path) -> None:
    url = f"https://codeload.github.com/{ABC_REPOSITORY}/tar.gz/{ABC_COMMIT}"
    t0 = time.monotonic()
    with urllib.request.urlopen(url, timeout=300) as response:
        blob = response.read()
    staging = root.with_name(root.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        archive.extractall(staging, filter="data")
    (top,) = list(staging.iterdir())  # GitHub wraps the tree in <repo>-<sha>/
    if root.exists():
        # Keep previously unpacked assets: move them into the fresh tree.
        old_models = root / "abc_sim" / "models" / "assets"
        if old_models.exists():
            shutil.move(str(old_models), top / "abc_sim" / "models" / "assets")
        shutil.rmtree(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    top.rename(root)
    staging.rmdir()
    print(f"source url={url} bytes={len(blob)} wall_s={time.monotonic() - t0:.1f}")


def _assets_installed(root: Path) -> bool:
    """Whether prepare.py already unpacked asset packages here (its marker directory is non-empty)."""
    marker = root / "abc_sim" / "models" / "assets" / ".abc_sim_asset_packages"
    return marker.is_dir() and any(marker.iterdir())


def _tyro_stand_in() -> types.ModuleType:
    """Enough of ``tyro`` for ``prepare.py`` to import: its dataclass uses ``tyro.conf.arg``."""
    module = types.ModuleType("tyro")
    module.conf = types.SimpleNamespace(arg=lambda **_: None)
    module.cli = None
    return module


def _prepare_assets(root: Path) -> int:
    sys.modules.setdefault("tyro", _tyro_stand_in())
    sys.path.insert(0, str(root))
    cwd = os.getcwd()
    os.chdir(root)
    try:
        import prepare  # noqa: PLC0415  ABC's own script, importable only once downloaded

        # --sim: every asset package of the manifest (about 0.5 GB), no checkpoints, no episodes.
        try:
            return int(prepare.main(prepare.PrepareConfig(sim=True)) or 0)
        except SystemExit as exc:  # prepare.main ends with SystemExit on some paths, 0 on success
            return 0 if exc.code in (None, 0) else 1
    finally:
        os.chdir(cwd)


def fetch(root: Path, *, assets: bool = True) -> None:
    stamp = root / _STAMP
    done = json.loads(stamp.read_text()) if stamp.exists() else {}
    if not done and root.exists() and any(root.iterdir()):
        # Never replace a directory this script did not create; a git checkout is used as it is.
        if not (root / "abc_sim" / "__init__.py").is_file():
            raise SystemExit(f"{root} exists and is not an ABC checkout; pass another --root")
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        if head != ABC_COMMIT:
            print(f"warning: {root} is at {head[:7] or 'unknown'}, the pin is {ABC_COMMIT[:7]}")
        done = {"commit": head or None, "repository": "existing checkout", "assets": None}
    elif done.get("commit") != ABC_COMMIT:
        _download_source(root)
        done = {"commit": ABC_COMMIT, "repository": ABC_REPOSITORY, "assets": None}
        stamp.write_text(json.dumps(done, indent=2) + "\n")
    if not assets:
        print(f"abc_root={root} commit={(done['commit'] or '?')[:7]} assets=skipped")
        return
    existing = done["repository"] == "existing checkout"
    if done.get("assets") == "sim" or (existing and _assets_installed(root)):
        print(f"abc_root={root} commit={(done['commit'] or '?')[:7]} assets=cached")
        return
    t0 = time.monotonic()
    failed = _prepare_assets(root)
    if failed:
        raise SystemExit(f"{failed} ABC asset packages failed to install under {root}")
    done["assets"] = "sim"
    if not existing:
        stamp.write_text(json.dumps(done, indent=2) + "\n")
    print(f"abc_root={root} commit={ABC_COMMIT[:7]} assets=sim wall_s={time.monotonic() - t0:.1f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", type=Path, default=None, help="Target directory (default: ABC_ROOT).")
    p.add_argument(
        "--source-only",
        action="store_true",
        help="Only the source (a few MB): enough for the fake backend.",
    )
    args = p.parse_args()
    p_assets = not args.source_only
    root = (args.root or default_root()).expanduser().resolve()
    fetch(root, assets=p_assets)
    print(f"done: export ABC_ROOT={root}")


if __name__ == "__main__":
    main()
