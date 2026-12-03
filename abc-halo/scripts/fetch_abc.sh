#!/usr/bin/env bash
# Clone ABC (our fork of amazon-far/abc, FORK_NOTES.md there) at the pinned commit and install its simulator assets.
#
#   bash abc-halo/scripts/fetch_abc.sh            # into abc-halo/.abc (git-ignored), every asset package
#   ABC_ROOT=/data/abc bash abc-halo/scripts/fetch_abc.sh
#   ABC_ASSETS="--sim-task put_plastic_bottles_in_bin inhand_transfer" bash abc-halo/scripts/fetch_abc.sh
#
# The full asset set is 34 packages, about 0.5 GB to download and 1.7 GB on disk. prepare.py needs only
# tyro and the standard library, so any Python >= 3.10 with tyro runs it; torch is not needed.
set -euo pipefail

PINNED_URL=https://github.com/pham-tuan-binh/abc
PINNED_REVISION=64a6350
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ABC_ROOT="${ABC_ROOT:-$HERE/.abc}"
ABC_ASSETS="${ABC_ASSETS:---sim}"
PYTHON="${PYTHON:-python3}"

if [ ! -d "$ABC_ROOT/.git" ]; then
    git clone --filter=blob:none "$PINNED_URL" "$ABC_ROOT"
fi
git -C "$ABC_ROOT" fetch --quiet "$PINNED_URL" "$PINNED_REVISION" 2>/dev/null || true   # also updates old amazon-far clones
git -C "$ABC_ROOT" checkout --quiet "$PINNED_REVISION"
echo "abc_root=$ABC_ROOT revision=$(git -C "$ABC_ROOT" rev-parse --short HEAD)"

if ! "$PYTHON" -c "import tyro" 2>/dev/null; then
    "$PYTHON" -m pip install --quiet tyro
fi
# shellcheck disable=SC2086  # ABC_ASSETS is a list of prepare.py flags
(cd "$ABC_ROOT" && PYTHONPATH="$ABC_ROOT" "$PYTHON" prepare.py $ABC_ASSETS)
echo "done: export ABC_ROOT=$ABC_ROOT"
