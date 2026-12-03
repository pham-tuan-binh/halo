"""Every Python block in the package README runs."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

_README = Path(__file__).resolve().parents[1] / "README.md"
_BLOCKS = re.findall(r"```python\n(.*?)```", _README.read_text(), flags=re.S)


@pytest.mark.parametrize("block", _BLOCKS, ids=[f"block{i}" for i in range(len(_BLOCKS))])
def test_readme_python_block_runs(block):
    out = subprocess.run([sys.executable, "-c", block], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr


def test_readme_quickstart_prints_what_it_promises():
    out = subprocess.run(
        [sys.executable, "-c", _BLOCKS[0]], capture_output=True, text=True, timeout=60
    )
    expected = re.search(r"Expect `(ok .*?)`", _README.read_text()).group(1)
    assert expected in out.stdout
