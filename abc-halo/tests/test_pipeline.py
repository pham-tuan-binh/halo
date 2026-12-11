"""The pipeline's CPU smoke end to end, its run records, profiles and the repository-limit checker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

_ABC_HALO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ABC_HALO))

from pipeline import stages  # noqa: E402

_RECORD_KEYS = {
    "stage",
    "argv",
    "config",
    "repo",
    "abc",
    "packages",
    "pythons",
    "model",
    "seeds",
    "hardware",
    "start",
    "end",
    "wall_s",
    "exit_status",
    "commands",
    "outputs",
    "notes",
}


def _abc_root() -> Path | None:
    root = Path(os.environ.get("ABC_ROOT", _ABC_HALO / ".abc")).expanduser()
    return root if (root / "abc_sim" / "__init__.py").is_file() else None


def test_every_profile_names_a_section_per_stage():
    for path in (_ABC_HALO / "pipeline" / "profiles").glob("*.toml"):
        profile = tomllib.loads(path.read_text())
        assert profile["name"] == path.stem
        for stage in stages.CHAIN[:-1]:
            assert stage.replace("-", "_") in profile, f"{path.name} lacks [{stage}]"
        for mode in (profile["sft"]["mode"], profile["grpo"]["mode"]):
            assert mode in ("check", "train", "undefined")


def test_undefined_stage_fails_with_its_config_and_owner(tmp_path):
    proc = subprocess.run(
        [
            sys.executable,
            str(_ABC_HALO / "run.py"),
            "sft",
            "--profile",
            "smoke",
            "--set",
            'sft.mode="undefined"',
            "--out",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 3
    assert "not defined yet: see abc-halo/" in proc.stdout
    record = json.loads((tmp_path / "sft" / "run.json").read_text())
    assert record["exit_status"] == 3 and "owner" in record["notes"][0]


def test_out_inside_the_repository_is_refused():
    proc = subprocess.run(
        [
            sys.executable,
            str(_ABC_HALO / "run.py"),
            "data",
            "--profile",
            "smoke",
            "--out",
            str(_ABC_HALO / "x"),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode != 0 and "inside the repository" in proc.stderr


def test_secret_patterns_catch_tokens_and_spare_prose():
    sys.path.insert(0, str(_ABC_HALO / "pipeline"))
    from check_repo_limits import SECRET_PATTERNS  # noqa: PLC0415

    def hits(text: str) -> list[str]:
        return [name for name, p in SECRET_PATTERNS.items() if p.search(text)]

    assert hits("HF_TOKEN=hf_" + "a1B2c3D4e5" * 4) == ["huggingface token"]
    assert hits("key sk-or-v1-" + "0123456789abcdef" * 4) == ["openai/openrouter key"]
    assert hits("AKIA" + "ABCDEFGHIJKLMNOP") == ["aws access key"]
    assert hits("read the token from HF_TOKEN; never write sk- prefixes in files") == []


@pytest.mark.halo
def test_cpu_smoke_writes_run_records_and_metrics(tmp_path):
    pytest.importorskip("halo.environments.registry", reason="Halo is not importable in this venv")
    root = _abc_root()
    if root is None:
        pytest.skip("no ABC source: python abc-halo/pipeline/fetch_abc.py --source-only")
    env = {**os.environ, "ABC_ROOT": str(root), "ABC_PY": sys.executable, "HALO_PY": sys.executable}
    out = tmp_path / "smoke"
    proc = subprocess.run(
        [
            sys.executable,
            str(_ABC_HALO / "run.py"),
            "smoke",
            "--out",
            str(out),
            "--set",
            "eval.seeds=[0]",
            "--set",
            'eval.splits=["eval"]',
            "--set",
            "reset_states.if_assets=true",
            "--set",
            "teacher_data.if_assets=true",
        ],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    for stage in ("data", "reset-states", "teacher-data", "sft", "grpo", "eval"):
        record = json.loads((out / stage / "run.json").read_text())
        assert _RECORD_KEYS <= set(record), f"{stage}: {sorted(_RECORD_KEYS - set(record))}"
        assert record["exit_status"] == 0
        assert record["repo"]["commit"] and record["abc"]["root"] == str(root)
    rows = (out / "data" / "rows" / "eval.jsonl").read_text().splitlines()
    assert len(rows) == 4
    metrics = json.loads((out / "eval" / "metrics.json").read_text())
    for role in ("base", "tuned"):
        cell = metrics["aggregate"][role]["eval"]
        assert cell["n"] == 4 and cell["invalid"] == 0
        assert {"mean_reward", "success_rate", "seeds"} <= set(cell)
    report = (out / "report" / "report.md").read_text()
    assert "| eval |" in report and "| base | eval | g0 | 4 | 0 |" in report
