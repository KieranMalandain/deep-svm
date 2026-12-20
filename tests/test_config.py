"""Verify that the shipped CLI commands enter tested package paths."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from deep_svm.config import reference_config, validation_config

ROOT = Path(__file__).resolve().parents[1]


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "run.py", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )


def test_shipped_config_and_unknown_target() -> None:
    assert len(reference_config().points) == 9
    assert validation_config("local").store == ROOT / "data/p03_frozen"
    with pytest.raises(ValueError, match="unknown target"):
        validation_config("unknown")


def test_cli_help_and_reference() -> None:
    help_ = cli("--help")
    assert help_.returncode == 0
    assert "verify-validation" in help_.stdout and "reference" in help_.stdout
    result = cli("reference")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert len(report["rows"]) == len(report["price_checks"]) == 9
    assert all(row["u_status"] == "unresolved" for row in report["rows"])
    for row, check in zip(report["rows"], report["price_checks"], strict=True):
        assert row["point_id"] == check["point_id"]
        assert row["u"] == pytest.approx(check["u"], abs=1e-8)


def test_cli_score_smoke(fixtures_dir: Path) -> None:
    path = str(fixtures_dir / "reference.json")
    result = cli("score", path, path)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert sum(row["requested"] for row in report["slices"] if row["slice"] == "headline") == 21
    assert all(row["scored"] == 0 for row in report["slices"])


def test_cli_rejects_sealed_paths_before_read(tmp_path: Path) -> None:
    protected = tmp_path / "sealed_inputs" / "example.json"
    alias = tmp_path / "alias.json"
    alias.symlink_to(protected)
    missing = tmp_path / "missing.json"
    for path in (protected, alias, tmp_path / "SEALED_INPUTS" / "example.json"):
        result = cli("score", str(missing), str(path))
        assert result.returncode == 2
        assert "sealed inputs are unavailable" in result.stderr
        assert "No such file" not in result.stderr
