"""Chunk resume, key reconciliation, overrides and manifests, on synthetic frozen grids."""

from __future__ import annotations

import dataclasses
import importlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from deep_svm import labeling
from deep_svm.config import LabelRun, label_config
from deep_svm.frozen import FrozenGrid
from deep_svm.labeling import Context, Job, label_job, manifest_files, overrides_from_audit
from deep_svm.schema import OUTPUTS, PHYSICAL_FIELDS

support = importlib.import_module("support")  # tests/ is on sys.path; no package needed

ROWS = support.ALL


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LabelRun:
    base = label_config()
    labels = base.labels.model_copy(update={"store": tmp_path / "store", "chunk_vectors": 1})
    grid = support.grid(ROWS, "synthetic")
    two = FrozenGrid(
        grid.suite_hash, grid.split, "synthetic", np.repeat(grid.points, 2, axis=0), ("a", "b")
    )
    monkeypatch.setattr(labeling, "load_grid", lambda *_: two)
    monkeypatch.setattr(labeling, "ALL_GRIDS", ("synthetic",))
    return dataclasses.replace(base, labels=labels, root=tmp_path)


def _context(
    run: LabelRun,
    overrides: dict[str, dict[str, str]] | None = None,
    floor_raises: dict[str, dict[str, float]] | None = None,
) -> Context:
    return Context(
        run.target.store,
        run.target.manifest,
        run.fourier,
        run.order,
        run.labels,
        overrides or {},
        floor_raises or {},
    )


def _write_all(run: LabelRun) -> list[Job]:
    jobs = labeling.plan_jobs(run, run.store / "labels", ["synthetic"])
    for job in jobs:
        label_job(job, _context(run))
    return jobs


def test_chunks_cover_the_grid_and_a_rerun_skips_finished_files(run: LabelRun) -> None:
    jobs = _write_all(run)
    assert [(j.start, j.stop) for j in jobs] == [(0, 1), (1, 2)]
    before = [j.path.stat().st_mtime_ns for j in jobs]
    again = [label_job(job, _context(run)) for job in jobs]
    assert all(r["skipped"] for r in again)
    assert before == [j.path.stat().st_mtime_ns for j in jobs]


def test_a_crashed_chunk_is_recomputed_identically(run: LabelRun) -> None:
    jobs = _write_all(run)
    expected = jobs[1].path.read_bytes()
    jobs[1].path.unlink()
    label_job(jobs[1], _context(run))
    assert jobs[1].path.read_bytes() == expected


def test_reconciliation_counts_every_key_once_per_output(run: LabelRun) -> None:
    _write_all(run)
    report = labeling.reconcile(run)["synthetic"]
    assert report["reconciled"] and report["expected"] == report["rows"] == 2 * len(ROWS)
    for counts in report["statuses"].values():
        assert sum(counts.values()) == report["expected"]
    # Both expiry rows are outside the positive-time headline slice and have their own slice.
    assert report["slices"]["expiry"]["requested"] == 4
    assert report["slices"]["headline"]["requested"] == 2 * len(ROWS) - 4
    assert report["statuses"]["delta"]["undefined"] == 2


def test_reconciliation_detects_a_changed_coordinate(run: LabelRun) -> None:
    jobs = _write_all(run)
    frame = pl.read_parquet(jobs[0].path).with_columns(pl.col("tau") + 1e-9)
    frame.write_parquet(jobs[0].path)
    assert not labeling.reconcile(run)["synthetic"]["reconciled"]


def test_manifest_hashes_files_and_detects_tampering(run: LabelRun, tmp_path: Path) -> None:
    _write_all(run)
    summary = tmp_path / "summary.json"
    result = labeling.write_manifest(run, summary)
    assert result["files"] == 2 and all(result["reconciled"].values())
    compact = json.loads(summary.read_text())
    assert compact["manifest_sha256"] == result["manifest_sha256"]
    assert {f["path"] for f in compact["files"]} == {
        "labels/synthetic/chunk_0000.parquet",
        "labels/synthetic/chunk_0001.parquet",
    }
    assert labeling.verify_labels(run, ("synthetic", 0))["replay_matches"]
    assert labeling.verify_labels(run)["hashes_match"]
    path = run.store / "labels/synthetic/chunk_0001.parquet"
    path.write_bytes(path.read_bytes() + b"x")
    assert not labeling.verify_labels(run)["hashes_match"]


def test_pilot_outputs_are_not_manifest_files(run: LabelRun) -> None:
    (run.store / "pilot").mkdir(parents=True)
    pl.DataFrame({"a": [1]}).write_parquet(run.store / "pilot" / "p.parquet")
    assert manifest_files(run.store) == []


def test_overrides_from_audit_keep_the_failing_evidence(run: LabelRun) -> None:
    columns: dict[str, object] = {"point_id": ["a", "b"], "pde_failure": [None, "PDE failed: boom"]}
    for name in OUTPUTS:
        columns[f"audit_status_{name}"] = (
            ["unresolved", "failed"] if name == "k_gamma" else ["accepted", "accepted"]
        )
        for axis in ("space", "time", "domain", "agreement"):
            columns[f"pde_{axis}_{name}"] = [0.5 if axis == "space" else 0.0, None]
    overrides = overrides_from_audit(pl.DataFrame(columns), run.labels)
    assert set(overrides) == {"a", "b"}
    assert (
        "space 5.000e-01" in overrides["a"]["k_gamma"]
        and "budget 2.5e-02" in overrides["a"]["k_gamma"]
    )
    assert overrides["b"]["k_gamma"] == "PDE audit failed: PDE failed: boom"
    assert "u" not in overrides["a"]


def test_audit_override_is_applied_by_the_chunk_job(run: LabelRun) -> None:
    jobs = labeling.plan_jobs(run, run.store / "labels", ["synthetic"])
    target_id = "validation-synthetic-v000-s00-x000"
    label_job(jobs[0], _context(run, {target_id: {"delta": "PDE audit unresolved: test"}}))
    frame = pl.read_parquet(jobs[0].path)
    assert frame["point_id"][0] == target_id
    assert frame["delta_status"][0] == "unresolved" and frame["u_status"][0] == "accepted"
    assert "PDE audit unresolved: test" in frame["reason"][0]
    assert PHYSICAL_FIELDS


def test_cli_exposes_the_thin_labeling_commands() -> None:
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "run.py", "--help"], cwd=root, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0
    for command in ("label-pilot", "audit-pde", "label-bulk", "label-manifest", "label-verify"):
        assert command in result.stdout


def test_passed_audit_can_only_raise_the_reported_floor(run: LabelRun) -> None:
    jobs = labeling.plan_jobs(run, run.store / "labels", ["synthetic"])
    target_id = "validation-synthetic-v000-s00-x000"
    floor = run.labels.floors
    raises = {target_id: {"u": floor[0] * 10, "delta": floor[1] / 10}}
    label_job(jobs[0], _context(run, {}, raises))
    frame = pl.read_parquet(jobs[0].path)
    assert frame["u_floor"][0] == floor[0] * 10
    assert frame["delta_floor"][0] == floor[1]  # a smaller audit floor never lowers it
    assert frame["k_gamma_floor"][0] == floor[2]
