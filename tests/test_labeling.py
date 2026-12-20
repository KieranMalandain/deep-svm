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
from deep_svm.labeling import Context, Job, label_job, manifest_files
from deep_svm.labels import AuditEvidence
from deep_svm.schema import OUTPUTS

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


def _context(run: LabelRun, audit: AuditEvidence | None = None) -> Context:
    return Context(run.target.store, run.target.manifest, run.fourier, run.order, run.labels, audit)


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


def _evidence(seed: int) -> AuditEvidence:
    values: dict[str, object] = {
        "point_id": ["validation-synthetic-v000-s00-x000"],
        "strata": ["wings"],
    }
    for name in OUTPUTS:
        values[f"audit_status_{name}"] = ["unresolved"]
        values[f"audit_floor_{name}"] = [None]
    frame = pl.DataFrame(values, schema_overrides={f"audit_floor_{n}": pl.Float64 for n in OUTPUTS})
    return AuditEvidence(frame, {"settings": {"seed": seed}, "outputs": "digest"})


def test_audit_columns_are_published_without_touching_bulk_status(run: LabelRun) -> None:
    jobs = labeling.plan_jobs(run, run.store / "labels", ["synthetic"])
    label_job(jobs[0], _context(run, _evidence(1)))
    frame = pl.read_parquet(jobs[0].path)
    assert frame["audit_status_delta"][0] == "unresolved" and frame["audit_strata"][0] == "wings"
    assert frame["delta_status"][0] == "accepted" and frame["delta_floor"][0] is not None
    assert frame["audit_status_delta"][1] is None


def test_a_chunk_from_a_different_engine_is_never_reused(run: LabelRun) -> None:
    jobs = labeling.plan_jobs(run, run.store / "labels", ["synthetic"])
    first = label_job(jobs[0], _context(run, _evidence(1)))
    assert not first["skipped"]
    assert label_job(jobs[0], _context(run, _evidence(1)))["skipped"]
    # Changing the audit seed changes what the audit columns would say: recompute, not reuse.
    changed = label_job(jobs[0], _context(run, _evidence(2)))
    assert not changed["skipped"]
    stored = labeling._stored_engine(jobs[0].path)
    assert stored == labeling.expected_engine_hash(_context(run, _evidence(2)))
    assert stored != labeling.expected_engine_hash(_context(run, _evidence(1)))
    jobs[0].path.write_bytes(b"not parquet")  # an unreadable chunk is also recomputed
    assert not label_job(jobs[0], _context(run, _evidence(2)))["skipped"]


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


def test_a_stale_audit_chunk_is_recomputed(run: LabelRun, monkeypatch: pytest.MonkeyPatch) -> None:
    from deep_svm.audit import Target

    calls = []

    def fake(points, fourier, order, policy, settings, ids):  # type: ignore[no-untyped-def]
        calls.append(settings.seed)
        return pl.DataFrame({"point_id": ids})

    monkeypatch.setattr(labeling, "audit_rows", fake)
    job = labeling.AuditJob(
        run.store / "audit/chunk_0000.parquet",
        [Target("synthetic", 0, "validation-synthetic-v000-s00-x000", ("wings",))],
    )
    context = _context(run)
    first = run.labels.audit
    labeling.audit_job(job, context, first)
    assert labeling.audit_job(job, context, first)["skipped"]
    other = first.model_copy(update={"seed": first.seed + 1})
    assert not labeling.audit_job(job, context, other)["skipped"]
    assert calls == [first.seed, other.seed]
