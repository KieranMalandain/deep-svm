"""Test the P03 file contract without requiring external or sealed inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from deep_svm import frozen
from deep_svm.frozen import load_diagnostic, load_validation
from deep_svm.schema import PHYSICAL_FIELDS, digest


def _array(path: Path, value: np.ndarray) -> dict[str, Any]:
    with path.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    data = path.read_bytes()
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "shape": list(value.shape),
        "bytes": len(data),
        "dtype": value.dtype.str,
    }


@pytest.fixture
def public_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    store = tmp_path / "store"
    validation = store / "validation"
    validation.mkdir(parents=True)
    diagnostics = store / "diagnostics"
    diagnostics.mkdir()
    point = [1.5, 0.06, 0.2, -0.7, 0.03, 0.0, 0.04, 0.25, 1.0]
    headline = np.array([[[point]]], dtype="<f8")
    dense = np.repeat(headline, 2, axis=2)
    dense[0, 0, 1, 5] = 0.001
    files = {
        "headline.npy": _array(validation / "headline.npy", headline),
        "dense_strike.npy": _array(validation / "dense_strike.npy", dense),
        "branch_offsets.npy": _array(validation / "branch_offsets.npy", np.array([2], dtype="<i8")),
    }
    definition = {"split": "validation", "columns": PHYSICAL_FIELDS, "streams": {}, "files": files}
    fingerprint = digest(definition)
    monkeypatch.setattr(frozen, "VALIDATION_HASH", fingerprint)
    manifest = {
        "format": "P03-v1",
        "stage": "frozen",
        "columns": PHYSICAL_FIELDS,
        "id_format": (
            "{split}-{grid}-v{zero_based_vector:03d}-s{zero_based_state:02d}-x{zero_based_x:03d}"
        ),
        "splits": {
            "validation": {
                **definition,
                "counts": {"headline": 1, "dense_strike": 2},
                "suite_sha256": fingerprint,
            }
        },
        "diagnostics": {"files": {"expiry.npy": _array(diagnostics / "expiry.npy", headline)}},
    }
    content = json.dumps(manifest)
    trusted = tmp_path / "manifest.json"
    trusted.write_text(content)
    (store / "manifest.json").write_text(content)
    return store, trusted


def test_verify_only_public_arrays_and_stable_ids(public_store: tuple[Path, Path]) -> None:
    store, manifest = public_store
    suite = load_validation(store, manifest)
    assert suite.counts == {"headline": 1, "dense_strike": 2}
    assert suite.branch_offsets.tolist() == [2]
    assert suite.dense_strike.points.flags.writeable is False
    frame = suite.dense_strike.queries()
    assert frame["point_id"].to_list() == [
        "validation-dense_strike-v000-s00-x000",
        "validation-dense_strike-v000-s00-x001",
    ]
    assert frame["x"].to_list() == [0.0, 0.001]
    assert frame["suite_hash"].unique().item() == suite.suite_hash
    with pytest.raises(IndexError, match="out of bounds"):
        suite.dense_strike.point_id(0, -1, 0)


def test_detect_file_corruption_and_manifest_drift(public_store: tuple[Path, Path]) -> None:
    store, manifest = public_store
    offsets = store / "validation" / "branch_offsets.npy"
    with offsets.open("ab") as stream:
        stream.write(b"!")
    with pytest.raises(ValueError, match="hash or size mismatch"):
        load_validation(store, manifest)
    saved = json.loads((store / "manifest.json").read_text())
    saved["splits"]["validation"]["counts"]["headline"] = 99
    (store / "manifest.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="manifest identity mismatch"):
        load_validation(store, manifest)


def test_load_diagnostic_uses_distinct_identity(public_store: tuple[Path, Path]) -> None:
    store, manifest = public_store
    grid = load_diagnostic(store, "expiry", manifest)
    assert grid.case_ids == ("slide8-3",)
    assert grid.suite_hash != load_validation(store, manifest).suite_hash
    assert grid.point_id(0, 0, 0) == "diagnostics-expiry-v000-s00-x000"
    with pytest.raises(ValueError, match="unknown physical diagnostic grid"):
        load_diagnostic(store, "unrecognized", manifest)
