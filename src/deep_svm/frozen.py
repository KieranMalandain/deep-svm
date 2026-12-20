"""Load verified Phase 0 validation and diagnostic arrays for Phase A research."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from deep_svm.schema import PHYSICAL_FIELDS, conform_queries, digest, public_path

VALIDATION_HASH = "ea6d2a4a942d8797d35b9f99c0a715d0a281d1de6b1fca5aa2a9b925de43b31e"
VALIDATION_GRIDS = ("headline", "dense_strike")
DIAGNOSTIC_GRIDS = (
    "slide8",
    "slide8_strike_offsets",
    "figure3",
    "figure3_strike_offsets",
    "figure3_scale",
    "expiry",
)
_ID_FORMAT = "{split}-{grid}-v{zero_based_vector:03d}-s{zero_based_state:02d}-x{zero_based_x:03d}"
_REPO_MANIFEST = (
    Path(__file__).resolve().parents[2] / "docs/campaigns/2026-12-phase0/results/P03_manifest.json"
)


@dataclass(frozen=True)
class FrozenGrid:
    suite_hash: str
    split: str
    name: str
    points: NDArray[np.float64]
    case_ids: tuple[str, ...]

    def point_id(self, vector: int, state: int, strike_index: int) -> str:
        indices = (vector, state, strike_index)
        if any(i < 0 or i >= size for i, size in zip(indices, self.points.shape[:3], strict=True)):
            raise IndexError(f"{self.name}: point index out of bounds {indices}")
        return f"{self.split}-{self.name}-v{vector:03d}-s{state:02d}-x{strike_index:03d}"

    def queries(self, vectors: range | None = None) -> pl.DataFrame:
        """Use the same IDs for bulk data regardless of how the caller batches pricing.

        ``vectors`` selects a contiguous block of branch vectors for chunked bulk work. The IDs and
        rows are exactly those of the full frame, so chunks concatenate to the whole grid.
        """
        selected = range(self.points.shape[0]) if vectors is None else vectors
        if selected.step != 1 or selected.start < 0 or selected.stop > self.points.shape[0]:
            raise IndexError(f"{self.name}: invalid vector block {selected}")
        states, strikes = self.points.shape[1:3]
        width = len(PHYSICAL_FIELDS)
        block = self.points[selected.start : selected.stop]
        frame = pl.DataFrame(block.reshape(-1, width), schema=list(PHYSICAL_FIELDS), orient="row")
        ids = [
            self.point_id(vector, state, x)
            for vector in selected
            for state in range(states)
            for x in range(strikes)
        ]
        return conform_queries(
            frame.with_columns(
                pl.lit(self.suite_hash).alias("suite_hash"),
                pl.lit(self.split).alias("split"),
                pl.Series("point_id", ids),
                pl.Series(
                    "case_id",
                    [self.case_ids[v] for v in selected for _ in range(states * strikes)],
                ),
            )
        )


@dataclass(frozen=True)
class ValidationSuite:
    suite_hash: str
    headline: FrozenGrid
    dense_strike: FrozenGrid
    branch_offsets: NDArray[np.int64]

    @property
    def counts(self) -> dict[str, int]:
        return {
            grid.name: math.prod(grid.points.shape[:3])
            for grid in (self.headline, self.dense_strike)
        }


def _manifest(path: Path) -> Any:
    manifest = json.loads(public_path(path).read_text(encoding="utf-8"))
    if (
        manifest.get("format") != "P03-v1"
        or manifest.get("stage") != "frozen"
        or tuple(manifest.get("columns", ())) != PHYSICAL_FIELDS
        or manifest.get("id_format") != _ID_FORMAT
    ):
        raise ValueError(f"{path}: expected the frozen P03-v1 manifest")
    return manifest


def _load_array(path: Path, metadata: dict[str, Any]) -> NDArray[Any]:
    path = public_path(path)
    # Hash and load the same file handle, so a path replacement cannot substitute data.
    with path.open("rb") as stream:
        if (
            os.fstat(stream.fileno()).st_size != metadata["bytes"]
            or hashlib.file_digest(stream, "sha256").hexdigest() != metadata["sha256"]
        ):
            raise ValueError(f"{path}: frozen array hash or size mismatch")
        stream.seek(0)
        array = np.load(stream, allow_pickle=False)
    if (
        tuple(array.shape) != tuple(metadata["shape"])
        or array.dtype.str != metadata["dtype"]
        or not array.flags.c_contiguous
    ):
        raise ValueError(f"{path}: frozen array shape, dtype or order mismatch")
    array.flags.writeable = False
    return array


def load_validation(store: Path, manifest_path: Path = _REPO_MANIFEST) -> ValidationSuite:
    """Verify both public validation grids and the accepted branch offsets."""
    split = _manifest(manifest_path)["splits"]["validation"]
    local = _manifest(store / "manifest.json")["splits"]["validation"]
    definition = {name: split[name] for name in ("split", "columns", "streams", "files")}
    if (
        local != split
        or split["split"] != "validation"
        or digest(definition) != VALIDATION_HASH
        or split["suite_sha256"] != VALIDATION_HASH
    ):
        raise ValueError("frozen validation manifest identity mismatch")

    directory = store / "validation"
    grids = []
    for name in VALIDATION_GRIDS:
        filename = f"{name}.npy"
        points = _load_array(directory / filename, split["files"][filename])
        grids.append(
            FrozenGrid(VALIDATION_HASH, "validation", name, points, (name,) * points.shape[0])
        )
    offsets = _load_array(directory / "branch_offsets.npy", split["files"]["branch_offsets.npy"])
    headline, dense = grids
    result = ValidationSuite(VALIDATION_HASH, headline, dense, offsets)
    if result.counts != split["counts"]:
        raise ValueError("frozen validation count mismatch")
    return result


def load_diagnostic(store: Path, name: str, manifest_path: Path = _REPO_MANIFEST) -> FrozenGrid:
    """Load a frozen physical diagnostic grid and retain the printed scenario IDs."""
    if name not in DIAGNOSTIC_GRIDS:
        raise ValueError(f"unknown physical diagnostic grid {name!r}")
    tracked = _manifest(manifest_path)["diagnostics"]
    local = _manifest(store / "manifest.json")["diagnostics"]
    filename = f"{name}.npy"
    if tracked != local:
        raise ValueError("frozen diagnostic manifest identity mismatch")
    info = tracked["files"][filename]
    points = _load_array(store / "diagnostics" / filename, info)
    suite_hash = digest({"split": "diagnostics", "grid": name, "columns": PHYSICAL_FIELDS, **info})
    if name == "expiry":
        cases = ("slide8-3",)
    else:
        source = name.split("_", 1)[0]
        cases = tuple(f"{source}-{case}" for case in tracked[source]["cases"])
    return FrozenGrid(suite_hash, "diagnostics", name, points, cases)
