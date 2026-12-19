"""Physical query and engine-result contract, with keys independent of row order."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl

from deep_svm.transforms import derived_inputs

KEY = ("suite_hash", "point_id")
RESULT_KEY = (*KEY, "engine_hash")
PHYSICAL_FIELDS = ("kappa", "theta", "sigma", "rho", "r", "x", "nu", "tau", "strike")
OUTPUTS = ("u", "delta", "k_gamma")
STATUSES = ("accepted", "unresolved", "undefined", "failed")

QUERY_SCHEMA = pl.Schema(
    {
        **dict.fromkeys((*KEY, "split", "case_id"), pl.String),
        **dict.fromkeys(PHYSICAL_FIELDS, pl.Float64),
        "spot": pl.Float64,
        "feller_margin": pl.Float64,
        "in_box": pl.Boolean,
        "passes_feller": pl.Boolean,
    }
)
RESULT_SCHEMA = pl.Schema(
    {
        **QUERY_SCHEMA,
        "engine_hash": pl.String,
        "provenance": pl.String,
        **dict.fromkeys(OUTPUTS, pl.Float64),
        **dict.fromkeys((f"{name}_status" for name in OUTPUTS), pl.String),
        **dict.fromkeys((f"{name}_floor" for name in OUTPUTS), pl.Float64),
        "reason": pl.String,
    }
)
DERIVED = ("spot", "feller_margin", "in_box", "passes_feller")
QUERY_INPUTS = (*KEY, "split", "case_id", *PHYSICAL_FIELDS)
FrameInput = pl.DataFrame | Sequence[Mapping[str, Any]]


def digest(value: object) -> str:
    """Use the canonical Phase 0 JSON encoding for reproducible manifest identities."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def public_path(path: Path) -> Path:
    """Refuse sealed paths before any filesystem read, including symlink aliases."""
    if any(part.casefold() == "sealed_inputs" for part in path.parts):
        raise ValueError(f"sealed inputs are unavailable during Phase A: {path}")
    resolved = path.resolve()
    if any(part.casefold() == "sealed_inputs" for part in resolved.parts):
        raise ValueError(f"sealed inputs are unavailable during Phase A: {path}")
    return resolved


def read_rows(path: Path) -> FrameInput:
    """Read a JSON row array or a manifest wrapper with an explicit rows field."""
    payload: Any = json.loads(public_path(path).read_text(encoding="utf-8-sig"))
    rows = payload.get("rows") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path}: expected a JSON array of rows")
    return rows


def _parse(
    records: FrameInput,
    required: Sequence[str],
    schema: pl.Schema,
) -> pl.DataFrame:
    frame = (
        records
        if isinstance(records, pl.DataFrame)
        else pl.from_dicts(records, infer_schema_length=None)
    )
    headers = [re.sub(r"\s+", "_", name.strip().lower()) for name in frame.columns]
    if len(set(headers)) != len(headers):
        raise ValueError("column names collide after header normalization")
    frame = frame.rename(dict(zip(frame.columns, headers, strict=True)))
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"missing required columns {missing}")
    # Blank container rows are harmless. Partially present rows still require complete keys.
    frame = frame.filter(
        pl.any_horizontal(
            ~pl.col(name).is_null()
            & (
                (pl.col(name).str.strip_chars() != "").fill_null(False)
                if dtype == pl.String
                else pl.lit(True)
            )
            for name, dtype in frame.schema.items()
        )
    )
    for name, dtype in schema.items():
        actual = frame.schema.get(name, pl.Null)
        if dtype == pl.Float64:
            if actual not in (pl.String, pl.Null) and not actual.is_numeric():
                raise ValueError(f"{name}: expected a number or numeric string, found {actual}")
        elif actual not in (dtype, pl.Null):
            raise ValueError(f"{name}: expected {dtype}, found {actual}")

    # Nonempty invalid numbers raise with the column and offending values from Polars.
    return frame.with_columns(
        pl.col(name).str.strip_chars().cast(dtype)
        if dtype == pl.Float64 and frame.schema[name] == pl.String
        else pl.col(name).cast(dtype)
        for name, dtype in schema.items()
        if name in frame.columns
    )


def _reject(frame: pl.DataFrame, invalid: pl.Expr, description: str) -> None:
    bad = frame.filter(invalid.fill_null(True)).select(*KEY).head(5)
    if not bad.is_empty():
        raise ValueError(f"{description}: {bad.rows()}")


def _require_identity(frame: pl.DataFrame, names: Sequence[str], key: tuple[str, ...]) -> None:
    _reject(
        frame,
        pl.any_horizontal(pl.col(name).str.strip_chars() == "" for name in names)
        | pl.any_horizontal(pl.col(name).is_null() for name in names),
        f"missing or blank identity field in {tuple(names)}",
    )
    _reject(frame, pl.struct(*key).is_duplicated(), f"duplicate key {key}")


def _physical(frame: pl.DataFrame) -> pl.DataFrame:
    _reject(
        frame,
        pl.col("split").str.to_lowercase() == "sealed_inputs",
        "sealed inputs are unavailable during Phase A",
    )
    outside_domain = (
        (pl.col("kappa") <= 0)
        | (pl.col("theta") <= 0)
        | (pl.col("sigma") < 0)
        | (pl.col("rho").abs() >= 1)
        | (pl.col("r") < 0)
        | (pl.col("nu") <= 0)
        | (pl.col("tau") < 0)
        | (pl.col("strike") <= 0)
    )
    _reject(
        frame,
        outside_domain | ~pl.all_horizontal(pl.col(name).is_finite() for name in PHYSICAL_FIELDS),
        "null, nonfinite or invalid physical coordinates",
    )
    # Check supplied derivations before replacing them. A remapped or clipped query must fail.
    supplied = {f"_supplied_{name}": name for name in DERIVED if name in frame.columns}
    frame = frame.with_columns(pl.col(name).alias(alias) for alias, name in supplied.items())
    frame = frame.with_columns(derived_inputs())
    _reject(
        frame,
        ~pl.col("spot").is_finite() | (pl.col("spot") <= 0) | ~pl.col("feller_margin").is_finite(),
        "nonfinite or nonpositive derived spot or nonfinite Feller margin",
    )
    for alias, name in supplied.items():
        previous, actual = pl.col(alias), pl.col(name)
        mismatch = previous != actual
        if name == "spot":
            # A native exp implementation may differ from the fixture by a final bit.
            mismatch = (previous - actual).abs() > actual * 1e-15
        _reject(frame, previous.is_null() | mismatch, f"inconsistent derived {name}")
    return frame.drop(*supplied)


def conform_queries(records: FrameInput) -> pl.DataFrame:
    """Cast physical queries and enforce one row per suite and point ID."""
    frame = _parse(records, QUERY_INPUTS, QUERY_SCHEMA)
    _require_identity(frame, QUERY_INPUTS[:4], KEY)
    return _physical(frame).select(*QUERY_SCHEMA)


def conform_results(records: FrameInput) -> pl.DataFrame:
    """Retain every attempted result with checked per-output status and typed nulls."""
    statuses = tuple(f"{name}_status" for name in OUTPUTS)
    required = (*QUERY_INPUTS, "engine_hash", "provenance", *statuses)
    frame = _parse(records, required, RESULT_SCHEMA)
    _require_identity(frame, (*QUERY_INPUTS[:4], "engine_hash", "provenance"), RESULT_KEY)
    frame = _physical(frame)
    if frame.select(*KEY).is_duplicated().any():
        queries = frame.select(*QUERY_INPUTS).unique()
        _reject(
            queries, pl.struct(*KEY).is_duplicated(), "conflicting physical query across engines"
        )
    frame = frame.with_columns(
        pl.lit(None, dtype=dtype).alias(name)
        for name, dtype in RESULT_SCHEMA.items()
        if name not in frame.columns and name not in DERIVED
    )
    for name in OUTPUTS:
        value, status, floor = (pl.col(col) for col in (name, f"{name}_status", f"{name}_floor"))
        has_value = status.is_in(["accepted", "unresolved"])
        accepted = status == "accepted"
        kink = (pl.col("x") == 0) & (pl.col("tau") == 0) & pl.lit(name != "u")
        _reject(
            frame,
            ~status.is_in(STATUSES)
            | (has_value & ~value.is_finite().fill_null(False))
            | (~has_value & value.is_not_null())
            | (accepted & (~floor.is_finite().fill_null(False) | (floor < 0).fill_null(False)))
            | (~accepted & floor.is_not_null())
            | ((status == "undefined") != kink)
            | (~accepted & (pl.col("reason").str.strip_chars() == "").fill_null(True)),
            f"invalid {name} value, status, floor or reason",
        )
    return frame.select(*RESULT_SCHEMA)


def conform_predictions(records: FrameInput) -> pl.DataFrame:
    """Preserve nulls and nonfinite outputs until eligibility is known."""
    schema = pl.Schema({**QUERY_SCHEMA, **dict.fromkeys(OUTPUTS, pl.Float64)})
    frame = _parse(records, (*QUERY_INPUTS, *OUTPUTS), schema)
    _require_identity(frame, QUERY_INPUTS[:4], KEY)
    return _physical(frame).select(*schema)
