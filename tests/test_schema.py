"""Schema conformance. These are the invariants every consumer relies on."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from deep_svm import schema


def test_conform_fills_absent_columns_with_typed_nulls():
    """An absent column becomes an explicit null column, never a missing one."""
    partial = pl.DataFrame(
        {
            "session_date": [date(2026, 9, 1)],
            "entity": ["AAA"],
            "metric": ["level"],
            "provenance": ["test"],
        }
    )
    out = schema.conform(partial)
    assert list(out.columns) == list(schema.CANONICAL)
    assert out["value"].null_count() == 1
    assert out.schema["value"] == schema.CANONICAL["value"]


def test_conform_rejects_unknown_columns():
    """A column not in the schema is a source bug, not something to pass through."""
    rogue = pl.DataFrame({"session_date": [date(2026, 9, 1)], "surprise": [1]})
    with pytest.raises(schema.SchemaError, match="not in the target schema"):
        schema.conform(rogue)


def test_conform_raises_on_unparseable_value_rather_than_nulling_it():
    """Tolerant about containers, strict about values (§7.2)."""
    bad = pl.DataFrame(
        {
            "session_date": [date(2026, 9, 1)],
            "entity": ["AAA"],
            "metric": ["level"],
            "value": ["not-a-number"],
            "provenance": ["test"],
        }
    )
    with pytest.raises(pl.exceptions.InvalidOperationError):
        schema.conform(bad)


def test_validate_rejects_null_key(canonical_frame):
    holed = canonical_frame.with_columns(pl.lit(None, dtype=pl.Utf8).alias("entity"))
    with pytest.raises(schema.SchemaError, match="key column"):
        schema.validate(holed, schema.CANONICAL)


def test_validate_rejects_duplicate_key(canonical_frame):
    doubled = pl.concat([canonical_frame, canonical_frame])
    with pytest.raises(schema.SchemaError, match="duplicate"):
        schema.validate(doubled, schema.CANONICAL)


def test_validate_rejects_null_provenance(canonical_frame):
    anonymous = canonical_frame.with_columns(pl.lit(None, dtype=pl.Utf8).alias("provenance"))
    with pytest.raises(schema.SchemaError, match="provenance"):
        schema.validate(anonymous, schema.CANONICAL)


def test_published_is_canonical_plus_derived():
    assert set(schema.PUBLISHED) == set(schema.CANONICAL) | set(schema.DERIVED)
    # Order matters: consumers select by position in some tools.
    assert list(schema.PUBLISHED)[: len(schema.CANONICAL)] == list(schema.CANONICAL)
