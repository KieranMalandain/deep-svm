"""Idempotency. The single most valuable pipeline test (REPO_BUILD_GUIDE §7.1)."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from deep_svm import schema, transforms
from deep_svm.storage import writer
from deep_svm.storage.backend import BackendError, get_backend


@pytest.fixture
def published(canonical_frame) -> pl.DataFrame:
    return schema.conform(transforms.apply_all(canonical_frame), schema.PUBLISHED)


def test_write_twice_is_identical(backend, published):
    first = writer.upsert(backend, "obs", published)
    second = writer.upsert(backend, "obs", published)
    assert first == second == published.height
    assert writer.read(backend, "obs").equals(published.sort(list(schema.KEY)))


def test_upsert_replaces_on_key_rather_than_appending(backend, published):
    writer.upsert(backend, "obs", published)
    revised = published.with_columns(
        pl.when(pl.col("entity") == "AAA")
        .then(pl.lit(999.0))
        .otherwise(pl.col("value"))
        .alias("value")
    )
    total = writer.upsert(backend, "obs", revised)

    assert total == published.height  # no new rows
    stored = writer.read(backend, "obs")
    aaa = stored.filter((pl.col("entity") == "AAA") & (pl.col("session_date") == date(2026, 9, 1)))
    assert aaa["value"].to_list() == [999.0]  # last write won


def test_read_of_absent_table_is_an_empty_published_frame(backend):
    out = writer.read(backend, "never_written")
    assert out.height == 0
    assert list(out.columns) == list(schema.PUBLISHED)


def test_unknown_target_cannot_be_bypassed_with_a_path():
    with pytest.raises(BackendError, match="Configured targets"):
        get_backend("/tmp/somewhere", {"local": {"kind": "local", "root": "data"}})


def test_unimplemented_backend_raises_rather_than_writing_locally(tmp_path):
    with pytest.raises(BackendError, match="not implemented"):
        get_backend("prod", {"prod": {"kind": "warehouse", "root": str(tmp_path)}})
