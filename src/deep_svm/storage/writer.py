"""Create-or-upsert writes. Idempotent by construction (REPO_BUILD_GUIDE §7.1).

Idempotency is the single most valuable pipeline property: it is what makes a
rebuild safe to run at any time, and what lets a failed run simply be re-run
instead of reasoned about.
"""

from __future__ import annotations

import polars as pl

from deep_svm import schema
from deep_svm.storage.backend import Backend


def upsert(backend: Backend, table: str, df: pl.DataFrame) -> int:
    """Merge `df` into `table` on the canonical KEY. Returns the resulting row count.

    `df` must already carry the PUBLISHED schema — i.e. transforms have run.
    Last write wins per key. Loading the same frame twice produces an identical
    store; tests/test_writer.py asserts that equality and it must stay true.
    """
    schema.validate(df, schema.PUBLISHED)
    path = backend.path_for(table)

    if path.exists():
        existing = schema.conform(pl.read_parquet(path), schema.PUBLISHED)
        # Incoming rows go LAST so `keep="last"` resolves collisions toward them.
        merged = pl.concat([existing, df], how="vertical").unique(
            subset=list(schema.KEY), keep="last"
        )
    else:
        merged = df

    merged = merged.sort(list(schema.KEY))
    schema.validate(merged, schema.PUBLISHED)
    merged.write_parquet(path)
    return merged.height


def read(backend: Backend, table: str) -> pl.DataFrame:
    path = backend.path_for(table)
    if not path.exists():
        return schema.empty(schema.PUBLISHED)
    return pl.read_parquet(path)
