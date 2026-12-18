"""Pure frame -> frame derived columns. The only place derivation happens.

Rules:
  * Every function here is pure: no I/O, no config reads, no clock.
  * Applied in ONE fixed order, by `apply_all`, called only from pipeline.py.
  * Every tie-break and null rule gets a unit test (§7.1).
"""

from __future__ import annotations

import polars as pl


def add_value_rank(df: pl.DataFrame) -> pl.DataFrame:
    """Rank `value` descending within each (session_date, metric).

    Ties take the MINIMUM rank ("min" method), so two equal values both get the
    better rank and the next distinct value skips one. This is a decision, not a
    default: record which convention the upstream model uses and test it, because
    an off-by-one in tie handling is invisible in aggregate and wrong per row.
    """
    return df.with_columns(
        pl.col("value")
        .rank(method="min", descending=True)
        .over(["session_date", "metric"])
        .cast(pl.Int64)
        .alias("value_rank")
    )


#: Fixed order. Appending is fine; reordering is a behaviour change.
PIPELINE: tuple = (add_value_rank,)


def apply_all(df: pl.DataFrame) -> pl.DataFrame:
    for fn in PIPELINE:
        df = fn(df)
    return df
