"""The canonical schema. THE single source of truth (REPO_BUILD_GUIDE §1.1).

Three names, and the distinction between them matters:

  CANONICAL  what a SOURCE must produce. Parse/rename/type only.
  DERIVED    what transforms.py adds on top.
  PUBLISHED  CANONICAL + DERIVED. What is written to storage and what every
             downstream consumer reads.

Keeping them separate is what lets `validate()` be strict in both places: a
source is checked against CANONICAL and cannot smuggle in a derived column, and
the store is checked against PUBLISHED so a missing derivation is caught at the
write, not by a consumer three repos away.

Every source normalises *into* CANONICAL. Downstream code never branches on
where a row came from. A field a source cannot supply arrives as a typed null,
never as an absent column — an absent column turns a join into a silent
truncation; a typed null does not.

Changing this file changes the contract with every consumer. If a downstream
repo reads your output, a change here is a BREAKING change: say so in the commit
message and in docs/PROJECT_STATE.md.
"""

from __future__ import annotations

from collections.abc import Mapping

import polars as pl

# ---------------------------------------------------------------------------
# Replace the columns below with the real ones. Keep the shape: ordered
# mappings of name -> dtype, plus an explicit natural key.
# ---------------------------------------------------------------------------

CANONICAL: dict[str, pl.DataType] = {
    "session_date": pl.Date(),  # the business date the row describes
    "entity": pl.Utf8(),  # product / region / client code
    "metric": pl.Utf8(),  # which measurement this row carries
    "value": pl.Float64(),  # the measurement itself
    "provenance": pl.Utf8(),  # WHICH SOURCE produced this row. Never null.
}

DERIVED: dict[str, pl.DataType] = {
    "value_rank": pl.Int64(),  # transforms.add_value_rank
}

PUBLISHED: dict[str, pl.DataType] = {**CANONICAL, **DERIVED}

# The natural key. Idempotent writes upsert on exactly these columns (§7.1).
# A null in any key column silently corrupts identity and produces rows that can
# never be upserted over, so validate() rejects them.
KEY: tuple[str, ...] = ("session_date", "entity", "metric")

SCHEMA_VERSION = 1


class SchemaError(ValueError):
    """Raised when a frame does not conform. The message names the offenders."""


def empty(columns: Mapping[str, pl.DataType] | None = None) -> pl.DataFrame:
    """An empty frame with exactly the given shape (CANONICAL by default)."""
    return pl.DataFrame(schema=dict(columns or CANONICAL))


def conform(df: pl.DataFrame, columns: Mapping[str, pl.DataType] | None = None) -> pl.DataFrame:
    """Add missing columns as typed nulls, reject unknown ones, then order and cast.

    Tolerant about containers, strict about values (§7.2): a column that is
    absent becomes an explicit null column, but a value that is present and
    uncastable raises rather than quietly becoming a null.
    """
    cols = dict(columns or CANONICAL)
    missing = [c for c in cols if c not in df.columns]
    out = df.with_columns([pl.lit(None, dtype=cols[c]).alias(c) for c in missing])

    extra = [c for c in out.columns if c not in cols]
    if extra:
        raise SchemaError(
            f"frame has columns not in the target schema: {sorted(extra)}. "
            f"Either add them to the schema deliberately, or drop them in the source. "
            f"Target columns: {list(cols)}"
        )
    return out.select([pl.col(c).cast(cols[c], strict=True) for c in cols])


def validate(df: pl.DataFrame, columns: Mapping[str, pl.DataType] | None = None) -> pl.DataFrame:
    """Assert the invariants a consumer may rely on. Returns df unchanged.

    Fails loudly, at the boundary, with the data in the message (§1.4).
    """
    cols = dict(columns or PUBLISHED)

    if list(df.columns) != list(cols):
        raise SchemaError(
            f"column set/order mismatch.\n  expected: {list(cols)}\n  got:      {list(df.columns)}"
        )

    for col in KEY:
        n_null = int(df[col].null_count())
        if n_null:
            raise SchemaError(f"{n_null} null(s) in key column {col!r}; keys must be complete")

    n_dupe = df.height - df.unique(subset=list(KEY)).height
    if n_dupe:
        dupes = (
            df.group_by(list(KEY))
            .len()
            .filter(pl.col("len") > 1)
            .sort(list(KEY))
            .head(5)
            .to_dicts()
        )
        raise SchemaError(f"{n_dupe} duplicate row(s) on key {KEY}; first few: {dupes}")

    n_prov = int(df["provenance"].null_count())
    if n_prov:
        raise SchemaError(f"{n_prov} row(s) with null provenance; every row must name its source")

    return df
