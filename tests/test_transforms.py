"""Derived columns, including the tie-break. This is where silent wrongness lives."""

from __future__ import annotations

from datetime import date

import polars as pl

from deep_svm import schema, transforms


def test_rank_is_descending_within_session(canonical_frame):
    out = transforms.add_value_rank(canonical_frame)
    day1 = out.filter(pl.col("session_date") == date(2026, 9, 1)).sort("entity")
    # AAA=101 beats BBB=100, so AAA ranks 1.
    assert day1["value_rank"].to_list() == [1, 2]


def test_ties_take_the_minimum_rank():
    """Two equal values both get rank 1 and the next distinct value gets 3."""
    tied = schema.conform(
        pl.DataFrame(
            {
                "session_date": [date(2026, 9, 1)] * 3,
                "entity": ["AAA", "BBB", "CCC"],
                "metric": ["level"] * 3,
                "value": [100.0, 100.0, 99.0],
                "provenance": ["test"] * 3,
            }
        )
    )
    out = transforms.add_value_rank(tied).sort("entity")
    assert out["value_rank"].to_list() == [1, 1, 3]


def test_transform_is_pure(canonical_frame):
    """apply_all must not mutate its input."""
    before = canonical_frame.clone()
    transforms.apply_all(canonical_frame)
    assert canonical_frame.equals(before)
