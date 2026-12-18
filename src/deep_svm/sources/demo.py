"""A synthetic source, so the repo runs end to end on day one with no data.

DELETE THIS FILE once a real source exists. Until then it is what makes
`uv run python run.py build` and the test suite work on a fresh clone, which is
the §14 definition-of-done item that is otherwise never actually verified.
"""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl

from deep_svm import schema
from deep_svm.sources.base import Source


class DemoSource(Source):
    """Deterministic fake data. Same input, same output, always (§7.1)."""

    name = "demo"

    def __init__(self, entities: tuple[str, ...] = ("AAA", "BBB")) -> None:
        self.entities = entities

    def fetch(self, start: date, end: date) -> pl.DataFrame:
        if end < start:
            raise ValueError(f"end {end} precedes start {start}")

        rows: list[dict[str, object]] = []
        day = start
        i = 0
        while day <= end:
            for entity in self.entities:
                rows.append(
                    {
                        "session_date": day,
                        "entity": entity,
                        "metric": "level",
                        "value": 100.0 + i,
                        "provenance": self.name,
                    }
                )
                i += 1
            day += timedelta(days=1)

        if not rows:
            return schema.empty()
        return schema.conform(pl.DataFrame(rows))
