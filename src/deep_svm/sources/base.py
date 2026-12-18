"""The Source contract.

SOURCES STAY DUMB (REPO_BUILD_GUIDE §4.2). A source does **parse, rename, type**
and nothing else. No derived columns, no business rules, no cleverness.

This is not tidiness. If two input paths each compute their own derived column,
they *will* eventually disagree, and you will find out months later via a wrong
number in a model. All derivation lives in transforms.py, applied in one fixed
order by pipeline.py, so both paths get the identical arithmetic.
"""

from __future__ import annotations

import abc
from datetime import date

import polars as pl


class Source(abc.ABC):
    """Produces frames in the canonical schema and nothing else."""

    #: Written into every row's `provenance` column. Must be unique per source.
    name: str

    @abc.abstractmethod
    def fetch(self, start: date, end: date) -> pl.DataFrame:
        """Return canonical-schema rows for [start, end] inclusive.

        MUST NOT return rows outside the window: the caller trusts the window
        and does not re-filter. Returning an empty frame is a valid answer and
        must be distinguishable from failure — raise on failure, never return
        empty to mean "it broke" (§8.2).
        """
        raise NotImplementedError
