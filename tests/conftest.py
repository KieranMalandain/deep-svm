"""Shared fixtures.

The synthetic frames here exercise MECHANICS — shapes, alignment, null
propagation, idempotency. They are explicitly NOT a substitute for a real
sample: synthetic fixtures encode your assumptions and then confirm them
(REPO_BUILD_GUIDE §7.1).

Once real data exists, commit a real sample under `tests/fixtures/` and assert
its exact numbers — row counts, subtype counts, key uniqueness. Tests that need
a real store that cannot be committed get `@pytest.mark.needs_data` and are
excluded from CI.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from deep_svm import schema
from deep_svm.config import Config
from deep_svm.storage.backend import Backend

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def canonical_frame() -> pl.DataFrame:
    """Two entities, two sessions, one metric. Deterministic."""
    return schema.conform(
        pl.DataFrame(
            {
                "session_date": [date(2026, 9, 1), date(2026, 9, 1), date(2026, 9, 2)],
                "entity": ["AAA", "BBB", "AAA"],
                "metric": ["level", "level", "level"],
                "value": [101.0, 100.0, 102.0],
                "provenance": ["test", "test", "test"],
            }
        )
    )


@pytest.fixture
def backend(tmp_path: Path) -> Backend:
    return Backend(name="test", root=tmp_path)


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(
        source="demo",
        target="local",
        start=date(2026, 9, 1),
        end=date(2026, 9, 2),
        table="observations",
        entities=("AAA", "BBB"),
        targets={"local": {"kind": "local", "root": str(tmp_path)}},
    )
