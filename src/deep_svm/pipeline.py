"""Orchestration: fetch -> transform -> write. The only place the order lives.

This is the function `run.py` calls. It contains sequencing, not arithmetic:
every number is computed in transforms.py and every byte is written by
storage/writer.py, so both are testable without going through here.
"""

from __future__ import annotations

from dataclasses import dataclass

from deep_svm import schema, transforms
from deep_svm.config import Config
from deep_svm.sources.base import Source
from deep_svm.sources.demo import DemoSource
from deep_svm.storage import writer
from deep_svm.storage.backend import get_backend


@dataclass(frozen=True)
class RunReport:
    """What happened. Returned so the CLI can print it and tests can assert it."""

    rows_fetched: int
    rows_in_store: int
    table: str
    target: str

    def summary(self) -> str:
        return (
            f"fetched {self.rows_fetched} row(s); {self.table} now holds "
            f"{self.rows_in_store} row(s) on target={self.target}"
        )


def get_source(cfg: Config) -> Source:
    """Resolve the --source flag to an adapter. Add new sources here only."""
    if cfg.source == "demo":
        return DemoSource(entities=cfg.entities)
    raise ValueError(f"unhandled source {cfg.source!r}")


def run(cfg: Config) -> RunReport:
    source = get_source(cfg)

    raw = source.fetch(cfg.start, cfg.end)
    schema.validate(raw, schema.CANONICAL)

    enriched = transforms.apply_all(raw)
    enriched = schema.conform(enriched, schema.PUBLISHED)

    backend = get_backend(cfg.target, cfg.targets)
    total = writer.upsert(backend, cfg.table, enriched)

    return RunReport(
        rows_fetched=raw.height,
        rows_in_store=total,
        table=cfg.table,
        target=backend.name,
    )
