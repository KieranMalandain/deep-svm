"""End to end on synthetic data. Needs no real data at all.

This is the test that keeps the §14 promise "runs from a clean clone". Delete it
only when a real source has an equivalent, and never leave the repo with no
end-to-end test at all.
"""

from __future__ import annotations

from datetime import date

from deep_svm import pipeline, schema
from deep_svm.storage import writer
from deep_svm.storage.backend import get_backend


def test_full_run_produces_a_published_store(config):
    report = pipeline.run(config)

    assert report.rows_fetched == 4  # 2 entities x 2 sessions
    assert report.rows_in_store == 4
    assert "observations" in report.summary()

    backend = get_backend(config.target, config.targets)
    stored = writer.read(backend, config.table)
    schema.validate(stored, schema.PUBLISHED)
    assert stored["session_date"].to_list() == [
        date(2026, 9, 1),
        date(2026, 9, 1),
        date(2026, 9, 2),
        date(2026, 9, 2),
    ]


def test_rerunning_the_same_window_changes_nothing(config):
    pipeline.run(config)
    backend = get_backend(config.target, config.targets)
    first = writer.read(backend, config.table)

    pipeline.run(config)
    second = writer.read(backend, config.table)

    assert first.equals(second)
