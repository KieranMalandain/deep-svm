"""Config validation. Cheap to write, and it documents the validity matrix."""

from __future__ import annotations

from datetime import date

import pytest

from deep_svm.config import (
    PROJECT_ROOT,
    Config,
    ConfigError,
    build_config,
    resolve_target_roots,
    resolve_window,
)


def test_omitted_window_defaults_to_yesterday_not_everything():
    """THE §5.3 test. A default must not change the meaning of the request.

    An omitted window once resolved to a far-future end date, which turned a
    daily run into a full-history pull against a metered API. It "worked" — it
    was just slow — and nobody noticed for weeks.
    """
    start, end = resolve_window(None, None, None, today=date(2026, 9, 2))
    assert (start, end) == (date(2026, 9, 1), date(2026, 9, 1))


def test_date_is_shorthand_for_a_single_session():
    start, end = resolve_window(None, None, date(2026, 7, 4), today=date(2026, 9, 2))
    assert start == end == date(2026, 7, 4)


def test_date_cannot_be_combined_with_start_or_end():
    with pytest.raises(ConfigError, match="pick one form"):
        resolve_window(date(2026, 1, 1), None, date(2026, 7, 4), today=date(2026, 9, 2))


def test_half_open_window_is_rejected_rather_than_guessed():
    with pytest.raises(ConfigError, match="must be given together"):
        resolve_window(date(2026, 1, 1), None, None, today=date(2026, 9, 2))


def test_reversed_window_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="precedes"):
        Config(
            source="demo",
            target="local",
            start=date(2026, 9, 2),
            end=date(2026, 9, 1),
            entities=("AAA",),
            targets={"local": {"kind": "local", "root": str(tmp_path)}},
        )


def test_unknown_target_names_the_configured_ones(tmp_path):
    with pytest.raises(ConfigError, match="Configured targets"):
        Config(
            source="demo",
            target="prod",
            start=date(2026, 9, 1),
            end=date(2026, 9, 1),
            entities=("AAA",),
            targets={"local": {"kind": "local", "root": str(tmp_path)}},
        )


def test_no_enabled_entities_is_an_error_not_an_empty_run(tmp_path):
    with pytest.raises(ConfigError, match="no entities enabled"):
        Config(
            source="demo",
            target="local",
            start=date(2026, 9, 1),
            end=date(2026, 9, 1),
            entities=(),
            targets={"local": {"kind": "local", "root": str(tmp_path)}},
        )


def test_echo_names_every_resolved_value(config):
    line = config.echo()
    for expected in ["2026-09-01", "2026-09-02", "demo", "local", "AAA", "observations"]:
        assert expected in line


def test_relative_target_root_is_anchored_at_the_repo_root(tmp_path):
    """`root: data` must mean <repo>/data wherever the command is launched from."""
    out = resolve_target_roots(
        {"local": {"kind": "local", "root": "data"}, "abs": {"root": str(tmp_path)}},
        base=tmp_path / "repo",
    )
    assert out["local"]["root"] == str(tmp_path / "repo" / "data")
    assert out["abs"]["root"] == str(tmp_path)  # absolute roots are untouched


def test_build_config_does_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    """Running from outside the repo once failed with 'missing config file'."""
    monkeypatch.chdir(tmp_path)
    cfg = build_config(source="demo", today=date(2026, 9, 2))
    assert cfg.targets["local"]["root"] == str(PROJECT_ROOT / "data")
