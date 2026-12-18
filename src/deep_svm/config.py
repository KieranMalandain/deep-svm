"""CLI flags + YAML -> ONE validated Config object (REPO_BUILD_GUIDE §5.2).

Validation happens at this boundary and nowhere else. Downstream code receives a
Config it can trust and never re-checks.

The two most expensive config bugs, both seen in practice:

  1. A permissive default that changed the MEANING of a request. A missing
     `--end` became a far-future date; harmless for a file source, but for an
     API it turned a daily run into a full-history pull. It worked, so nobody
     noticed for weeks — it was just slow. See §5.3.
  2. Two names for the same thing, drifting apart. One name, one meaning, one
     place it is resolved.

Hence: `resolve_window` is a single named, unit-tested function, and `echo()`
prints what was actually resolved at the start of every run. Resolution the user
cannot see is resolution the user cannot check.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SourceName = Literal["demo"]

# Every relative path in this repo is relative to the REPO ROOT, never to the
# current working directory. Resolving against the cwd meant `run.py` worked
# from the repo root and failed with "missing config file" from anywhere else —
# and a target `root: data` silently created a second store under whatever
# directory you happened to be in.
#
# src/<pkg>/config.py -> parents[2] is the repo root. That holds because uv
# installs the project in editable mode (its default), so __file__ is the file
# in the checkout, not a copy in site-packages.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SETTINGS = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_DOMAIN = PROJECT_ROOT / "config" / "domain.yaml"


class ConfigError(Exception):
    """Invalid configuration. The message says what to do instead."""


class Config(BaseModel):
    """Everything the pipeline needs, already validated."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: SourceName
    target: str = "local"
    start: date
    end: date
    table: str = "observations"
    entities: tuple[str, ...] = ()
    targets: dict[str, dict[str, str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Config:
        if self.end < self.start:
            raise ConfigError(
                f"--end {self.end} precedes --start {self.start}. Pass --date for a single session."
            )
        if self.target not in self.targets:
            raise ConfigError(
                f"unknown --target {self.target!r}. "
                f"Configured targets: {sorted(self.targets)}. "
                f"Add one to {DEFAULT_SETTINGS} rather than passing a path."
            )
        if not self.entities:
            raise ConfigError(
                f"no entities enabled. Enable at least one block in {DEFAULT_DOMAIN}."
            )
        return self

    def echo(self) -> str:
        """One line, printed at the start of every run (§5.3)."""
        return (
            f"Window: {self.start} -> {self.end} | source={self.source} "
            f"target={self.target} | entities={','.join(self.entities)} "
            f"| table={self.table}"
        )


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"missing config file {path}. Copy it from the template.")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping at the top level")
    return data


def resolve_target_roots(
    targets: dict[str, dict[str, str]], *, base: Path = PROJECT_ROOT
) -> dict[str, dict[str, str]]:
    """Make every target's relative `root` absolute, anchored at the repo root.

    Done here, once, at the config boundary (§5.2), so storage never sees a path
    whose meaning depends on where the command was launched. Absolute roots are
    left alone.
    """
    resolved: dict[str, dict[str, str]] = {}
    for name, spec in targets.items():
        out = dict(spec)
        root = out.get("root")
        if root is not None and not Path(root).is_absolute():
            out["root"] = str(base / root)
        resolved[name] = out
    return resolved


def resolve_window(
    start: date | None, end: date | None, single: date | None, *, today: date
) -> tuple[date, date]:
    """Turn the three window flags into one closed interval.

    THE RULE (§5.3): defaults must be safe, not convenient. An omitted window
    means "the most recent complete session", i.e. yesterday — NOT "everything".
    A default that means "everything" is one typo away from a full-history pull
    against a metered vendor API.
    """
    if single is not None:
        if start is not None or end is not None:
            raise ConfigError("--date cannot be combined with --start/--end; pick one form")
        return single, single
    if start is None and end is None:
        yesterday = today - timedelta(days=1)
        return yesterday, yesterday
    if start is None or end is None:
        raise ConfigError(
            "--start and --end must be given together. "
            "For one session use --date; for an open window state both ends explicitly."
        )
    return start, end


def build_config(
    *,
    source: str,
    target: str = "local",
    start: date | None = None,
    end: date | None = None,
    single: date | None = None,
    settings_path: Path = DEFAULT_SETTINGS,
    domain_path: Path = DEFAULT_DOMAIN,
    today: date | None = None,
) -> Config:
    """The one way to obtain a Config. Called from run.py and from tests."""
    settings = _load_yaml(settings_path)
    domain = _load_yaml(domain_path)

    resolved_start, resolved_end = resolve_window(start, end, single, today=today or date.today())

    entities = tuple(
        code for code, block in (domain.get("entities") or {}).items() if block.get("enabled")
    )

    try:
        return Config(
            source=source,  # type: ignore[arg-type]  # pydantic validates against SourceName
            target=target,
            start=resolved_start,
            end=resolved_end,
            table=settings.get("table", "observations"),
            entities=entities,
            targets=resolve_target_roots(settings.get("targets") or {}),
        )
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc
