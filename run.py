"""THIN entry point (REPO_BUILD_GUIDE §6). Parse flags -> pipeline.run(cfg).

No business logic lives here. Everything importable and tested is under
`src/deep_svm/`; this file only wires flags to it.

    uv run python run.py build
    uv run python run.py build --date 2026-09-01
    uv run python run.py build --start 2026-08-01 --end 2026-08-31
    uv run python run.py build --target local --source demo
    uv run python run.py show
"""

from __future__ import annotations

import io
import sys
from datetime import date, datetime

import typer

# Some terminals (notably Windows consoles) default to cp1252, which raises on the box-drawing
# characters polars uses to print a frame. Fix it once, here, at the boundary.
if (
    isinstance(sys.stdout, io.TextIOWrapper)
    and sys.stdout.encoding
    and sys.stdout.encoding.lower() != "utf-8"
):
    sys.stdout.reconfigure(encoding="utf-8")

from deep_svm import pipeline  # noqa: E402  (must follow the stdout fix)
from deep_svm.config import ConfigError, build_config
from deep_svm.storage import writer
from deep_svm.storage.backend import get_backend

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)

SOURCE = typer.Option("demo", "--source", help="Which input adapter to read from.")
TARGET = typer.Option("local", "--target", help="Named target from config/settings.yaml.")
START = typer.Option(None, "--start", formats=["%Y-%m-%d"], help="Window start (inclusive).")
END = typer.Option(None, "--end", formats=["%Y-%m-%d"], help="Window end (inclusive).")
DATE = typer.Option(None, "--date", formats=["%Y-%m-%d"], help="Shorthand for one session.")


def _to_date(dt: datetime | None) -> date | None:
    return dt.date() if dt is not None else None


@app.command()
def build(
    source: str = SOURCE,
    target: str = TARGET,
    start: datetime | None = START,
    end: datetime | None = END,
    date_: datetime | None = DATE,
) -> None:
    """Fetch, transform and upsert one window into the store."""
    try:
        cfg = build_config(
            source=source,
            target=target,
            start=_to_date(start),
            end=_to_date(end),
            single=_to_date(date_),
        )
    except ConfigError as exc:
        typer.secho(f"config error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    typer.echo(cfg.echo())
    report = pipeline.run(cfg)
    typer.echo(report.summary())


@app.command()
def show(
    target: str = TARGET,
    limit: int = typer.Option(10, "--limit", help="Rows to print."),
) -> None:
    """Print the head of the store. Read-only."""
    try:
        cfg = build_config(source="demo", target=target)
    except ConfigError as exc:
        typer.secho(f"config error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    backend = get_backend(cfg.target, cfg.targets)
    df = writer.read(backend, cfg.table)
    typer.echo(f"{cfg.table} on target={backend.name}: {df.height} row(s)")
    typer.echo(str(df.head(limit)))


if __name__ == "__main__":
    app()
