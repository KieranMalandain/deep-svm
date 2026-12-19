"""Public Heston reference and evaluation commands (REPO_BUILD_GUIDE §6)."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from polars.exceptions import PolarsError

from deep_svm.config import ScoreConfig, reference_config, validation_config
from deep_svm.pipeline import run_reference, run_score, run_validation

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def reference() -> None:
    """Price the configured Heston discovery cases and report their cross-checks."""
    try:
        result = run_reference(reference_config())
    except (OSError, ValueError, PolarsError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    typer.echo(json.dumps(result, allow_nan=False))


@app.command()
def verify_validation(
    target: str = typer.Option("local", help="Named frozen validation store."),
) -> None:
    """Verify the frozen validation arrays and report both public grid counts."""
    try:
        result = run_validation(validation_config(target))
    except (OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    typer.echo(json.dumps(result, allow_nan=False))


@app.command()
def score(reference: Path, predictions: Path) -> None:
    """Compare two keyed JSON row arrays using the sliced Heston scorecard."""
    try:
        result = run_score(ScoreConfig(reference=reference, predictions=predictions))
    except (OSError, ValueError, PolarsError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    typer.echo(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    app()
