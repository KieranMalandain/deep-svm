"""Public Heston reference and evaluation commands (REPO_BUILD_GUIDE §6)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer
from polars.exceptions import PolarsError

from deep_svm.config import ScoreConfig, label_config, reference_config, validation_config
from deep_svm.pipeline import (
    run_audit_pde,
    run_label_bulk,
    run_label_manifest,
    run_label_pilot,
    run_label_verify,
    run_reference,
    run_score,
    run_validation,
)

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


def _report(call: Callable[[], dict[str, Any]]) -> None:
    try:
        result = call()
    except (OSError, ValueError, PolarsError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    typer.echo(json.dumps(result, allow_nan=False))


@app.command()
def label_pilot(vectors: int = typer.Option(4, min=1, help="Vectors per validation grid.")) -> None:
    """Measure bulk labeling throughput on evenly spread vectors and forecast the full run."""
    _report(lambda: run_label_pilot(label_config(), vectors))


@app.command()
def audit_pde(
    limit: int | None = typer.Option(None, min=1, help="Audit only a small spread (timing)."),
) -> None:
    """Run the stratified PDE audit. Resumable by chunk."""
    _report(lambda: run_audit_pde(label_config(), limit))


@app.command()
def label_bulk() -> None:
    """Label every frozen validation and diagnostic key. Resumable by chunk."""
    _report(lambda: run_label_bulk(label_config()))


@app.command()
def label_manifest(
    summary: Path = typer.Option(
        Path("docs/campaigns/2026-12-phase-a/results/A02_summary.json"),
        help="Compact tracked manifest and reconciliation.",
    ),
) -> None:
    """Hash every output, reconcile every key and write the compact summary."""
    _report(lambda: run_label_manifest(label_config(), summary))


@app.command()
def label_verify(
    chunk: str | None = typer.Option(None, help="Replay one chunk, as GRID:INDEX."),
) -> None:
    """Re-hash all outputs against the manifest and optionally replay one chunk."""
    _report(lambda: run_label_verify(label_config(), chunk))


if __name__ == "__main__":
    app()
