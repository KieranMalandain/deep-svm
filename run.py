"""Public Heston reference and evaluation commands (REPO_BUILD_GUIDE §6)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer
from polars.exceptions import PolarsError

from deep_svm.config import (
    ScoreConfig,
    label_config,
    reference_config,
    train_config,
    validation_config,
)
from deep_svm.pipeline import (
    run_audit_pde,
    run_checkpoint_diff,
    run_eval,
    run_jump_check,
    run_label_bulk,
    run_label_manifest,
    run_label_pilot,
    run_label_verify,
    run_preflight_command,
    run_reference,
    run_score,
    run_train,
    run_validation,
)
from deep_svm.train.checkpoint import REL_TOL
from deep_svm.train.loop import (
    EXIT_INTERRUPTED,
    EXIT_OOM,
    TrainingInterrupted,
    TrainingOutOfMemory,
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


@app.command()
def train(
    config: Path = typer.Option(..., help="Training YAML, for example config/training_smoke.yaml."),
    out: Path = typer.Option(..., help="Run directory for checkpoints and summary (under data/)."),
    resume: Path | None = typer.Option(None, help="Continue from this checkpoint (same config)."),
    resume_latest: bool = typer.Option(
        False,
        help="Continue from OUT/ckpt_latest.pt if it exists, else start fresh (Slurm requeue).",
    ),
    allow_dirty: bool = typer.Option(
        False, help="Let a baseline_* config run from a dirty tree (recorded in provenance)."
    ),
    chunk_size: int | None = typer.Option(
        None, min=1, help="Override chunk_size (the preflight's choice, same for R and B)."
    ),
) -> None:
    """Train with Adam, RAR and frozen-pool L-BFGS; write restartable checkpoints.

    Exit codes: 0 finished, 2 refused or failed (message on stderr), 3 device out of memory
    (OUT/oom.json, no checkpoint written), 75 stopped on SIGUSR1 at a safe point (requeue).
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        result = run_train(
            train_config(config),
            out,
            resume,
            resume_latest,
            config_path=config,
            allow_dirty=allow_dirty,
            chunk_size=chunk_size,
        )
    except TrainingInterrupted as exc:
        typer.echo(json.dumps({"status": "interrupted", "checkpoint": str(exc.checkpoint)}))
        typer.echo(str(exc), err=True)
        raise typer.Exit(EXIT_INTERRUPTED) from exc
    except TrainingOutOfMemory as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(EXIT_OOM) from exc
    except (OSError, ValueError, PolarsError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    typer.echo(json.dumps(result, allow_nan=False))


@app.command(name="eval")
def evaluate(
    checkpoint: Path = typer.Option(..., help="Checkpoint written by `train`."),
    grid: str = typer.Option("headline", help="Validation grid: headline or dense_strike."),
    out: Path = typer.Option(..., help="Directory for the scorecard JSON and figure."),
    chunk: int = typer.Option(4096, min=1, help="Rows per autodiff chunk."),
    vectors: int | None = typer.Option(None, min=1, help="Only the first N vectors (timing)."),
    figure: bool = typer.Option(False, help="Also write the smoke figure."),
) -> None:
    """Score a checkpoint against the A02 validation labels (one grid per call)."""
    _report(lambda: run_eval(label_config(), checkpoint, grid, out, chunk, vectors, figure))


@app.command()
def jump_check(checkpoint: Path = typer.Option(..., help="Checkpoint written by `train`.")) -> None:
    """Measure the A1 unit-Delta jump at x = 0 on a checkpointed model (A03 method)."""
    _report(lambda: run_jump_check(checkpoint))


@app.command()
def checkpoint_diff(
    left: Path,
    right: Path,
    mode: str = typer.Option(
        "exact", help="exact (bit-identical), resume (same device) or cross-device (CUDA vs CPU)."
    ),
    rel_tol: float = typer.Option(REL_TOL, help="Relative tolerance on model/Adam/history leaves."),
) -> None:
    """Compare two checkpoints leaf by leaf, judged under MODE (docs/BOUCHET_HPC.md section 6)."""
    _report(lambda: run_checkpoint_diff(left, right, mode, rel_tol))


@app.command()
def preflight(
    out: Path = typer.Option(..., help="Directory for preflight.json (small, rsync it home)."),
    run_dir_parent: Path = typer.Option(..., help="Scratch directory for the check runs."),
    device: str = typer.Option("cuda", help="cuda on a GPU node; cpu is the Mac dry run."),
    labels: bool = typer.Option(False, help="Also run P10 (label-verify, scored smoke)."),
    partition_max: str | None = typer.Option(None, help="Partition time limit, e.g. 3-00:00:00."),
    lead_seconds: float = typer.Option(600.0, help="The #SBATCH --signal lead time in seconds."),
    p7_budget_s: float = typer.Option(
        1200.0, help="Wall budget of P7 (long L-BFGS stretch); on expiry it measures what ran."
    ),
    reference: Path | None = typer.Option(
        None, help="Mac reference JSON for P3/P5 (default: the committed A06 reference)."
    ),
    write_reference: Path | None = typer.Option(
        None, help="Write the Mac reference JSON (P3, P5) to this path and exit."
    ),
) -> None:
    """One go/no-go for the first GPU session: checks P0-P10, ends in GO, NO-GO or MAC-DRY-RUN."""
    try:
        code = run_preflight_command(
            out, run_dir_parent, device, labels, partition_max, lead_seconds,
            write_reference, typer.echo, reference, p7_budget_s,
        )  # fmt: skip
    except (OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    raise typer.Exit(code)


if __name__ == "__main__":
    app()
