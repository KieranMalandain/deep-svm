"""Coordinate public reference, frozen input and scorecard commands."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from deep_svm import labeling
from deep_svm.config import LabelRun, ReferenceConfig, ScoreConfig, Target, TrainConfig
from deep_svm.frozen import load_validation
from deep_svm.plotting import smoke_figure
from deep_svm.reference import engine_manifest, quantlib_price, reference_record
from deep_svm.schema import conform_queries, conform_results, digest, read_rows
from deep_svm.scorecard import scorecard
from deep_svm.train.checkpoint import (
    REL_TOL,
    diff_checkpoints,
    load_checkpoint,
    newest_checkpoint,
)
from deep_svm.train.evaluate import (
    jump_table,
    model_from_checkpoint,
    reference_curve,
    score_validation,
)
from deep_svm.train.loop import run_training


def run_reference(cfg: ReferenceConfig) -> dict[str, Any]:
    points = [point.model_dump() for point in cfg.points]
    suite = {"split": "discovery", "recipe": "explicit Heston cases", "points": points}
    suite_hash = digest(suite)
    conform_queries([{**point, "suite_hash": suite_hash, "split": "discovery"} for point in points])
    engine = engine_manifest(cfg.fourier, cfg.quantlib_order)
    engine_hash = digest(engine)
    records = []
    checks = []
    for point in cfg.points:
        records.append(reference_record(point, suite_hash, "discovery", engine_hash, cfg.fourier))
        method = "payoff" if point.tau == 0 else "black-scholes" if point.sigma == 0 else "quantlib"
        check: dict[str, str | float | None] = {
            "suite_hash": suite_hash,
            "point_id": point.point_id,
            "method": method,
        }
        try:
            check.update(u=quantlib_price(point, cfg.quantlib_order), reason=None)
        except (ArithmeticError, RuntimeError) as exc:
            # QuantLib surfaces numerical failures as RuntimeError; keep the Fourier attempt.
            check.update(u=None, reason=f"{method} failed: {exc}")
        checks.append(check)
    return {
        "suite": suite,
        "engine": engine,
        "rows": conform_results(records).to_dicts(),
        "price_checks": checks,
    }


def run_validation(cfg: Target) -> dict[str, Any]:
    suite = load_validation(cfg.store, cfg.manifest)
    return {"suite_hash": suite.suite_hash, "counts": suite.counts}


def run_score(cfg: ScoreConfig) -> dict[str, Any]:
    result = scorecard(read_rows(cfg.reference), read_rows(cfg.predictions))
    return {
        "slices": result.slices.to_dicts(),
        "signed_errors": result.signed_errors.to_dicts(),
        "shape": result.shape.to_dicts(),
    }


def run_label_pilot(cfg: LabelRun, vectors: int) -> dict[str, Any]:
    return labeling.run_pilot(cfg, vectors)


def run_label_bulk(cfg: LabelRun) -> dict[str, Any]:
    return labeling.run_bulk(cfg)


def run_audit_pde(cfg: LabelRun, limit: int | None) -> dict[str, Any]:
    return labeling.run_audit(cfg, limit)


def run_label_manifest(cfg: LabelRun, summary: Path) -> dict[str, Any]:
    return labeling.write_manifest(cfg, summary)


def run_label_verify(cfg: LabelRun, chunk: str | None) -> dict[str, Any]:
    grid, _, index = chunk.partition(":") if chunk else ("", "", "")
    return labeling.verify_labels(cfg, (grid, int(index)) if chunk else None)


# ----------------------------------------------------------------------------- training (A04)


def run_train(
    cfg: TrainConfig,
    out: Path,
    resume: Path | None,
    resume_latest: bool,
    *,
    config_path: Path | None = None,
    allow_dirty: bool = False,
    chunk_size: int | None = None,
) -> dict[str, Any]:
    if chunk_size is not None:
        # The preflight picks one chunk size for R and B; applying it here keeps the committed
        # YAMLs untouched (a read-only deploy). It enters the config fingerprint like any field.
        cfg = TrainConfig.model_validate({**cfg.model_dump(mode="json"), "chunk_size": chunk_size})
    if resume is not None and resume_latest:
        raise ValueError("choose one of --resume and --resume-latest")
    if resume_latest:
        # The first launch of a requeued job has no checkpoint yet and starts fresh.
        resume = newest_checkpoint(out)
    result = run_training(cfg, out, resume=resume, config_path=config_path, allow_dirty=allow_dirty)
    return {
        "out": str(result.out),
        "final_checkpoint": str(result.final_checkpoint),
        **result.summary,
    }


def run_eval(
    cfg: LabelRun,
    checkpoint: Path,
    grid: str,
    out: Path,
    chunk: int,
    vectors: int | None,
    figure: bool,
) -> dict[str, Any]:
    model, payload = model_from_checkpoint(checkpoint)
    summary, predictions = score_validation(model, cfg, grid, chunk_size=chunk, vectors=vectors)
    summary["checkpoint"] = str(checkpoint)
    summary["stage"] = payload["stage"]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"scorecard_{grid}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False, sort_keys=True), encoding="utf-8"
    )
    if figure:
        history = {
            "adam": payload["history"],
            "lbfgs_closures": payload["lbfgs_log"],
            "rar_events": payload["rar_events"],
        }
        smoke_figure(history, reference_curve(predictions, cfg, grid), out / f"smoke_{grid}.png")
        summary["figure"] = str(out / f"smoke_{grid}.png")
    return summary


def run_jump_check(checkpoint: Path) -> dict[str, Any]:
    model, payload = model_from_checkpoint(checkpoint)
    return {"checkpoint": str(checkpoint), "stage": payload["stage"], **jump_table(model)}


def run_checkpoint_diff(
    left: Path, right: Path, mode: str = "exact", rel_tol: float = REL_TOL
) -> dict[str, Any]:
    return diff_checkpoints(
        load_checkpoint(left), load_checkpoint(right), mode=mode, rel_tol=rel_tol
    )


def run_preflight_command(
    out: Path,
    run_dir_parent: Path,
    device: str,
    labels: bool,
    partition_max: str | None,
    lead_seconds: float,
    write_reference: Path | None,
    echo: Callable[[str], None],
    reference: Path | None = None,
    p7_budget_s: float = 1200.0,
) -> int:
    """Run the preflight (or write its Mac reference). Returns the process exit code."""
    from deep_svm import preflight

    if device not in ("cpu", "cuda"):
        raise ValueError(f"device must be cpu or cuda, got {device!r}")
    opts = preflight.PreflightOptions(
        out=out,
        run_dir_parent=run_dir_parent,
        device=device,
        labels=labels,
        partition_max_s=None if partition_max is None else preflight.parse_duration(partition_max),
        lead_seconds=lead_seconds,
        p7_budget_s=p7_budget_s,
        reference=reference or preflight.REFERENCE_PATH,
    )
    if write_reference is not None:
        if device != "cpu":
            raise ValueError("the reference is a Mac float64 CPU artefact: use --device cpu")
        built = preflight.build_reference(opts)
        write_reference.write_text(
            json.dumps(built, allow_nan=False, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        echo(f"wrote {write_reference} ({write_reference.stat().st_size} bytes)")
        return 0
    report = preflight.run_preflight(opts, echo)
    return 1 if report["final"].startswith("PREFLIGHT NO-GO") else 0
