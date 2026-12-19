"""Coordinate public reference, frozen input and scorecard commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from deep_svm import labeling
from deep_svm.config import LabelRun, ReferenceConfig, ScoreConfig, Target
from deep_svm.frozen import load_validation
from deep_svm.reference import engine_manifest, quantlib_price, reference_record
from deep_svm.schema import conform_queries, conform_results, digest, read_rows
from deep_svm.scorecard import scorecard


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
