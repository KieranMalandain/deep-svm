"""Chunked, resumable bulk labeling, the PDE audit run, manifests and reconciliation (A02).

Chunks are whole blocks of branch vectors. A chunk's file depends only on its inputs and the
label policy, so a crashed run loses at most the chunks in flight and a rerun reproduces every
byte. Files are written to a temporary name and renamed, so a file that exists is complete.
Only public validation and diagnostic arrays are read (`frozen` refuses sealed paths).
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from polars.exceptions import PolarsError

from deep_svm.audit import STRATA, Target, audit_rows, select_targets
from deep_svm.config import AuditSettings, LabelPolicy, LabelRun
from deep_svm.frozen import (
    DIAGNOSTIC_GRIDS,
    VALIDATION_GRIDS,
    FrozenGrid,
    load_diagnostic,
    load_validation,
)
from deep_svm.labels import (
    STATUS_NAMES,
    AuditEvidence,
    file_sha256,
    label_engine,
    label_frame,
    write_atomic,
)
from deep_svm.reference import FourierSettings
from deep_svm.schema import OUTPUTS, PHYSICAL_FIELDS, digest, public_path
from deep_svm.scorecard import slice_masks

ALL_GRIDS = (*VALIDATION_GRIDS, *DIAGNOSTIC_GRIDS)
AUDIT_GRIDS = ("headline", "dense_strike", "slide8", "figure3")
RUN_LOG = "run_log.jsonl"


@dataclass(frozen=True)
class Job:
    """One chunk: a block of vectors of one frozen grid, written to one file."""

    grid: str
    start: int
    stop: int
    path: Path


@dataclass(frozen=True)
class Context:
    store: Path
    manifest: Path
    fourier: FourierSettings
    order: int
    policy: LabelPolicy
    audit: AuditEvidence | None


@cache
def load_grid(store: Path, manifest: Path, name: str) -> FrozenGrid:
    if name in VALIDATION_GRIDS:
        suite = load_validation(store, manifest)
        return suite.headline if name == "headline" else suite.dense_strike
    return load_diagnostic(store, name, manifest)


def _context(run: LabelRun, audit: AuditEvidence | None = None) -> Context:
    return Context(
        run.target.store,
        run.target.manifest,
        run.fourier,
        run.order,
        run.labels,
        audit,
    )


def expected_engine_hash(context: Context) -> str:
    audit = context.audit.meta if context.audit else None
    return digest(label_engine(context.fourier, context.order, context.policy, audit))


def plan_jobs(run: LabelRun, out: Path, grids: Iterable[str] = ALL_GRIDS) -> list[Job]:
    """Contiguous blocks of `chunk_vectors` vectors per grid, named by chunk index."""
    jobs = []
    for name in grids:
        grid = load_grid(run.target.store, run.target.manifest, name)
        size = run.labels.chunk_vectors
        for index, start in enumerate(range(0, grid.points.shape[0], size)):
            stop = min(start + size, grid.points.shape[0])
            jobs.append(Job(name, start, stop, out / name / f"chunk_{index:04d}.parquet"))
    return jobs


def _stored_column(path: Path, column: str) -> str | None:
    try:
        return pl.read_parquet(path, columns=[column])[column][0]
    except (OSError, PolarsError, IndexError):
        return None


def _stored_engine(path: Path) -> str | None:
    return _stored_column(path, "engine_hash")


def label_job(job: Job, context: Context) -> dict[str, Any]:
    """Worker entry point. A finished chunk is reused only if its engine hash is current.

    A chunk made by different code, budgets or audit evidence would carry other statuses and audit
    columns, so reuse after any change would publish a stale label under a new manifest.
    """
    started = time.perf_counter()
    expected = expected_engine_hash(context)
    if job.path.exists() and _stored_engine(job.path) == expected:
        return {"path": str(job.path), "skipped": True, "seconds": 0.0}
    grid = load_grid(context.store, context.manifest, job.grid)
    queries = grid.queries(range(job.start, job.stop))
    frame = label_frame(queries, context.fourier, context.order, context.policy, context.audit)
    sha = write_atomic(frame, job.path)
    return {
        "path": str(job.path),
        "skipped": False,
        "rows": frame.height,
        "sha256": sha,
        "seconds": time.perf_counter() - started,
    }


def _append_log(store: Path, event: dict[str, Any]) -> None:
    store.mkdir(parents=True, exist_ok=True)
    with (store / RUN_LOG).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")


def _run_jobs(run: LabelRun, jobs: list[Job], context: Context) -> list[dict[str, Any]]:
    results = []
    with ProcessPoolExecutor(max_workers=run.labels.workers) as pool:
        for result in pool.map(label_job, jobs, [context] * len(jobs)):
            results.append(result)
            _append_log(run.store, {"event": "chunk", **result})
    return results


def audit_context(run: LabelRun) -> Context:
    """Bind the audit outputs into the engine identity, or none if no audit exists."""
    audit = load_audit(run.store)
    if audit is None:
        return _context(run)
    files = [
        {"path": p.name, "sha256": file_sha256(p)}
        for p in sorted((run.store / "audit").glob("chunk_*.parquet"))
    ]
    meta = {"settings": run.labels.audit.model_dump(), "outputs": digest(files)}
    return _context(run, AuditEvidence(audit, meta))


def load_audit(store: Path) -> pl.DataFrame | None:
    files = sorted((store / "audit").glob("chunk_*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files]) if files else None


def run_pilot(run: LabelRun, vectors: int) -> dict[str, Any]:
    """Measure bulk throughput on evenly spread vectors of both validation grids."""
    out = run.store / "pilot"
    jobs = []
    for name in VALIDATION_GRIDS:
        grid = load_grid(run.target.store, run.target.manifest, name)
        step = grid.points.shape[0] // vectors
        jobs += [
            Job(name, v, v + 1, out / name / f"vector_{v:03d}.parquet")
            for v in range(0, grid.points.shape[0], step)[:vectors]
        ]
    started = time.perf_counter()
    context = _context(run)
    results = _run_jobs(run, jobs, context)
    wall = time.perf_counter() - started
    rows = sum(r.get("rows", 0) for r in results)
    full = sum(
        load_grid(run.target.store, run.target.manifest, g).points.shape[0]
        * load_grid(run.target.store, run.target.manifest, g).points.shape[1]
        * load_grid(run.target.store, run.target.manifest, g).points.shape[2]
        for g in ALL_GRIDS
    )
    report = {
        "pilot_rows": rows,
        "pilot_wall_seconds": wall,
        "workers": run.labels.workers,
        "rows_per_second": rows / wall,
        "cpu_seconds_per_row": sum(r["seconds"] for r in results) / rows,
        "full_rows_incl_diagnostics": full,
        "forecast_full_wall_hours": full / (rows / wall) / 3600,
    }
    _append_log(run.store, {"event": "pilot", **report})
    return report


def run_bulk(run: LabelRun) -> dict[str, Any]:
    started = time.perf_counter()
    context = audit_context(run)
    jobs = plan_jobs(run, run.store / "labels")
    results = _run_jobs(run, jobs, context)
    report = {
        "chunks": len(jobs),
        "skipped": sum(r["skipped"] for r in results),
        "rows": sum(r.get("rows", 0) for r in results),
        "audited_rows": context.audit.frame.height if context.audit else 0,
        "engine_hash": expected_engine_hash(context),
        "wall_seconds": time.perf_counter() - started,
    }
    _append_log(run.store, {"event": "bulk", **report})
    return report


@dataclass(frozen=True)
class AuditJob:
    path: Path
    targets: list[Target]


def audit_job(job: AuditJob, context: Context, settings: AuditSettings) -> dict[str, Any]:
    started = time.perf_counter()
    expected = digest(
        label_engine(context.fourier, context.order, context.policy, settings.model_dump())
        | {"targets": [t.point_id for t in job.targets]}
    )
    if job.path.exists() and _stored_column(job.path, "audit_engine") == expected:
        return {"path": str(job.path), "skipped": True, "seconds": 0.0}
    points = []
    for target in job.targets:
        grid = load_grid(context.store, context.manifest, target.grid)
        points.append(grid.points.reshape(-1, len(PHYSICAL_FIELDS))[target.index])
    frame = audit_rows(
        np.array(points),
        context.fourier,
        context.order,
        context.policy,
        settings,
        [t.point_id for t in job.targets],
    ).with_columns(
        pl.Series("grid", [t.grid for t in job.targets]),
        pl.Series("strata", ["|".join(t.strata) for t in job.targets]),
        pl.lit(expected).alias("audit_engine"),
    )
    write_atomic(frame, job.path)
    return {
        "path": str(job.path),
        "skipped": False,
        "rows": frame.height,
        "seconds": time.perf_counter() - started,
    }


def run_audit(run: LabelRun, limit: int | None = None) -> dict[str, Any]:
    """Select the stratified sample from inputs only, audit it in parallel chunks."""
    started = time.perf_counter()
    settings = run.labels.audit
    grids = {name: load_grid(run.target.store, run.target.manifest, name) for name in AUDIT_GRIDS}
    targets = select_targets(grids, settings)
    if limit is not None:
        targets = targets[:: max(1, len(targets) // limit)][:limit]
    size = settings.chunk_points
    # Chunk by the sorted target list, so chunk k always holds the same points.
    out = run.store / ("audit_pilot" if limit is not None else "audit")
    jobs = [
        AuditJob(out / f"chunk_{k:04d}.parquet", targets[i : i + size])
        for k, i in enumerate(range(0, len(targets), size))
    ]
    context = _context(run)
    results = []
    with ProcessPoolExecutor(max_workers=run.labels.workers) as pool:
        for result in pool.map(audit_job, jobs, [context] * len(jobs), [settings] * len(jobs)):
            results.append(result)
            _append_log(run.store, {"event": "audit_chunk", **result})
    report = {
        "targets": len(targets),
        "chunks": len(jobs),
        "skipped": sum(r["skipped"] for r in results),
        "cpu_seconds": sum(r["seconds"] for r in results),
        "wall_seconds": time.perf_counter() - started,
    }
    _append_log(run.store, {"event": "audit", **report})
    return report


def _count_statuses(frame: pl.DataFrame) -> dict[str, dict[str, int]]:
    return {
        name: {s: int((frame[f"{name}_status"] == s).sum()) for s in STATUS_NAMES}
        for name in OUTPUTS
    }


def read_grid_labels(store: Path, grid: str) -> pl.DataFrame:
    files = sorted((store / "labels" / grid).glob("chunk_*.parquet"))
    if not files:
        raise ValueError(f"no label chunks for {grid}")
    return pl.concat([pl.read_parquet(f) for f in files])


def reconcile(run: LabelRun) -> dict[str, Any]:
    """Every requested key appears exactly once, unchanged, with exactly one status per output."""
    report: dict[str, Any] = {}
    masks = slice_masks()
    current = expected_engine_hash(audit_context(run))
    for name in ALL_GRIDS:
        grid = load_grid(run.target.store, run.target.manifest, name)
        labels = read_grid_labels(run.store, name)
        expected = int(np.prod(grid.points.shape[:3]))
        frozen = grid.points.reshape(-1, len(PHYSICAL_FIELDS))
        ids = labels["point_id"]
        coordinates_equal = bool(np.array_equal(labels.select(*PHYSICAL_FIELDS).to_numpy(), frozen))
        expected_ids = grid.queries()["point_id"]
        identity = bool(ids.equals(expected_ids)) and labels["suite_hash"].n_unique() == 1
        counts = _count_statuses(labels)
        per_slice = {
            slice_name: _count_statuses(labels.filter(mask))
            | {"requested": labels.filter(mask).height}
            for slice_name, mask in masks.items()
        }
        reconciled = all(sum(c.values()) == expected for c in counts.values())
        report[name] = {
            "expected": expected,
            "rows": labels.height,
            "unique_ids": int(ids.n_unique()),
            "ids_equal_frozen_order": identity,
            "coordinates_equal_frozen": coordinates_equal,
            "statuses": counts,
            "reconciled": reconciled
            and identity
            and coordinates_equal
            and labels.height == expected
            and labels["engine_hash"].unique().to_list() == [current],
            "engine_is_current": labels["engine_hash"].unique().to_list() == [current],
            "slices": per_slice,
            "engine_hashes": sorted(labels["engine_hash"].unique().to_list()),
            "suite_hash": labels["suite_hash"][0],
        }
    return report


NEAR_MONEY = 0.2


def _richardson(audit: pl.DataFrame, policy: LabelPolicy) -> dict[str, Any]:
    """Does a second-order extrapolation of the PDE space change land on the Fourier value?

    Final and previous space levels differ by `pde_space` (final − previous) and the mesh halves,
    so for second-order convergence the extrapolated PDE is final + space/3. Its distance to the
    Fourier value is agreement + space/3 (agreement is final − Fourier).
    """
    result: dict[str, Any] = {}
    for o, name in enumerate(OUTPUTS):
        tolerance = policy.pde_tolerances[o]
        change = audit[f"pde_space_{name}"].to_numpy()
        agreement = audit[f"pde_agreement_{name}"].to_numpy()
        worst = np.max(
            np.abs(
                np.stack(
                    [audit[f"pde_{axis}_{name}"].to_numpy() for axis in ("space", "time", "domain")]
                    + [agreement]
                )
            ),
            axis=0,
        )
        extrapolated = np.abs(agreement + change / 3)
        exceeded = worst > tolerance
        usable = np.isfinite(extrapolated) & (np.abs(agreement) > 0)
        ratio = np.abs(change[usable & exceeded] / agreement[usable & exceeded])
        result[name] = {
            "pde_budget_exceeded": int(exceeded.sum()),
            "extrapolated_within_budget": int((exceeded & (extrapolated <= tolerance)).sum()),
            "median_space_over_agreement": float(np.median(ratio)) if len(ratio) else None,
            "audited": int(np.isfinite(extrapolated).sum()),
            "final_pde_within_budget": int((worst <= tolerance).sum()),
            "extrapolated_all_within_budget": int((extrapolated <= tolerance).sum()),
        }
    return result


def audit_summary(run: LabelRun) -> dict[str, Any]:
    audit = load_audit(run.store)
    if audit is None:
        return {}
    floors = run.labels.floors
    summary: dict[str, Any] = {
        "points": audit.height,
        "targets_per_stratum_requested": run.labels.audit.counts,
        "near_money_abs_x": NEAR_MONEY,
        "richardson": _richardson(audit, run.labels),
        "strata": {},
    }
    for stratum in STRATA:
        in_stratum = audit.filter(pl.col("strata").str.split("|").list.contains(stratum))
        regions = {
            "all": in_stratum,
            "near": in_stratum.filter(pl.col("x").abs() <= NEAR_MONEY),
            "far": in_stratum.filter(pl.col("x").abs() > NEAR_MONEY),
        }
        entry: dict[str, Any] = {}
        for region, subset in regions.items():
            outputs: dict[str, Any] = {}
            for o, name in enumerate(OUTPUTS):
                worst = max(
                    (
                        subset.select(pl.col(f"pde_{axis}_{name}").abs().max()).item() or 0.0
                        for axis in ("space", "time", "domain", "agreement")
                    ),
                    default=0.0,
                )
                accepted = subset.filter(pl.col(f"audit_status_{name}") == "accepted")
                bulk_ok = subset[f"bulk_status_{name}"] == "accepted"
                audit_ok = subset[f"audit_status_{name}"] == "accepted"
                outputs[name] = {
                    "audit": {
                        s: int((subset[f"audit_status_{name}"] == s).sum()) for s in STATUS_NAMES
                    },
                    "bulk": {
                        s: int((subset[f"bulk_status_{name}"] == s).sum()) for s in STATUS_NAMES
                    },
                    "bulk_accepted_but_audit_not": int((bulk_ok & ~audit_ok).sum()),
                    "audit_accepted_but_bulk_not": int((~bulk_ok & audit_ok).sum()),
                    "max_pde_discrepancy": worst,
                    "max_audit_floor": accepted[f"audit_floor_{name}"].max()
                    if accepted.height
                    else None,
                    "floors_above_p02_floor": int(
                        (accepted[f"audit_floor_{name}"] > floors[o]).sum()
                    ),
                    "p02_floor": floors[o],
                }
            entry[region] = {"points": subset.height, "outputs": outputs}
        summary["strata"][stratum] = entry
    return summary


def manifest_files(store: Path, rows: bool = True) -> list[dict[str, Any]]:
    """Hash every immutable output file. The run log is operational and excluded."""
    entries = []
    for path in sorted(store.rglob("*.parquet")):
        relative = path.relative_to(store)
        if relative.parts[0] in ("pilot", "audit_pilot", "replay"):
            continue
        entries.append(
            {
                "path": relative.as_posix(),
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
                # A tampered file must fail the hash comparison, not crash the row count.
                **(
                    {"rows": pl.scan_parquet(path).select(pl.len()).collect().item()}
                    if rows
                    else {}
                ),
            }
        )
    return entries


def write_manifest(run: LabelRun, summary_path: Path) -> dict[str, Any]:
    files = manifest_files(run.store)
    reconciliation = reconcile(run)
    log_path = run.store / RUN_LOG
    log = [
        json.loads(line)
        for line in (log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else [])
        if line
    ]
    chunk_seconds = sum(e.get("seconds", 0.0) for e in log if e["event"] == "chunk")
    summary = {
        "task": "A02",
        "policy": run.labels.model_dump(include=set(LabelPolicy.model_fields)),
        "audit_settings": run.labels.audit.model_dump(),
        "engine": expected_engine_hash(audit_context(run)),
        "files": files,
        "manifest_sha256": digest(files),
        "reconciliation": reconciliation,
        "audit": audit_summary(run),
        "timings": {
            "bulk_chunk_cpu_seconds": chunk_seconds,
            "events": [e for e in log if e["event"] in ("pilot", "bulk", "audit")],
        },
    }
    (run.store / "manifest.json").write_text(
        json.dumps({"files": files, "manifest_sha256": summary["manifest_sha256"]}, indent=1),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(summary, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return {
        "files": len(files),
        "manifest_sha256": summary["manifest_sha256"],
        "reconciled": {k: v["reconciled"] for k, v in reconciliation.items()},
    }


def verify_labels(run: LabelRun, recompute: tuple[str, int] | None = None) -> dict[str, Any]:
    """Re-hash every file against the stored manifest, optionally replaying one chunk."""
    stored = json.loads(public_path(run.store / "manifest.json").read_text(encoding="utf-8"))
    current = manifest_files(run.store, rows=False)
    expected = [{k: v for k, v in e.items() if k != "rows"} for e in stored["files"]]
    report: dict[str, Any] = {
        "files": len(current),
        "hashes_match": current == expected,
        "stored_manifest_sha256": stored["manifest_sha256"],
    }
    if recompute is not None:
        grid, index = recompute
        jobs = {j.path.name: j for j in plan_jobs(run, run.store / "labels", [grid])}
        job = jobs[f"chunk_{index:04d}.parquet"]
        replay = Job(job.grid, job.start, job.stop, run.store / "replay" / job.path.name)
        replay.path.unlink(missing_ok=True)
        label_job(replay, audit_context(run))
        report["replayed_chunk"] = f"{grid}/chunk_{index:04d}"
        report["replay_sha256"] = file_sha256(replay.path)
        report["stored_sha256"] = file_sha256(job.path)
        report["replay_matches"] = report["replay_sha256"] == report["stored_sha256"]
        replay.path.unlink()
    return report
