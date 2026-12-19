"""Stratified PDE audit of the bulk label rule (A02, Q-02).

Q-02 decouples the fast bulk Fourier + QuantLib labels from PDE spot checks. The audit selects a
deterministic, input-only sample (never a function of label outputs) from declared strata and
re-runs the *complete* P02 comparison set for each sampled point, PDE included. Its per-output
verdict follows the P02 rule exactly: accepted only if every comparison passes its budget, with
the floor equal to the largest observed discrepancy.

An audit can only demote a bulk label. It never promotes a regime that P02 left unresolved:
that would be a research decision (see QUESTIONS.md).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from deep_svm.adi import solve
from deep_svm.frozen import FrozenGrid
from deep_svm.labels import STATUS_NAMES, LabelPolicy, label_arrays
from deep_svm.reference import FourierSettings, Point
from deep_svm.schema import OUTPUTS, PHYSICAL_FIELDS

_COL = {name: i for i, name in enumerate(PHYSICAL_FIELDS)}
STRATA = (
    "ordinary",
    "atm",
    "wings",
    "short_maturity",
    "low_variance",
    "high_variance",
    "dense_atm",
    "feller_failing",
)


class AuditSettings(BaseModel):
    """Selection seed, per-stratum sizes and the final two levels of each P02 PDE sweep."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    counts: dict[str, int]
    space: tuple[tuple[float, float], tuple[float, float]]
    steps: tuple[int, int]
    domain: tuple[tuple[float, float], tuple[float, float]]
    chunk_points: int = Field(gt=0)
    # The previous domain level bounds the audit. Queries must lie strictly inside it.
    max_abs_x: float = Field(gt=0)


@dataclass(frozen=True)
class Target:
    grid: str
    index: int
    point_id: str
    strata: tuple[str, ...]


def _pools(
    points: NDArray[np.float64], grid: str, max_abs_x: float
) -> dict[str, NDArray[np.bool_]]:
    x, nu, tau = (points[:, _COL[n]] for n in ("x", "nu", "tau"))
    kappa, theta, sigma = (points[:, _COL[n]] for n in ("kappa", "theta", "sigma"))
    eligible = (tau > 0) & (np.abs(x) < max_abs_x)
    feller_fail = ~(2 * kappa * theta > sigma**2)
    if grid == "dense_strike":
        return {"dense_atm": eligible & (np.abs(x) <= 0.05)}
    if grid != "headline":
        return {"feller_failing": eligible & feller_fail}
    return {
        # The P02 ordinary windows (evaluation.yaml reference_windows), all input-only.
        "ordinary": eligible
        & (nu >= 0.05)
        & (nu <= 0.14)
        & (tau >= 0.20)
        & (tau <= 0.65)
        & (np.abs(x) <= 0.25),
        "atm": eligible & (np.abs(x) <= 0.05),
        "wings": eligible & (np.abs(x) > 0.05),
        "short_maturity": eligible & (tau <= 0.05),
        "low_variance": eligible & (nu <= 0.04),
        "high_variance": eligible & (nu >= 0.30),
    }


def select_targets(grids: Mapping[str, FrozenGrid], settings: AuditSettings) -> list[Target]:
    """Deterministic stratified sample. A point drawn by two strata is audited once."""
    rng = np.random.default_rng(settings.seed)
    candidates: dict[str, list[tuple[str, int]]] = {stratum: [] for stratum in STRATA}
    for name, grid in grids.items():
        for stratum, pool in _pools(
            grid.points.reshape(-1, 9), _kind(name), settings.max_abs_x
        ).items():
            candidates[stratum] += [(name, int(i)) for i in np.flatnonzero(pool)]
    chosen: dict[tuple[str, int], set[str]] = {}
    for stratum in STRATA:
        pool_ = candidates[stratum]
        count = min(settings.counts[stratum], len(pool_))
        for position in sorted(rng.choice(len(pool_), size=count, replace=False)):
            chosen.setdefault(pool_[int(position)], set()).add(stratum)
    targets = []
    for (name, index), strata in sorted(chosen.items()):
        grid = grids[name]
        shape = grid.points.shape[:3]
        vector, rest = divmod(index, shape[1] * shape[2])
        state, strike_index = divmod(rest, shape[2])
        targets.append(
            Target(
                name,
                index,
                grid.point_id(vector, state, strike_index),
                tuple(s for s in STRATA if s in strata),
            )
        )
    return targets


def _kind(name: str) -> str:
    return name if name in ("headline", "dense_strike") else "diagnostic"


def audit_rows(
    points: NDArray[np.float64],
    fourier: FourierSettings,
    order: int,
    policy: LabelPolicy,
    settings: AuditSettings,
    point_ids: list[str],
) -> pl.DataFrame:
    """Full P02 comparison set per point: bulk checks, then the last two PDE levels per axis."""
    bulk = label_arrays(points, fourier, order, policy)
    rows = []
    for i, raw in enumerate(points):
        p = Point(
            point_id=point_ids[i],
            case_id="audit",
            **dict(zip(PHYSICAL_FIELDS, map(float, raw), strict=True)),
        )
        final = (list(settings.space[1]), settings.steps[1], list(settings.domain[1]))
        variants = {
            "space": (list(settings.space[0]), settings.steps[1], list(settings.domain[1])),
            "time": (list(settings.space[1]), settings.steps[0], list(settings.domain[1])),
            "domain": (list(settings.space[1]), settings.steps[1], list(settings.domain[0])),
        }
        failure = None
        pde_final = np.full(3, np.nan)
        changes = {axis: np.full(3, np.nan) for axis in variants}
        try:
            pde_final = np.array(solve(p, *final))
            for axis, level in variants.items():
                changes[axis] = pde_final - np.array(solve(p, *level))
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            failure = f"PDE failed: {type(exc).__name__}: {exc}"
        agreement = pde_final - bulk.values[i]
        record: dict[str, object] = {"point_id": point_ids[i], "pde_failure": failure}
        for o, name in enumerate(OUTPUTS):
            tolerance = policy.pde_tolerances[o]
            signed = [changes[a][o] for a in variants] + [agreement[o]]
            computable = bool(np.all(np.isfinite(signed))) and bool(
                np.isfinite(bulk.observed[i, o])
            )
            worst = max((abs(s) for s in signed), default=math.nan)
            passed = computable and worst <= tolerance and bool(bulk.ungated_pass[i, o])
            status = 3 if not computable else 0 if passed else 1
            record[f"pde_space_{name}"] = float(changes["space"][o])
            record[f"pde_time_{name}"] = float(changes["time"][o])
            record[f"pde_domain_{name}"] = float(changes["domain"][o])
            record[f"pde_agreement_{name}"] = float(agreement[o])
            record[f"bulk_observed_{name}"] = float(bulk.observed[i, o])
            record[f"audit_status_{name}"] = STATUS_NAMES[status]
            record[f"audit_floor_{name}"] = (
                max(worst, float(bulk.observed[i, o])) if passed else None
            )
            record[f"bulk_status_{name}"] = STATUS_NAMES[int(bulk.status[i, o])]
        rows.append(record)
    return pl.DataFrame(rows, infer_schema_length=None)
