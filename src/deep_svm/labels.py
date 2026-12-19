"""Bulk reference labels: P02 checks without the PDE, plus the status rule (A02).

The status rule here is derived only from the documented P02 evidence
(docs/findings/convergence_2026-12-18.md) and Q-02. It is a per-row test, never a fit:

* An output is `accepted` only if every cheap P02 check passes at its frozen budget, the value
  shape is valid, no P02-unresolved regime gate applies, and any PDE audit of the row agrees.
  Its floor is the P02 ordinary provisional floor (the largest empirical floor over the four
  ordinary confirmation cases). Q-02 accepts those floors until they are revisited before Phase D.
* A failed budget or a regime gate leaves the finite raw estimate `unresolved` with a null floor.
* Nonfinite or crashed engines are `failed` with a typed null and a reason.
* Expiry-strike Delta and KΓ are `undefined`.

The PDE is the expensive P02 evidence. Q-02 decouples it from bulk labeling, so the PDE runs only
on the stratified audit (`audit.py`). The bulk rule repeats every other P02 comparison.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from deep_svm.batch import fourier_batch, quantlib_evidence
from deep_svm.reference import FourierSettings, engine_manifest
from deep_svm.schema import OUTPUTS, PHYSICAL_FIELDS, conform_results, digest

_COL = {name: i for i, name in enumerate(PHYSICAL_FIELDS)}
STATUS_NAMES = ("accepted", "unresolved", "undefined", "failed")
ACCEPTED, UNRESOLVED, UNDEFINED, FAILED = range(4)
EVIDENCE_COLUMNS = tuple(
    f"{prefix}_{name}"
    for prefix in ("check_ratio", "quantlib_diff", "cheap_checks_pass")
    for name in OUTPUTS
)


class LabelPolicy(BaseModel):
    """Frozen P02 budgets and floors. Nothing here is tuned on the validation split."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    coarse_cutoff: int = Field(gt=0)
    coarse_nodes: int = Field(gt=0)
    coarse_order: int = Field(ge=1, le=192)
    bump_fractions: tuple[float, float]
    price_tolerance: float = Field(gt=0)
    controls_tolerance: float = Field(gt=0)
    greek_tolerances: tuple[float, float]
    pde_tolerances: tuple[float, float, float]
    floors: tuple[float, float, float]
    short_tau: float = Field(gt=0)

    @property
    def tolerances(self) -> tuple[float, float, float]:
        return (self.price_tolerance, *self.greek_tolerances)


@dataclass(frozen=True)
class LabelArrays:
    """Per-row outputs. NaN marks a typed null; statuses use the module's integer codes."""

    values: NDArray[np.float64]
    status: NDArray[np.int8]
    floors: NDArray[np.float64]
    reasons: list[str | None]
    ratio: NDArray[np.float64]
    quantlib_diff: NDArray[np.float64]
    # Evidence for the PDE audit: the largest |signed| over the cheap checks and whether they
    # all passed before any regime gate or audit demotion.
    observed: NDArray[np.float64]
    ungated_pass: NDArray[np.bool_]


def _check(
    name: str, signed: NDArray[np.float64], tolerance: float
) -> tuple[str, NDArray[np.float64], float]:
    return name, signed, tolerance


def _bump_values(
    low: NDArray[np.float64], base: NDArray[np.float64], high: NDArray[np.float64], h: Any, k: Any
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Centered physical-spot Delta and KΓ, the P02 formulas. Prices are physical, not u."""
    return (high - low) / (2 * h), k * (high - 2 * base + low) / h**2


def _bump_prices(points: NDArray[np.float64], fractions: Sequence[float]) -> NDArray[np.float64]:
    """Log-spots S∓h/K per fraction, ordered (low₁, high₁, low₂, high₂, ...)."""
    strike, x = points[:, _COL["strike"]], points[:, _COL["x"]]
    spot = strike * np.exp(x)
    columns = []
    for fraction in fractions:
        h = fraction * spot
        columns += [np.log((spot - h) / strike), np.log((spot + h) / strike)]
    return np.stack(columns, axis=1)


def label_arrays(
    points: NDArray[np.float64],
    fourier: FourierSettings,
    order: int,
    policy: LabelPolicy,
    overrides: Mapping[int, Mapping[str, str]] | None = None,
    floor_raises: Mapping[int, Mapping[str, float]] | None = None,
) -> LabelArrays:
    """Evaluate every non-PDE P02 comparison and apply the status rule to each row.

    ``overrides`` maps a row index to ``{output: reason}`` for rows whose PDE audit failed. An
    accepted output with an override is demoted to `unresolved`. The audit never promotes.
    ``floor_raises`` maps a row index to ``{output: floor}`` from a passed audit. Following the P02
    rule (the floor is the largest observed discrepancy) an audited row never reports a floor
    below the provisional one, so the larger of the two is kept.
    """
    n = len(points)
    tau, sigma, x = (points[:, _COL[name]] for name in ("tau", "sigma", "x"))
    r, strike = (points[:, _COL[name]] for name in ("r", "strike"))
    kappa, theta = points[:, _COL["kappa"]], points[:, _COL["theta"]]
    expiry = tau == 0
    deterministic_limit = (~expiry) & (sigma == 0)
    live = (~expiry) & (sigma > 0)

    bump_spots = _bump_prices(points, policy.bump_fractions)
    base, bumped = fourier_batch(points, fourier, bump_spots)
    coarse_cutoff, _ = fourier_batch(
        points, FourierSettings(cutoff=policy.coarse_cutoff, nodes=fourier.nodes)
    )
    coarse_nodes, _ = fourier_batch(
        points, FourierSettings(cutoff=fourier.cutoff, nodes=policy.coarse_nodes)
    )

    ql_failure: list[str | None] = [None] * n
    ql = np.full((n, 3), np.nan)  # fine, coarse order, put (normalized)
    ql_bumps = np.full((n, 2, 3), np.nan)  # per fraction: low, high, h (physical)
    for i in np.flatnonzero(live):
        try:
            evidence = quantlib_evidence(
                points[i], (policy.coarse_order, order), policy.bump_fractions
            )
        except (ArithmeticError, RuntimeError) as exc:
            # QuantLib surfaces numerical failures as RuntimeError. Keep the row and its reason.
            ql_failure[i] = f"QuantLib failed: {exc}"
            continue
        ql[i] = (evidence.base, evidence.coarse, evidence.put)
        ql_bumps[i] = evidence.bumps

    k = strike
    y = np.exp(x)
    base_price = k * base[:, 0]
    f_bump_prices = k[:, None] * bumped
    f_delta = np.empty((n, 2))
    f_gamma = np.empty((n, 2))
    q_delta = np.empty((n, 2))
    q_gamma = np.empty((n, 2))
    for j in range(2):
        low, high = f_bump_prices[:, 2 * j], f_bump_prices[:, 2 * j + 1]
        h = policy.bump_fractions[j] * strike * y
        f_delta[:, j], f_gamma[:, j] = _bump_values(low, base_price, high, h, k)
        q_delta[:, j], q_gamma[:, j] = _bump_values(
            ql_bumps[:, j, 0],
            ql[:, 0] * strike,
            ql_bumps[:, j, 1],
            ql_bumps[:, j, 2],
            k,
        )

    parity = base[:, 0] - ql[:, 2] - (y - np.exp(-r * tau))
    tol_u, tol_d, tol_g = policy.tolerances
    controls = policy.controls_tolerance
    checks: dict[str, list[tuple[str, NDArray[np.float64], float]]] = {
        "u": [
            _check("fourier-cutoff", coarse_cutoff[:, 0] - base[:, 0], tol_u),
            _check("fourier-nodes", coarse_nodes[:, 0] - base[:, 0], tol_u),
            _check("independent-price", ql[:, 0] - base[:, 0], tol_u),
            _check("quantlib-order", ql[:, 0] - ql[:, 1], tol_u),
            _check("independent-put-parity", parity, controls),
        ]
    }
    for index, (name, tolerance, bump_f, bump_q) in enumerate(
        (("delta", tol_d, f_delta, q_delta), ("k_gamma", tol_g, f_gamma, q_gamma)), start=1
    ):
        checks[name] = [
            _check("fourier-cutoff", coarse_cutoff[:, index] - base[:, index], tolerance),
            _check("fourier-nodes", coarse_nodes[:, index] - base[:, index], tolerance),
            _check("fourier-bump-refinement", bump_f[:, 1] - bump_f[:, 0], tolerance),
            _check("fourier-bump-agreement", bump_f[:, 1] - base[:, index], tolerance),
            _check("quantlib-bump-refinement", bump_q[:, 1] - bump_q[:, 0], tolerance),
            _check("quantlib-bump-agreement", bump_q[:, 1] - base[:, index], tolerance),
        ]

    lower = np.maximum(y - np.exp(-r * tau), 0.0)
    shape_slack = controls
    shape_ok = (
        (base[:, 0] >= lower - shape_slack)
        & (base[:, 0] <= y + shape_slack)
        & (base[:, 1] >= -shape_slack)
        & (base[:, 1] <= 1 + shape_slack)
        & (base[:, 2] >= -shape_slack)
    )
    feller_fail = ~(2 * kappa * theta > sigma**2)
    short = live & (tau <= policy.short_tau)

    status = np.full((n, 3), UNRESOLVED, dtype=np.int8)
    floors = np.full((n, 3), np.nan)
    ratio = np.full((n, 3), np.nan)
    reasons: list[list[str]] = [[] for _ in range(n)]
    values = base.copy()
    observed = np.full((n, 3), np.nan)
    ungated_pass = np.zeros((n, 3), dtype=bool)

    for o, name in enumerate(OUTPUTS):
        worst = np.zeros(n)
        failing: list[list[str]] = [[] for _ in range(n)]
        incomputable = np.zeros(n, dtype=bool)
        for check_name, signed, tolerance in checks[name]:
            incomputable |= ~np.isfinite(signed)
            magnitude = np.abs(np.where(np.isfinite(signed), signed, 0.0))
            worst = np.maximum(worst, magnitude / tolerance)
            for i in np.flatnonzero(magnitude > tolerance):
                failing[i].append(f"{check_name} |d|={magnitude[i]:.3e} > {tolerance:.1e}")
        ratio[:, o] = np.where(incomputable, np.nan, worst)
        passed = ~incomputable & (worst <= 1.0) & shape_ok
        ungated_pass[:, o] = passed
        observed[:, o] = np.where(
            incomputable,
            np.nan,
            np.max(
                [np.abs(np.where(np.isfinite(sg), sg, 0.0)) for _, sg, _ in checks[name]], axis=0
            ),
        )
        status[:, o] = np.where(passed, ACCEPTED, UNRESOLVED)
        status[incomputable & live, o] = FAILED
        for i in np.flatnonzero(live & ~passed):
            if incomputable[i]:
                reasons[i].append(f"{name}: {ql_failure[i] or 'nonfinite engine estimate'}")
            elif failing[i]:
                reasons[i].append(f"{name}: " + "; ".join(failing[i]))
            else:
                reasons[i].append(f"{name}: value shape violates price, Delta or KΓ bounds")
        gate = live & (feller_fail | (short if name != "u" else False))
        for i in np.flatnonzero(gate & (status[:, o] == ACCEPTED)):
            regime = "fails strict Feller" if feller_fail[i] else f"tau <= {policy.short_tau}"
            reasons[i].append(
                f"{name}: P02 left this regime unresolved ({regime}); no audit evidence promotes it"
            )
        status[gate & (status[:, o] == ACCEPTED), o] = UNRESOLVED
        for i, per_output in (overrides or {}).items():
            if name in per_output and status[i, o] == ACCEPTED:
                status[i, o] = UNRESOLVED
                reasons[i].append(f"{name}: {per_output[name]}")

    floors[status == ACCEPTED] = np.broadcast_to(np.asarray(policy.floors), (n, 3))[
        status == ACCEPTED
    ]

    for i, per_output in (floor_raises or {}).items():
        for name, value in per_output.items():
            o = OUTPUTS.index(name)
            if status[i, o] == ACCEPTED:
                floors[i, o] = max(floors[i, o], value)

    # Exact payoff rows. The kink strike has undefined derivatives and defined price.
    status[expiry] = ACCEPTED
    floors[expiry] = 0.0
    ratio[expiry] = 0.0
    kink = expiry & (x == 0)
    status[kink, 1:] = UNDEFINED
    floors[kink, 1:] = np.nan
    for i in np.flatnonzero(kink):
        reasons[i] = ["expiry strike derivatives undefined"]
    for i in np.flatnonzero(expiry & ~kink):
        reasons[i] = []
    for i in np.flatnonzero(deterministic_limit):
        status[i] = FAILED
        reasons[i] = ["sigma=0 is outside the Phase A bulk labeler; no Heston grid uses it"]

    # Typed nulls: failed and undefined rows carry no value; unresolved rows keep theirs.
    null = (status == FAILED) | (status == UNDEFINED)
    values = np.where(null, np.nan, values)
    differences = np.stack(
        (ql[:, 0] - base[:, 0], q_delta[:, 1] - base[:, 1], q_gamma[:, 1] - base[:, 2]), axis=1
    )
    final_reasons = [
        "; ".join(parts) if parts and (status[i] != ACCEPTED).any() else None
        for i, parts in enumerate(reasons)
    ]
    return LabelArrays(
        values, status, floors, final_reasons, ratio, differences, observed, ungated_pass
    )


def label_engine(fourier: FourierSettings, order: int, policy: LabelPolicy) -> dict[str, Any]:
    """Engine identity for the result key. It binds code, budgets and dependency versions."""
    sources = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("batch.py", "labels.py")
    }
    return {
        **engine_manifest(fourier, order),
        "label_rule": "A02 bulk P02 checks without PDE",
        # Only the rule bears on results; run settings such as workers or paths must not.
        "policy": policy.model_dump(include=set(LabelPolicy.model_fields)),
        "sources": sources,
    }


def label_frame(
    queries: pl.DataFrame,
    fourier: FourierSettings,
    order: int,
    policy: LabelPolicy,
    overrides: Mapping[str, Mapping[str, str]] | None = None,
    floor_raises: Mapping[str, Mapping[str, float]] | None = None,
) -> pl.DataFrame:
    """Label a query frame and return RESULT_SCHEMA columns plus the evidence columns."""
    points = queries.select(*PHYSICAL_FIELDS).to_numpy().astype(np.float64)
    ids = queries["point_id"].to_list()
    position = {point_id: i for i, point_id in enumerate(ids)}

    def by_row(mapping: Mapping[str, Mapping[str, Any]] | None) -> dict[int, Any] | None:
        return {position[k]: v for k, v in (mapping or {}).items() if k in position} or None

    arrays = label_arrays(points, fourier, order, policy, by_row(overrides), by_row(floor_raises))
    engine_hash = digest(label_engine(fourier, order, policy))
    positive = queries["tau"].to_numpy() > 0
    records: dict[str, Any] = {
        name: queries[name]
        for name in ("suite_hash", "point_id", "split", "case_id", *PHYSICAL_FIELDS)
    }
    records["engine_hash"] = pl.Series([engine_hash] * queries.height)
    records["provenance"] = pl.Series(np.where(positive, "fourier+quantlib", "payoff"))
    for o, name in enumerate(OUTPUTS):
        records[name] = pl.Series(name, arrays.values[:, o], dtype=pl.Float64).fill_nan(None)
        records[f"{name}_status"] = pl.Series(
            [STATUS_NAMES[code] for code in arrays.status[:, o]], dtype=pl.String
        )
        records[f"{name}_floor"] = pl.Series(
            f"{name}_floor", arrays.floors[:, o], dtype=pl.Float64
        ).fill_nan(None)
    records["reason"] = pl.Series("reason", arrays.reasons, dtype=pl.String)
    result = conform_results(pl.DataFrame(records))
    extras = {
        f"check_ratio_{name}": pl.Series(arrays.ratio[:, o], dtype=pl.Float64).fill_nan(None)
        for o, name in enumerate(OUTPUTS)
    } | {
        f"quantlib_diff_{name}": pl.Series(arrays.quantlib_diff[:, o], dtype=pl.Float64).fill_nan(
            None
        )
        for o, name in enumerate(OUTPUTS)
    }
    positive_time = queries["tau"].to_numpy() > 0
    extras |= {
        f"cheap_checks_pass_{name}": pl.Series(arrays.ungated_pass[:, o] & positive_time)
        for o, name in enumerate(OUTPUTS)
    }
    return result.with_columns(**extras)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_atomic(frame: pl.DataFrame, path: Path) -> str:
    """Write one chunk so a crash leaves either no file or a complete one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + f".partial-{os.getpid()}")
    frame.write_parquet(partial, compression="zstd", statistics=False)
    digest_ = file_sha256(partial)
    partial.replace(path)
    return digest_
