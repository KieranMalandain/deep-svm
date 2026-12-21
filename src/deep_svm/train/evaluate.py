"""Evaluate a checkpointed model: validation scorecard and the A1 unit-Delta-jump check.

``predict`` turns canonical query rows into (u, Delta, K*Gamma) with the SAME ``pde.greeks``
the tests use, so a metric can never come from a differently-differentiated model.
``score_validation`` joins those predictions to the A02 labels through ``scorecard`` and keeps
the two validation grids in SEPARATE calls (the scorecard refuses to mix them). Only rows whose
reference output is ``accepted`` are scored; the requested/eligible counts are reported with
every slice so an empty or small slice is visible, never silently dropped.

Pointwise autodiff at x = 0 exactly takes the payoff derivative from the zero branch
(``model.payoff``, ``torch.where(x > 0, ...)``), so it returns the model's LEFT limit of Delta,
S(0), and omits the +1 jump. The label at x = 0 is the true smooth Heston Delta, so that value
carries an error of about 1/2 at every x = 0 row whatever the weights (Q-A03).

Q-A03 convention (Kieran, 2026-12-20, implemented in A06): model Delta at x = 0 is scored as
the midpoint of its own one-sided limits, (Delta(0-) + Delta(0+)) / 2, which for Eq. 10 is
S(0) + 1/2. ``delta_one_sided_limits`` obtains both limits from the model's pieces (its smooth
correction plus each side's own payoff branch), NOT from the pointwise value and NOT from a
hard-coded 1/2, so the convention does not depend on the tie-break in ``payoff``. KGamma and
price at x = 0 are unchanged: KGamma is continuous there (both payoff branches give
exp(-2x)(u_xx - u_x) = 0), so the midpoint of its limits IS its pointwise value.
``predict(..., x0_delta="pointwise")`` keeps the pre-A06 value for diagnostics.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import torch

from deep_svm.config import LabelRun, TrainConfig
from deep_svm.frozen import load_validation
from deep_svm.labeling import read_grid_labels
from deep_svm.model import (
    BRANCH_HIGH,
    BRANCH_LOW,
    TRUNK_HIGH,
    TRUNK_LOW,
    DeepONet,
)
from deep_svm.pde import derivatives, greeks
from deep_svm.schema import OUTPUTS
from deep_svm.scorecard import EXCLUDE_X0_SUFFIX, scorecard
from deep_svm.train.checkpoint import load_checkpoint

GRIDS = ("headline", "dense_strike")
_BRANCH = ("kappa", "theta", "sigma", "rho", "r")
_TRUNK = ("x", "nu", "tau")
JUMP_EPSILONS = tuple(10.0**-k for k in range(2, 8))
F64 = torch.float64


def model_from_checkpoint(path: Path, device: str = "cpu") -> tuple[DeepONet, dict[str, Any]]:
    """Rebuild the model a checkpoint was trained with. Returns it with the raw payload."""
    payload = load_checkpoint(path, device)
    cfg = TrainConfig.model_validate(payload["config"])
    model = DeepONet(cfg.model.network(), F64)
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload


def delta_one_sided_limits(
    model: DeepONet, branch: torch.Tensor, trunk: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(Delta(x-), Delta(x+)) at the trunk's x, from the model's own pieces (Q-A03).

    The model is payoff(x) + correction(branch, trunk) with a smooth correction. Each side's
    limit differentiates the correction plus THAT side's payoff branch: 0 for x < 0 and
    expm1(x) for x > 0. Neither side consults ``model.payoff`` or its ``>`` tie-break, so the
    limits are right whichever way the tie at x = 0 is broken. Away from x = 0 the two agree.
    """

    if not model.kinked:
        # Smooth bases (B04M): u is smooth at x = 0 for tau > 0, so the one-sided limits are
        # the pointwise value and the midpoint convention changes nothing.
        d = derivatives(model, branch, trunk, create_graph=False)
        delta = torch.exp(-trunk[..., 0]) * d.u_x
        return delta, delta

    def side(payoff: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        def u_fn(b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return payoff(t[..., 0]) + model.correction(b, t)

        d = derivatives(u_fn, branch, trunk, create_graph=False)
        return torch.exp(-trunk[..., 0]) * d.u_x

    return side(torch.zeros_like), side(torch.expm1)


def predict(
    model: DeepONet,
    queries: pl.DataFrame,
    chunk_size: int,
    *,
    x0_delta: Literal["midpoint", "pointwise"] = "midpoint",
) -> pl.DataFrame:
    """Append model u, Delta and K*Gamma to canonical query rows.

    ``x0_delta="midpoint"`` (the Q-A03 convention, default) replaces Delta on rows with
    x = 0 and tau > 0 by (Delta(0-) + Delta(0+)) / 2 from ``delta_one_sided_limits``.
    ``"pointwise"`` leaves the raw autodiff value (the left limit). u and K*Gamma never change.
    """
    if x0_delta not in ("midpoint", "pointwise"):
        raise ValueError(f"x0_delta must be 'midpoint' or 'pointwise', got {x0_delta!r}")
    device = next(model.parameters()).device
    branch = torch.as_tensor(queries.select(_BRANCH).to_numpy(), dtype=F64, device=device)
    trunk = torch.as_tensor(queries.select(_TRUNK).to_numpy(), dtype=F64, device=device)
    columns: list[list[torch.Tensor]] = [[], [], []]
    for start in range(0, branch.shape[0], chunk_size):
        stop = start + chunk_size
        values = greeks(model, branch[start:stop], trunk[start:stop])
        for store, value in zip(columns, values, strict=True):
            store.append(value.detach().cpu())
    delta = torch.cat(columns[1])
    if x0_delta == "midpoint":
        kink = torch.nonzero((trunk[:, 0] == 0) & (trunk[:, 2] > 0)).flatten()
        for start in range(0, kink.numel(), chunk_size):
            rows = kink[start : start + chunk_size]
            left, right = delta_one_sided_limits(model, branch[rows], trunk[rows])
            delta[rows.cpu()] = ((left + right) / 2).detach().cpu()
    return queries.with_columns(
        pl.Series(name, values.numpy())
        for name, values in zip(
            OUTPUTS, (torch.cat(columns[0]), delta, torch.cat(columns[2])), strict=True
        )
    )


def _kink_split(queries: pl.DataFrame, errors: pl.DataFrame) -> dict[str, Any]:
    """Greek errors on x = 0 rows versus all other eligible rows (see module docstring)."""
    joined = errors.join(
        queries.select("suite_hash", "point_id", "x"), on=["suite_hash", "point_id"]
    )
    out: dict[str, Any] = {"x0_rows": int((joined["x"] == 0).sum())}
    for name in ("delta", "k_gamma"):
        col = pl.col(f"{name}_error").abs()
        for label, mask in (("x0", pl.col("x") == 0), ("other", pl.col("x") != 0)):
            sub = joined.filter(mask).select(col.alias("e")).drop_nulls()
            out[f"{name}_{label}"] = {
                "eligible": sub.height,
                "mean_abs": sub["e"].mean() if sub.height else None,
                "max_abs": sub["e"].max() if sub.height else None,
            }
    return out


def _delta_error_stats(predictions: pl.DataFrame, labels: pl.DataFrame) -> dict[str, Any]:
    """|Delta error| of ``predictions`` against accepted labels, for the rows given."""
    joined = predictions.select("suite_hash", "point_id", "delta").join(
        labels.select("suite_hash", "point_id", pl.col("delta").alias("ref"), "delta_status"),
        on=["suite_hash", "point_id"],
    )
    err = (
        joined.filter(pl.col("delta_status") == "accepted")
        .select((pl.col("delta") - pl.col("ref")).abs().alias("e"))["e"]
        .drop_nulls()
    )
    return {
        "eligible": len(err),
        "mean_abs": err.mean() if len(err) else None,
        "max_abs": err.max() if len(err) else None,
    }


def score_validation(
    model: DeepONet,
    run: LabelRun,
    grid: str,
    *,
    chunk_size: int,
    vectors: int | None = None,
) -> tuple[dict[str, Any], pl.DataFrame]:
    """Scorecard of ``model`` against the A02 labels for ONE validation grid.

    ``vectors`` restricts to the first n parameter vectors (smoke tests and timing only).
    Returns a compact JSON-able summary and the prediction frame.
    """
    if grid not in GRIDS:
        raise ValueError(f"unknown validation grid {grid!r}; choose from {GRIDS}")
    suite = load_validation(run.target.store, run.target.manifest)
    frozen = suite.headline if grid == "headline" else suite.dense_strike
    limit = frozen.points.shape[0] if vectors is None else min(vectors, frozen.points.shape[0])
    queries = frozen.queries(range(0, limit))
    labels = read_grid_labels(run.store, grid)
    if vectors is not None:
        labels = labels.join(
            queries.select("suite_hash", "point_id"), on=["suite_hash", "point_id"]
        )
    start = time.perf_counter()
    predictions = predict(model, queries, chunk_size)
    predict_s = time.perf_counter() - start
    start = time.perf_counter()
    card = scorecard(labels, predictions)
    score_s = time.perf_counter() - start
    wanted = (
        "slice", "output", "requested", "eligible", "scored", "failed", "unresolved",
        "undefined", "mae", "rmse", "p95", "max", "max_point_id",
    )  # fmt: skip
    x0 = queries.filter(pl.col("x") == 0)
    pointwise = predict(model, x0, chunk_size, x0_delta="pointwise")
    summary = {
        "grid": grid,
        "conventions": {
            "delta_at_x0": "midpoint of the model's one-sided limits (Q-A03, A06)",
            "slice_suffix": f"'{EXCLUDE_X0_SUFFIX}' (Delta only): the slice without its x = 0 rows",
        },
        "rows": queries.height,
        "vectors": limit,
        "suite_hash": frozen.suite_hash,
        "engine_hash": labels["engine_hash"][0],
        "slices": card.slices.select(wanted).to_dicts(),
        "shape": card.shape.to_dicts()[0],
        "kink_rows": {
            **_kink_split(queries, card.signed_errors),
            "delta_x0_pointwise_pre_a06": _delta_error_stats(pointwise, labels),
        },
        "seconds": {"predict": predict_s, "score": score_s},
    }
    return summary, predictions


# ------------------------------------------------------------------------- A1 unit-Delta jump


def jump_rows(seed: int, n: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """The A03 test's rows: uniform in the paper box (no Feller filter), tau in [0.05, 1].

    Draw order (trunk, then tau, then branch) is part of the definition: it reproduces the A03
    measurement table exactly on the A03 random weights (tested), so the trained-weight table is
    comparable to it row for row.
    """
    g = torch.Generator().manual_seed(100 + seed)

    def draw(low: tuple[float, ...], high: tuple[float, ...]) -> torch.Tensor:
        lo, hi = torch.tensor(low, dtype=F64), torch.tensor(high, dtype=F64)
        return lo + (hi - lo) * torch.rand(n, len(low), generator=g, dtype=F64)

    trunk = draw(TRUNK_LOW, TRUNK_HIGH)
    tau_min = 0.05
    trunk[:, 2] = tau_min + (1.0 - tau_min) * torch.rand(n, generator=g, dtype=F64)
    return draw(BRANCH_LOW, BRANCH_HIGH), trunk


def _at(trunk: torch.Tensor, x: float | torch.Tensor) -> torch.Tensor:
    t = trunk.clone()
    t[:, 0] = x
    return t


def unit_delta_jump(
    model: DeepONet,
    branch: torch.Tensor,
    trunk: torch.Tensor,
    epsilons: tuple[float, ...] = JUMP_EPSILONS,
) -> list[dict[str, float]]:
    """Plan A1: J(eps) = Delta(+eps) - Delta(-eps) must tend to 1 (exact unit jump of Eq. 10).

    Per eps: ``max_err`` = max over rows of |J - 1|; ``tolerance`` is the mean-value bound
    2 eps (1.05 max|S'| over 9 points in [-eps, eps]) + 1e-12 that ``tests/test_pde.py`` asserts,
    S being the smooth part of Delta; ``max_ratio`` = max over rows of err / tolerance (a value
    <= 1 passes); ``max_slope`` = max |S'| seen (0.03 for A03's random weights).

    For the smooth B04M bases the whole of u is smooth for tau > 0, so S is the full Delta and
    the expected jump is 0, not 1; ``max_err`` is then max |J| (how far from continuous).
    """
    kinked = model.kinked
    target = 1.0 if kinked else 0.0
    smooth_part = model.correction if kinked else model
    device = next(model.parameters()).device
    branch, trunk = branch.to(device), trunk.to(device)  # the rows are drawn on CPU (jump_rows)
    rows = []
    for eps in epsilons:
        jump = (
            greeks(model, branch, _at(trunk, eps))[1] - greeks(model, branch, _at(trunk, -eps))[1]
        )
        grid = torch.linspace(-eps, eps, 9, dtype=trunk.dtype, device=device)
        slopes = []
        for g in grid:
            t = _at(trunk, g)
            d = derivatives(smooth_part, branch, t, create_graph=False)
            slopes.append((torch.exp(-t[:, 0]) * (d.u_xx - d.u_x)).abs())
        slope = torch.stack(slopes).max(dim=0).values
        tolerance = 2 * eps * 1.05 * slope + 1e-12
        err = (jump - target).abs()
        rows.append(
            {
                "eps": eps,
                "max_err": float(err.max()),
                "max_tolerance": float(tolerance.max()),
                "max_ratio": float((err / tolerance).max()),
                "max_slope": float(slope.max()),
            }
        )
    return rows


def jump_table(model: DeepONet, seeds: tuple[int, ...] = (0, 1, 2, 3, 4)) -> dict[str, Any]:
    """The A03 table (rows = eps, columns = row-set seed) for one model."""
    by_seed = {s: unit_delta_jump(model, *jump_rows(s)) for s in seeds}
    return {
        "epsilons": list(JUMP_EPSILONS),
        "seeds": list(seeds),
        "max_err": {str(s): [r["max_err"] for r in rows] for s, rows in by_seed.items()},
        "max_ratio": {str(s): [r["max_ratio"] for r in rows] for s, rows in by_seed.items()},
        "max_slope": {str(s): max(r["max_slope"] for r in rows) for s, rows in by_seed.items()},
        "all_within_tolerance": all(
            r["max_ratio"] <= 1.0 for rows in by_seed.values() for r in rows
        ),
    }


def reference_curve(
    predictions: pl.DataFrame, run: LabelRun, grid: str, vector: int = 0, state: int = 0
) -> dict[str, np.ndarray]:
    """x, predicted u and accepted reference u for one (vector, state) pair: the smoke figure."""
    wanted = f"-v{vector:03d}-s{state:02d}-"
    rows = predictions.filter(pl.col("point_id").str.contains(wanted, literal=True)).sort("x")
    labels = read_grid_labels(run.store, grid).join(
        rows.select("suite_hash", "point_id"), on=["suite_hash", "point_id"]
    )
    joined = rows.join(
        labels.select("suite_hash", "point_id", pl.col("u").alias("u_ref"), "u_status"),
        on=["suite_hash", "point_id"],
    ).sort("x")
    ok = joined["u_status"] == "accepted"
    return {
        "x": joined["x"].to_numpy(),
        "u_pred": joined["u"].to_numpy(),
        "u_ref": np.where(ok.to_numpy(), joined["u_ref"].to_numpy(), np.nan),
    }
