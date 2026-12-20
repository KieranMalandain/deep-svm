"""Evaluate a checkpointed model: validation scorecard and the A1 unit-Delta-jump check.

``predict`` turns canonical query rows into (u, Delta, K*Gamma) with the SAME ``pde.greeks``
the tests use, so a metric can never come from a differently-differentiated model.
``score_validation`` joins those predictions to the A02 labels through ``scorecard`` and keeps
the two validation grids in SEPARATE calls (the scorecard refuses to mix them). Only rows whose
reference output is ``accepted`` are scored; the requested/eligible counts are reported with
every slice so an empty or small slice is visible, never silently dropped.

Pointwise Greeks at x = 0 exactly: the payoff term's autodiff derivative is taken from the zero
branch (``model.payoff``), so Delta and K*Gamma evaluated AT x = 0 omit the kink's contribution.
The label at x = 0 is the true smooth Heston value (tau > 0), so every grid row at x = 0
carries a large Greek "error" no weights can remove. ``kink_rows`` in the summary separates
those rows from the rest so the scorecard's max is not misread (Q-A03).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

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
    DeepONetConfig,
)
from deep_svm.pde import derivatives, greeks
from deep_svm.schema import OUTPUTS
from deep_svm.scorecard import scorecard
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
    model = DeepONet(DeepONetConfig(cfg.model.width, cfg.model.p, cfg.model.depth), F64)
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload


def predict(model: DeepONet, queries: pl.DataFrame, chunk_size: int) -> pl.DataFrame:
    """Append model u, Delta and K*Gamma to canonical query rows."""
    device = next(model.parameters()).device
    branch = torch.as_tensor(queries.select(_BRANCH).to_numpy(), dtype=F64, device=device)
    trunk = torch.as_tensor(queries.select(_TRUNK).to_numpy(), dtype=F64, device=device)
    columns: list[list[torch.Tensor]] = [[], [], []]
    for start in range(0, branch.shape[0], chunk_size):
        stop = start + chunk_size
        values = greeks(model, branch[start:stop], trunk[start:stop])
        for store, value in zip(columns, values, strict=True):
            store.append(value.detach().cpu())
    return queries.with_columns(
        pl.Series(name, torch.cat(parts).numpy())
        for name, parts in zip(OUTPUTS, columns, strict=True)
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
    summary = {
        "grid": grid,
        "rows": queries.height,
        "vectors": limit,
        "suite_hash": frozen.suite_hash,
        "engine_hash": labels["engine_hash"][0],
        "slices": card.slices.select(wanted).to_dicts(),
        "shape": card.shape.to_dicts()[0],
        "kink_rows": _kink_split(queries, card.signed_errors),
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
    """
    rows = []
    for eps in epsilons:
        jump = (
            greeks(model, branch, _at(trunk, eps))[1] - greeks(model, branch, _at(trunk, -eps))[1]
        )
        grid = torch.linspace(-eps, eps, 9, dtype=F64)
        slopes = []
        for g in grid:
            t = _at(trunk, g)
            d = derivatives(model.correction, branch, t, create_graph=False)
            slopes.append((torch.exp(-t[:, 0]) * (d.u_xx - d.u_x)).abs())
        slope = torch.stack(slopes).max(dim=0).values
        tolerance = 2 * eps * 1.05 * slope + 1e-12
        err = (jump - 1.0).abs()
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
