"""Keyed, per-output comparisons and spot-shape diagnostics (SPEC §5)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import polars as pl

from deep_svm.schema import (
    KEY,
    OUTPUTS,
    PHYSICAL_FIELDS,
    FrameInput,
    conform_predictions,
    conform_results,
)

_GROUP = ("suite_hash", "split", "case_id")
# Q-A03: every Delta slice is reported twice. The plain slice name keeps the x = 0 rows (a model
# scored by the midpoint convention carries its midpoint Delta there); this suffix names the same
# slice with the x = 0 rows removed. Only Delta gets the second copy: price and KGamma are
# continuous through x = 0 and their slices are unchanged. Readers of pre-A06 scorecards see
# exactly the old slice names, so nothing written earlier breaks.
EXCLUDE_X0_SUFFIX = "_excl_x0"
EXCLUDED_OUTPUT = "delta"
_MEASURES = (*PHYSICAL_FIELDS, "split", "case_id")


@dataclass(frozen=True)
class Scorecard:
    slices: pl.DataFrame
    signed_errors: pl.DataFrame
    shape: pl.DataFrame


def _join(reference: FrameInput, predictions: FrameInput) -> pl.DataFrame:
    ref = conform_results(reference)
    pred = conform_predictions(predictions)
    if ref.select(*KEY).is_duplicated().any():
        raise ValueError("scorecard requires one reference engine per suite and point ID")
    if (
        ref.group_by(_GROUP)
        .agg(pl.col("engine_hash").n_unique().alias("_engines"))
        .filter(pl.col("_engines") > 1)
        .height
    ):
        raise ValueError("scorecard requires one reference engine per suite, split and case")
    for name, left, right in (("missing", ref, pred), ("unexpected", pred, ref)):
        unmatched = left.join(right, on=KEY, how="anti").select(*KEY).head(5)
        if unmatched.height:
            raise ValueError(f"{name} point IDs: {unmatched.rows()}")
    if set(ref.filter(pl.col("split") == "validation")["case_id"]) >= {"headline", "dense_strike"}:
        raise ValueError("score headline and dense-strike validation grids in separate calls")
    joined = ref.join(pred, on=KEY, validate="1:1", suffix="_pred").sort(*KEY)
    mismatch = joined.filter(
        pl.any_horizontal(pl.col(name) != pl.col(f"{name}_pred") for name in _MEASURES)
    )
    if mismatch.height:
        raise ValueError(
            f"query coordinates or metadata differ: {mismatch.select(*KEY).head(5).rows()}"
        )
    return joined


def _with_errors(joined: pl.DataFrame) -> pl.DataFrame:
    for output in OUTPUTS:
        eligible = pl.col(f"{output}_status") == "accepted"
        candidate = pl.col(f"{output}_pred")
        error = candidate - pl.col(output)
        invalid = joined.filter(eligible & ~error.is_finite().fill_null(False))
        if invalid.height:
            raise ValueError(
                f"nonfinite {output} prediction or error on eligible point: "
                f"{invalid.select(*KEY).head(5).rows()}"
            )
        joined = joined.with_columns(
            pl.when(eligible).then(error).otherwise(None).alias(f"{output}_error")
        )
    return joined


def slice_masks() -> dict[str, pl.Expr]:
    x, nu, tau = (pl.col(name) for name in ("x", "nu", "tau"))
    positive = tau > 0
    atm = x.abs() <= 0.05
    return {
        "headline": positive,
        "atm": positive & atm,
        "wings": positive & ~atm,
        "short_positive_time": positive & (tau <= 0.05),
        "low_variance": positive & (nu <= 0.04),
        "high_variance": positive & (nu >= 0.30),
        "in_box": positive & pl.col("in_box"),
        "out_of_box": positive & ~pl.col("in_box"),
        "passes_feller": positive & pl.col("passes_feller"),
        "fails_feller": positive & ~pl.col("passes_feller"),
        "expiry": tau == 0,
    }


def _summary(frame: pl.DataFrame, output: str) -> dict[str, Any]:
    statuses = frame[f"{output}_status"]
    scored = frame.drop_nulls(f"{output}_error")
    errors = scored[f"{output}_error"].abs()
    n = len(errors)
    maximum = cast(float | None, errors.max())
    worst = scored.filter(errors == maximum)["point_id"].min() if n else None
    scaled = errors / maximum if maximum else errors
    return {
        "output": output,
        "requested": frame.height,
        "eligible": (statuses == "accepted").sum(),
        "scored": n,
        **{status: (statuses == status).sum() for status in ("failed", "unresolved", "undefined")},
        # Scale before squaring or summing to support large finite signed errors.
        "mae": cast(float, scaled.mean()) * maximum if maximum else maximum,
        "rmse": math.sqrt(cast(float, (scaled * scaled).mean())) * maximum if maximum else maximum,
        "p95": errors.sort()[math.ceil(0.95 * n) - 1] if n else None,
        "max": maximum,
        "max_point_id": worst,
    }


def _shape(frame: pl.DataFrame) -> dict[str, Any]:
    price, delta, gamma = (pl.col(f"{name}_pred") for name in OUTPUTS)
    smooth = (pl.col("tau") > 0) | (pl.col("x") != 0)
    upper = pl.col("x").exp()
    lower = (upper - (-pl.col("r") * pl.col("tau")).exp()).clip(lower_bound=0.0)
    greek_frame = frame.filter(smooth & gamma.is_finite())
    smooth_gamma = greek_frame["k_gamma_pred"]
    physical_gamma = smooth_gamma / greek_frame["strike"]
    physical_gamma = physical_gamma.filter(physical_gamma.is_finite())
    negative_gamma = smooth_gamma.filter(smooth_gamma < 0)
    negative_physical = physical_gamma.filter(physical_gamma < 0)
    counts = frame.select(
        price.is_finite().sum().alias("finite_prices"),
        (price.is_finite() & ((price < lower) | (price > upper))).sum().alias("price_violations"),
        (smooth & delta.is_finite()).sum().alias("finite_deltas"),
        (smooth & delta.is_finite() & ((delta < 0) | (delta > 1))).sum().alias("delta_violations"),
    ).row(0, named=True)

    # Compare neighboring points only, on fixed parameters/variance/maturity/strike.
    # Divide differences in u by differences in S/K to compare spot slopes.
    fixed = [name for name in PHYSICAL_FIELDS if name != "x"]
    y = upper.alias("_spot_over_strike")
    ordered = frame.sort(*fixed, "x").with_columns(y)
    finite_price = pl.when(price.is_finite()).then(price)
    interval = pl.col("_spot_over_strike").diff().over(fixed)
    slope = pl.when(interval > 0).then(finite_price.diff().over(fixed) / interval)
    segments = ordered.with_columns(slope.alias("_slope"))
    change = pl.col("_slope").diff().over(fixed)
    segments_count = segments.select(
        pl.col("_slope").is_finite().sum().alias("spot_segments"),
        (pl.col("_slope") < 0).sum().alias("decreasing_segments"),
        change.is_finite().sum().alias("convexity_checks"),
        (change < 0).sum().alias("nonconvex_segments"),
    ).row(0, named=True)
    return {
        **counts,
        "finite_gammas": len(smooth_gamma),
        "min_k_gamma": smooth_gamma.min(),
        "finite_physical_gammas": len(physical_gamma),
        "min_gamma": physical_gamma.min(),
        "max_negative_gamma": negative_physical.abs().max(),
        "negative_gamma_count": len(negative_gamma),
        "negative_gamma_frequency": len(negative_gamma) / len(smooth_gamma)
        if len(smooth_gamma)
        else None,
        "max_negative_k_gamma": negative_gamma.abs().max(),
        **segments_count,
    }


def scorecard(reference: FrameInput, predictions: FrameInput) -> Scorecard:
    """Score matching physical queries, keeping failures and empty slices visible."""
    joined = _with_errors(_join(reference, predictions))
    slices: list[dict[str, Any]] = []
    shape: list[dict[str, Any]] = []
    for group in joined.partition_by(_GROUP, maintain_order=True):
        identity = group.select(*_GROUP, "engine_hash").row(0, named=True)
        shape.append({**identity, **_shape(group)})
        for name, mask in slice_masks().items():
            subset = group.filter(mask)
            slices.extend(
                {**identity, "slice": name, **_summary(subset, output)} for output in OUTPUTS
            )
            slices.append(
                {
                    **identity,
                    "slice": f"{name}{EXCLUDE_X0_SUFFIX}",
                    **_summary(subset.filter(pl.col("x") != 0), EXCLUDED_OUTPUT),
                }
            )
    errors = joined.select(*KEY, *(f"{output}_error" for output in OUTPUTS))
    return Scorecard(
        pl.from_dicts(slices, infer_schema_length=None),
        errors,
        pl.from_dicts(shape, infer_schema_length=None),
    )
