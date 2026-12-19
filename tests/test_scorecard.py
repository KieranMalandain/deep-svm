"""Hand-computable scorecards and rejection of false physical joins."""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from deep_svm.schema import OUTPUTS
from deep_svm.scorecard import scorecard


def _rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    reference = []
    predictions = []
    for name, x, tau, status, error in (
        ("z", 0.01, 0.25, "accepted", 2.0),
        ("a", 0.05, 0.25, "accepted", -2.0),
        ("m", 0.10, 0.25, "accepted", 1.0),
        ("f", 0.11, 0.25, "failed", None),
        ("r", 0.12, 0.25, "unresolved", None),
        ("kink", 0.0, 0.0, "undefined", None),
    ):
        query = {
            "suite_hash": "s",
            "point_id": name,
            "split": "validation",
            "case_id": "headline",
            "kappa": 1.5,
            "theta": 0.06,
            "sigma": 0.2,
            "rho": -0.7,
            "r": 0.03,
            "nu": 0.04,
            "x": x,
            "tau": tau,
            "strike": 1.0,
        }
        row: dict[str, Any] = {
            **query,
            "engine_hash": "reference",
            "provenance": "test",
            "reason": "test",
        }
        pred: dict[str, Any] = dict(query)
        for output in OUTPUTS:
            state = "unresolved" if status == "undefined" and output == "u" else status
            row[output] = 1.0 if state in {"accepted", "unresolved"} else None
            row[f"{output}_status"] = state
            row[f"{output}_floor"] = 0.001 if state == "accepted" else None
            pred[output] = 1.0 + error if error is not None else None
        reference.append(row)
        predictions.append(pred)
    return reference, predictions


def test_slices_metrics_signed_errors_and_status_reconciliation() -> None:
    refs, preds = _rows()
    scored = scorecard(refs, list(reversed(preds)))
    price = scored.slices.filter((pl.col("slice") == "headline") & (pl.col("output") == "u"))
    assert price.select("requested", "eligible", "scored", "failed", "unresolved", "undefined").row(
        0
    ) == (5, 3, 3, 1, 1, 0)
    assert price["mae"].item() == pytest.approx(5 / 3)
    assert price["rmse"].item() == pytest.approx(3**0.5)
    assert price["p95"].item() == price["max"].item() == 2
    assert price["max_point_id"].item() == "a"
    assert scored.signed_errors.select("point_id", "u_error").rows() == [
        ("a", -2.0),
        ("f", None),
        ("kink", None),
        ("m", 1.0),
        ("r", None),
        ("z", 2.0),
    ]
    expiry = scored.slices.filter((pl.col("slice") == "expiry") & (pl.col("output") == "delta"))
    assert expiry.select("requested", "scored", "undefined", "mae").row(0) == (1, 0, 1, None)
    empty = scored.slices.filter((pl.col("slice") == "fails_feller") & (pl.col("output") == "u"))
    assert empty.select("requested", "p95", "max_point_id").row(0) == (0, None, None)
    repeat = scorecard(refs, preds)
    assert_frame_equal(scored.slices, repeat.slices)
    assert_frame_equal(scored.signed_errors, repeat.signed_errors)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), None])
def test_nonfinite_eligible_prediction_rejected(value: float | None) -> None:
    refs, preds = _rows()
    preds[0]["u"] = value
    with pytest.raises(ValueError, match="nonfinite u prediction"):
        scorecard(refs, preds)


def test_missing_duplicate_and_coordinate_mismatch() -> None:
    refs, preds = _rows()
    with pytest.raises(ValueError, match="missing point IDs"):
        scorecard(refs, preds[:-1])
    with pytest.raises(ValueError, match="duplicate key"):
        scorecard(refs, [*preds, preds[0]])
    with pytest.raises(ValueError, match="unexpected point IDs"):
        scorecard(refs, [*preds, {**preds[0], "point_id": "extra"}])
    with pytest.raises(ValueError, match="requires one reference engine"):
        scorecard([*refs, {**refs[0], "engine_hash": "other"}], preds)
    with pytest.raises(ValueError, match="suite, split and case"):
        scorecard([{**refs[0], "engine_hash": "other"}, *refs[1:]], preds)
    preds[0]["strike"] = 7.0
    with pytest.raises(ValueError, match="coordinates or metadata differ"):
        scorecard(refs, preds)


def test_disallow_mixed_validation_grids() -> None:
    refs, preds = _rows()
    refs[0]["case_id"] = preds[0]["case_id"] = "dense_strike"
    with pytest.raises(ValueError, match="separate calls"):
        scorecard(refs, preds)


def test_shape_uses_unequal_spot_intervals_and_excludes_undefined_greeks() -> None:
    refs, preds = _rows()
    preds[0]["u"], preds[1]["u"], preds[2]["u"] = 0.01, 0.05, 0.06
    preds[0]["delta"], preds[0]["k_gamma"] = 1.1, -0.01
    preds[-1]["delta"], preds[-1]["k_gamma"] = -3.0, -5.0
    result = scorecard(refs, preds).shape.row(0, named=True)
    assert result["delta_violations"] == 3  # ATM kink prediction is excluded
    assert result["min_k_gamma"] == -1.0
    assert result["negative_gamma_count"] == 2
    assert result["negative_gamma_frequency"] == pytest.approx(2 / 3)
    assert result["spot_segments"] == 2
    assert result["decreasing_segments"] == 0
    assert result["nonconvex_segments"] == 1


def test_shape_reports_physical_gamma_for_scaled_strike() -> None:
    refs, preds = _rows()
    for row in refs + preds:
        row["strike"] = 7.0
    metrics = scorecard(refs, preds).shape.row(0, named=True)
    assert metrics["min_k_gamma"] == -1.0
    assert metrics["min_gamma"] == pytest.approx(-1.0 / 7.0)
    assert metrics["max_negative_gamma"] == pytest.approx(1.0 / 7.0)
