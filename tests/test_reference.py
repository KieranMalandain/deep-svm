"""Keep the installed reference engines tied to Phase 0 numerical controls."""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl
import pytest
import QuantLib as ql

from deep_svm import reference
from deep_svm.reference import Point, Values, deterministic, fourier, quantlib_price
from deep_svm.schema import conform_results, read_rows


@pytest.fixture
def point() -> Point:
    return Point(
        point_id="ordinary",
        case_id="ordinary",
        kappa=1.82,
        theta=0.058,
        sigma=0.21,
        rho=-0.74,
        r=0.039,
        x=-0.027,
        nu=0.049,
        tau=0.34,
        strike=1.0,
    )


def test_fourier_matches_replayed_sample_and_physical_controls(fixtures_dir: Path) -> None:
    frame = conform_results(read_rows(fixtures_dir / "reference.json"))
    fields = list(Point.model_fields)
    for row in frame.iter_rows(named=True):
        point = Point.model_validate({key: row[key] for key in fields})
        values = fourier(point)
        assert values.u == pytest.approx(row["u"], abs=1e-12)
        if row["delta"] is None:
            assert values.delta is values.k_gamma is None
        else:
            assert values.delta == pytest.approx(row["delta"], abs=1e-12)
            assert values.k_gamma == pytest.approx(row["k_gamma"], abs=2e-10)


def test_units_scale_invariance_and_put_parity(point: Point) -> None:
    scaled = point.model_copy(update={"strike": 7.0})
    values = fourier(point)
    assert fourier(scaled) == values
    assert scaled.spot == 7 * point.spot
    call = quantlib_price(point)
    assert call == pytest.approx(values.u, abs=1e-8)
    assert quantlib_price(scaled) == pytest.approx(call, abs=1e-14)
    put = quantlib_price(point, put=True)
    assert call - put == pytest.approx(point.spot - math.exp(-point.r * point.tau))
    assert values.delta is not None and 0 < values.delta < 1
    assert values.k_gamma is not None and values.k_gamma > 0


def test_quantlib_restores_evaluation_date(point: Point) -> None:
    settings = ql.Settings.instance()
    previous = settings.evaluationDate
    marker = ql.Date(17, 9, 2030)
    try:
        settings.evaluationDate = marker
        quantlib_price(point)
        assert settings.evaluationDate == marker
    finally:
        settings.evaluationDate = previous


@pytest.mark.parametrize("theta", [0.049, 0.058])
def test_deterministic_limit(point: Point, theta: float) -> None:
    control = point.model_copy(update={"sigma": 0.0, "theta": theta})
    expected = deterministic(control)
    assert fourier(control) == pytest.approx(expected, abs=1e-10)
    assert quantlib_price(control) == expected.u
    errors = []
    for sigma in (1e-3, 1e-4, 1e-5):
        actual = fourier(control.model_copy(update={"sigma": sigma}))
        assert all(value is not None for value in actual)
        errors.append([abs((a or 0.0) - (b or 0.0)) for a, b in zip(actual, expected, strict=True)])
    assert all(first > second > third for first, second, third in zip(*errors, strict=True))


def test_expiry_kink_and_both_sides(point: Point) -> None:
    expiry = point.model_copy(update={"tau": 0.0, "x": 0.0})
    assert fourier(expiry) == Values(0, None, None)
    assert fourier(expiry.model_copy(update={"x": -0.01})) == Values(0, 0, 0)
    right = fourier(expiry.model_copy(update={"x": 0.01}))
    assert right.u > 0 and right.delta == 1 and right.k_gamma == 0


def test_numerical_failure_retains_request(point: Point, monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*args: object) -> Values:
        raise ArithmeticError("nonfinite quadrature")

    monkeypatch.setattr(reference, "fourier", unavailable)
    row = reference.reference_record(
        point, "suite", "validation", "engine", reference.FourierSettings()
    )
    frame = conform_results([row])
    assert frame["point_id"].item() == point.point_id
    assert frame["u_status"].item() == "failed"
    assert frame["reason"].item() == "Fourier failed: nonfinite quadrature"
    assert frame.select("u", "delta", "k_gamma").row(0) == (None, None, None)
    assert frame["u"].dtype == pl.Float64
