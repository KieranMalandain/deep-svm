"""Batch pricing must reproduce the A01 single-point engines (A02 DoD: within 1e-14)."""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest

from deep_svm.batch import fourier_batch, quantlib_evidence
from deep_svm.reference import FourierSettings, Point, fourier, quantlib_price
from deep_svm.schema import PHYSICAL_FIELDS

support = importlib.import_module("support")  # tests/ is on sys.path; no package needed

POSITIVE = support.ALL[:6]
SETTINGS = FourierSettings(cutoff=512, nodes=4096)  # A smaller grid keeps the unit test fast.


def _point(row: tuple[float, ...], **update: float) -> Point:
    values = dict(zip(PHYSICAL_FIELDS, row, strict=True)) | update
    return Point(point_id="p", case_id="c", **values)


def test_fourier_batch_matches_single_point_within_1e14() -> None:
    rows = np.array(support.ALL + (support.SIGMA_ZERO,), dtype=np.float64)
    values, _ = fourier_batch(rows, SETTINGS)
    for row, batch in zip(rows, values, strict=True):
        single = fourier(_point(tuple(row)), SETTINGS)
        for got, expected in zip(batch, single, strict=True):
            if expected is None:
                assert math.isnan(got)  # the expiry kink has no classical derivative
            else:
                assert abs(got - expected) <= 1e-14


def test_batch_is_independent_of_block_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = np.array(POSITIVE, dtype=np.float64)
    whole, _ = fourier_batch(rows, SETTINGS)
    monkeypatch.setattr("deep_svm.batch.ROWS_PER_BLOCK", 1)
    split, _ = fourier_batch(rows, SETTINGS)
    assert np.array_equal(whole, split)


def test_shifted_log_spot_prices_match_scalar_price() -> None:
    rows = np.array(POSITIVE, dtype=np.float64)
    shifts = rows[:, [5]] + np.array([[-0.0004, 0.0004, -0.0002]])
    _, prices = fourier_batch(rows, SETTINGS, shifts)
    for row, shift, batch in zip(rows, shifts, prices, strict=True):
        for x, got in zip(shift, batch, strict=True):
            expected = fourier(_point(tuple(row), x=float(x)), SETTINGS).u
            assert abs(got - expected) <= 1e-14


def test_expiry_shifts_use_the_payoff() -> None:
    rows = np.array([support.EXPIRY_KINK, support.EXPIRY_ITM], dtype=np.float64)
    shifts = np.array([[-0.1, 0.1], [0.2, 0.3]])
    _, prices = fourier_batch(rows, SETTINGS, shifts)
    assert np.allclose(prices, np.maximum(np.expm1(shifts), 0.0), atol=0, rtol=0)


def test_nonfinite_rows_do_not_abort_a_batch() -> None:
    bad = np.array(support.ORDINARY, dtype=np.float64)
    bad[0] = 1e308  # kappa overflows b*b; the row becomes NaN rather than raising
    values, _ = fourier_batch(np.array([support.ORDINARY, bad]), SETTINGS)
    assert np.isfinite(values[0]).all() and np.isnan(values[1]).any()


def test_quantlib_evidence_matches_single_point_pricer() -> None:
    for row in POSITIVE:
        evidence = quantlib_evidence(np.array(row), (144, 192), (0.0005, 0.00025))
        point = _point(row)
        assert abs(evidence.base - quantlib_price(point, 192)) <= 1e-14
        assert abs(evidence.coarse - quantlib_price(point, 144)) <= 1e-14
        assert abs(evidence.put - quantlib_price(point, 192, put=True)) <= 1e-14
        for fraction, (low, high, h) in zip((0.0005, 0.00025), evidence.bumps, strict=True):
            spot = point.spot
            assert h == pytest.approx(fraction * spot, rel=1e-15)
            for physical, shifted in ((low, spot - h), (high, spot + h)):
                x = math.log(shifted / point.strike)
                expected = quantlib_price(_point(row, x=x), 192) * point.strike
                assert abs(physical - expected) <= 1e-13 * max(1.0, point.strike)
