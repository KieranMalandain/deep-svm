"""Vectorized Fourier prices and a reusable QuantLib pricer for bulk labeling (A02).

The single-point code in ``reference`` stays the specification. These functions repeat its
arithmetic expression for expression, over many queries at once, so a unit test can hold the two
within 1e-14. Reordering the exponent sum or the log-ratio would change low-order bits of a
4096-wide imaginary phase, which is the reason the expressions are copied rather than refactored.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from threading import Lock

import numpy as np
import QuantLib as ql
from numpy.typing import NDArray

from deep_svm.reference import FourierSettings
from deep_svm.schema import PHYSICAL_FIELDS

_COL = {name: i for i, name in enumerate(PHYSICAL_FIELDS)}
# A few rows at a time keep the (rows, nodes) complex temporaries inside the CPU cache.
ROWS_PER_BLOCK = 8
_QUANTLIB_LOCK = Lock()


def _positive_time(
    block: NDArray[np.float64],
    settings: FourierSettings,
    shifts: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (rows, 3) u, Delta, KΓ at each row's x and (rows, m) u at extra log-spot shifts."""
    width = settings.cutoff / settings.nodes
    t = (np.arange(settings.nodes, dtype=np.float64) + 0.5) * width
    z, q = 0.5 + 1j * t, 0.25 + t * t
    kappa, theta, sigma, rho, r, x, nu, tau = (
        block[:, _COL[name]][:, None]
        for name in ("kappa", "theta", "sigma", "rho", "r", "x", "nu", "tau")
    )
    s2 = sigma**2
    b = kappa - rho * sigma * z
    d = np.sqrt(b * b + s2 * q)
    h = -q / (b + d)
    a = -np.expm1(-d * tau)
    w = h * a / (2 * d)
    v = s2 * w
    positive = s2 > 0
    safe = np.where(positive, s2, 1.0)
    log_ratio = np.where(
        positive,
        (0.5 * np.log1p(v.real * (2 + v.real) + v.imag**2) + 1j * np.arctan2(v.imag, 1 + v.real))
        / safe,
        w,
    )
    c = kappa * theta * (h * tau - 2 * log_ratio)
    loading = -q * a / (2 * d * (1 + v))
    variance_term = nu * loading
    scale = (np.exp(-r * tau) * width / math.pi)[:, 0]
    y = np.exp(x[:, 0])
    moment = np.exp(z * (x + r * tau) + c + variance_term)
    values = np.stack(
        (
            y - scale * np.sum(moment.real / q, axis=1),
            1 - scale * np.sum((z * moment).real / q, axis=1) / y,
            scale * np.sum(moment.real, axis=1) / y**2,
        ),
        axis=1,
    )
    if shifts is None:
        return values, np.empty((len(block), 0))
    # Bump prices only change the exponent's x. The x-independent Riccati terms are shared.
    prices = np.empty(shifts.shape)
    for j in range(shifts.shape[1]):
        xj = shifts[:, j][:, None]
        moment_j = np.exp(z * (xj + r * tau) + c + variance_term)
        prices[:, j] = np.exp(xj[:, 0]) - scale * np.sum(moment_j.real / q, axis=1)
    return values, prices


def _payoff(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Expiry values. The kink derivatives are NaN here and become `undefined` downstream."""
    out = np.empty((len(x), 3))
    out[:, 0] = np.maximum(np.expm1(x), 0.0)
    out[:, 1] = (x > 0).astype(np.float64)
    out[:, 2] = 0.0
    out[x == 0, 1:] = np.nan
    return out


def fourier_batch(
    points: NDArray[np.float64],
    settings: FourierSettings,
    log_spots: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Price many physical queries (rows of PHYSICAL_FIELDS) with the A01 Fourier arithmetic.

    Returns ``values`` of shape (n, 3) with u, Delta, KΓ and ``prices`` of shape (n, m) with the
    normalized u at the m log-spots in ``log_spots`` (same row order, same parameters). Rows whose
    estimates are nonfinite come back with NaN so the caller can record them as failures. A01's
    scalar function raises instead; the batch never lets one bad row abort a chunk.
    """
    rows = len(points)
    shifts = np.empty((rows, 0)) if log_spots is None else log_spots
    values = np.empty((rows, 3))
    prices = np.empty(shifts.shape)
    tau = points[:, _COL["tau"]]
    expiry = tau == 0
    if expiry.any():
        values[expiry] = _payoff(points[expiry, _COL["x"]])
        prices[expiry] = np.maximum(np.expm1(shifts[expiry]), 0.0)
    live = np.flatnonzero(~expiry)
    with np.errstate(all="ignore"):
        for start in range(0, len(live), ROWS_PER_BLOCK):
            index = live[start : start + ROWS_PER_BLOCK]
            block_values, block_prices = _positive_time(
                points[index], settings, shifts[index] if shifts.shape[1] else None
            )
            values[index] = block_values
            prices[index] = block_prices
    return values, prices


class QuantLibEvidence:
    """Independent normalized prices at the spots a bulk check needs, built once per query."""

    __slots__ = ("base", "coarse", "put", "bumps")

    def __init__(
        self, base: float, coarse: float, put: float, bumps: Sequence[tuple[float, float, float]]
    ) -> None:
        self.base = base
        self.coarse = coarse
        self.put = put
        self.bumps = tuple(bumps)


def quantlib_evidence(
    row: NDArray[np.float64],
    orders: tuple[int, int],
    fractions: Sequence[float],
) -> QuantLibEvidence:
    """Price one positive-time, positive-σ query with the A01 QuantLib construction.

    One model serves the call at the finest order, the call at the coarser order, the put used
    for parity and the centered physical-spot bumps. ``orders`` is (coarse, fine). Bump prices are
    physical (not normalized); the label rules divide by the strike exactly as P02 did.
    """
    kappa, theta, sigma, rho, r, x, nu, tau, strike = (row[_COL[n]] for n in PHYSICAL_FIELDS)
    spot = strike * math.exp(x)
    today = ql.Date(15, 1, 2026)
    days = max(1, round(365 * tau))
    clock = tau / (days / 365)
    with _QUANTLIB_LOCK:
        settings = ql.Settings.instance()
        previous = settings.evaluationDate
        settings.evaluationDate = today
        try:
            day_count = ql.Actual365Fixed()
            rate = ql.YieldTermStructureHandle(ql.FlatForward(today, clock * r, day_count))
            dividend = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, day_count))
            quote = ql.SimpleQuote(spot)
            process = ql.HestonProcess(
                rate,
                dividend,
                ql.QuoteHandle(quote),
                clock * nu,
                clock * kappa,
                clock * theta,
                clock * sigma,
                rho,
            )
            model = ql.HestonModel(process)
            exercise = ql.EuropeanExercise(today + days)
            fine = ql.AnalyticHestonEngine(model, orders[1])
            coarse = ql.AnalyticHestonEngine(model, orders[0])
            call = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, strike), exercise)
            put = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Put, strike), exercise)
            call.setPricingEngine(fine)
            put.setPricingEngine(fine)
            base = float(call.NPV())
            put_value = float(put.NPV())
            call.setPricingEngine(coarse)
            coarse_value = float(call.NPV())
            call.setPricingEngine(fine)
            bumps = []
            for fraction in fractions:
                h = fraction * spot
                quote.setValue(spot - h)
                low = float(call.NPV())
                quote.setValue(spot + h)
                high = float(call.NPV())
                bumps.append((low, high, h))
            quote.setValue(spot)
        finally:
            settings.evaluationDate = previous
    return QuantLibEvidence(base / strike, coarse_value / strike, put_value / strike, bumps)
