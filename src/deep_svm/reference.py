"""Half-shift Heston Fourier and independent QuantLib reference estimates."""

from __future__ import annotations

import hashlib
import math
from importlib.metadata import version
from pathlib import Path
from threading import Lock
from typing import NamedTuple

import numpy as np
import QuantLib as ql
from pydantic import BaseModel, ConfigDict, Field

from deep_svm.schema import OUTPUTS


class Point(BaseModel):
    """One physical query. Out-of-box and non-Feller inputs remain valid diagnostics."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)

    point_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    kappa: float = Field(gt=0)
    theta: float = Field(gt=0)
    sigma: float = Field(ge=0)
    rho: float = Field(gt=-1, lt=1)
    r: float = Field(ge=0)
    x: float
    nu: float = Field(gt=0)
    tau: float = Field(ge=0)
    strike: float = Field(gt=0)

    @property
    def spot(self) -> float:
        return self.strike * math.exp(self.x)


class FourierSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    cutoff: int = Field(default=2048, gt=0)
    nodes: int = Field(default=32768, gt=0)


class Values(NamedTuple):
    u: float
    delta: float | None
    k_gamma: float | None


_QUANTLIB_LOCK = Lock()
_DEFAULT_FOURIER = FourierSettings()


def _payoff(point: Point) -> Values:
    # Classical spot derivatives are undefined at the expiry strike.
    if point.x == 0:
        return Values(0.0, None, None)
    return Values(max(math.expm1(point.x), 0.0), float(point.x > 0), 0.0)


def fourier(point: Point, settings: FourierSettings = _DEFAULT_FOURIER) -> Values:
    """Binary64 integration and analytic spot derivatives on the same nodes."""
    if point.tau == 0:
        return _payoff(point)
    width = settings.cutoff / settings.nodes
    t = (np.arange(settings.nodes, dtype=np.float64) + 0.5) * width
    z, q = 0.5 + 1j * t, 0.25 + t * t
    s2 = point.sigma**2
    b = point.kappa - point.rho * point.sigma * z
    d = np.sqrt(b * b + s2 * q)
    h = -q / (b + d)
    a = -np.expm1(-d * point.tau)
    w = h * a / (2 * d)
    v = s2 * w
    # P02 rationalizes (b-d)/σ² and uses log1p/expm1 to preserve the small-σ limit.
    log_ratio = w
    if s2:
        log_ratio = (
            0.5 * np.log1p(v.real * (2 + v.real) + v.imag**2) + 1j * np.arctan2(v.imag, 1 + v.real)
        ) / s2
    c = point.kappa * point.theta * (h * point.tau - 2 * log_ratio)
    loading = -q * a / (2 * d * (1 + v))
    moment = np.exp(z * (point.x + point.r * point.tau) + c + point.nu * loading)
    scale = math.exp(-point.r * point.tau) * width / math.pi
    y = math.exp(point.x)
    values = Values(
        y - scale * float(np.sum(moment.real / q)),
        1 - scale * float(np.sum((z * moment).real / q)) / y,
        scale * float(np.sum(moment.real)) / y**2,
    )
    if any(value is not None and not math.isfinite(value) for value in values):
        raise ArithmeticError(f"{point.point_id}: nonfinite Fourier estimates {values}")
    return values


def deterministic(point: Point) -> Values:
    """Black–Scholes with integrated mean-reverting variance in the σ=0 limit."""
    if point.tau == 0:
        return _payoff(point)
    variance = (
        point.theta * point.tau
        - (point.nu - point.theta) * math.expm1(-point.kappa * point.tau) / point.kappa
    )
    vol = math.sqrt(variance)
    d1 = (point.x + point.r * point.tau + variance / 2) / vol
    delta = 0.5 * math.erfc(-d1 / math.sqrt(2))
    return Values(
        math.exp(point.x) * delta
        - math.exp(-point.r * point.tau) * 0.5 * math.erfc((vol - d1) / math.sqrt(2)),
        delta,
        math.exp(-0.5 * d1**2 - point.x) / (vol * math.sqrt(2 * math.pi)),
    )


def quantlib_price(point: Point, order: int = 192, *, put: bool = False) -> float:
    """Independent normalized price. QuantLib's Heston model requires positive σ."""
    if not 1 <= order <= 192:
        raise ValueError(f"QuantLib integration order must be 1–192, got {order}")
    if point.tau == 0 or point.sigma == 0:
        call = deterministic(point).u
        return call - math.exp(point.x) + math.exp(-point.r * point.tau) if put else call

    today = ql.Date(15, 1, 2026)
    days = max(1, round(365 * point.tau))
    # Change the variance/rate clock to exactly preserve fractional-year maturity.
    clock = point.tau / (days / 365)
    with _QUANTLIB_LOCK:
        settings = ql.Settings.instance()
        previous_date = settings.evaluationDate
        settings.evaluationDate = today
        try:
            day_count = ql.Actual365Fixed()
            rate = ql.YieldTermStructureHandle(ql.FlatForward(today, clock * point.r, day_count))
            dividend = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, day_count))
            process = ql.HestonProcess(
                rate,
                dividend,
                ql.QuoteHandle(ql.SimpleQuote(point.spot)),
                clock * point.nu,
                clock * point.kappa,
                clock * point.theta,
                clock * point.sigma,
                point.rho,
            )
            option = ql.VanillaOption(
                ql.PlainVanillaPayoff(ql.Option.Put if put else ql.Option.Call, point.strike),
                ql.EuropeanExercise(today + days),
            )
            option.setPricingEngine(ql.AnalyticHestonEngine(ql.HestonModel(process), order))
            value = float(option.NPV()) / point.strike
        finally:
            settings.evaluationDate = previous_date
    if not math.isfinite(value):
        raise ArithmeticError(f"{point.point_id}: nonfinite QuantLib price {value}")
    return value


def engine_manifest(settings: FourierSettings, order: int) -> dict[str, object]:
    """Record solver code, declared settings, precision and dependency versions."""
    return {
        "method": "Heston half-shift midpoint and independent analytic price",
        "precision": "binary64",
        "fourier": settings.model_dump(),
        "quantlib_order": order,
        "dependencies": {"numpy": version("numpy"), "quantlib": version("quantlib")},
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def reference_record(
    point: Point, suite_hash: str, split: str, engine_hash: str, settings: FourierSettings
) -> dict[str, object]:
    """Record every Fourier attempt. The caller must qualify estimates before scoring."""
    reason = "reference qualification pending"
    try:
        values = tuple(fourier(point, settings))
    except ArithmeticError as exc:
        values = (None, None, None)
        reason = f"Fourier failed: {exc}"
    record: dict[str, object] = {
        **point.model_dump(),
        "suite_hash": suite_hash,
        "split": split,
        "engine_hash": engine_hash,
        "provenance": "payoff" if point.tau == 0 else "fourier",
        "reason": reason,
    }
    for name, value in zip(OUTPUTS, values, strict=True):
        undefined = point.tau == point.x == 0 and name != "u"
        record[name] = value
        record[f"{name}_status"] = (
            "undefined" if undefined else "failed" if value is None else "unresolved"
        )
        record[f"{name}_floor"] = None
        if undefined:
            record["reason"] = "expiry strike derivatives undefined; price qualification pending"
    return record
