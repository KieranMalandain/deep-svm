# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = [
#   "numpy==2.4.3",
#   "pydantic==2.14.4",
#   "pyyaml==6.0.5",
#   "quantlib==1.44.1",
#   "scipy==1.17.1",
# ]
# ///
"""P02 discovery. Run directly with uv run scripts/probe_convergence.py.

Read P01's saved inputs and results without importing its script. Keep the price
comparison, physical spot bumps and independent PDE evidence distinct.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any, NamedTuple

# These imports are installed by uv's inline script environment. The normal
# project gate does not install or exercise the standalone discovery solver.
import numpy as np  # pyrefly: ignore [missing-import]
import QuantLib as ql  # pyrefly: ignore [missing-import]
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import sparse  # pyrefly: ignore [missing-import]
from scipy.interpolate import RectBivariateSpline  # pyrefly: ignore [missing-import]
from scipy.sparse.linalg import splu  # pyrefly: ignore [missing-import]

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "config/convergence.yaml"
P01 = ROOT / "tests/fixtures/reference.json"
OUTPUTS = ("u", "delta", "k_gamma")


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)


class Point(Settings):
    point_id: str
    case_id: str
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

    @property
    def in_box(self) -> bool:
        return (
            0.5 <= self.kappa <= 3
            and 0.01 <= self.theta <= 0.2
            and 0.1 <= self.sigma <= 1
            and -0.95 <= self.rho <= -0.05
            and self.r <= 0.08
            and abs(self.x) <= 2
            and 0.01 <= self.nu <= 0.4
            and self.tau <= 1
        )

    @property
    def passes_feller(self) -> bool:
        return 2 * self.kappa * self.theta > self.sigma**2


class Values(NamedTuple):
    u: float | None
    delta: float | None
    k_gamma: float | None


class Tolerances(Settings):
    price: float = Field(gt=0, le=1e-8)
    controls: float = Field(gt=0)
    deterministic: float = Field(gt=0)
    effect: list[float] = Field(min_length=3, max_length=3)
    bumps: list[float] | None
    pde: list[float] | None

    @model_validator(mode="after")
    def budgets(self) -> Tolerances:
        if min(self.effect) <= 0:
            raise ValueError("minimum effects must be positive")
        for budget in (self.bumps, self.pde):
            if budget is not None and (
                len(budget) != len(OUTPUTS)
                or any(
                    value <= 0 or value > effect / 4
                    for value, effect in zip(budget, self.effect, strict=True)
                )
            ):
                raise ValueError("each numerical budget must use at most a quarter of the effect")
        return self


class Config(Settings):
    cutoffs: list[int] = Field(min_length=3)
    nodes: list[int] = Field(min_length=3)
    orders: list[int] = Field(min_length=3)
    bumps: list[float]
    space: list[list[float]] = Field(min_length=3)
    time: list[int] = Field(min_length=3)
    domain: list[list[float]] = Field(min_length=3)
    limits: list[float]
    scale: float = Field(gt=1)
    tolerances: Tolerances
    pilot: list[Point] = Field(min_length=1)
    confirmation: list[Point] = Field(min_length=1)

    @model_validator(mode="after")
    def independent_axes(self) -> Config:
        for sequence in (self.cutoffs, self.nodes, self.orders, self.time):
            if sequence != sorted(set(sequence)) or sequence[0] <= 0:
                raise ValueError(f"invalid increasing refinement schedule {sequence}")
        for sequence in (self.space, self.domain):
            if any(len(level) != 2 or min(level) <= 0 for level in sequence):
                raise ValueError(f"PDE schedules need a positive x and variance: {sequence}")
        for x, v in (zip(*self.space, strict=True), zip(*self.domain, strict=True)):
            if len(x) != len(set(x)) or len(v) != len(set(v)):
                raise ValueError("each PDE axis must have distinct levels")
        if any(list(axis) != sorted(axis, reverse=True) for axis in zip(*self.space, strict=True)):
            raise ValueError("space refinement must decrease both mesh intervals")
        if any(list(axis) != sorted(axis) for axis in zip(*self.domain, strict=True)):
            raise ValueError("domain refinement must increase both extents")
        if self.orders[-1] > 192 or self.bumps != [0.001, 0.0005, 0.00025]:
            raise ValueError("invalid QuantLib order or required spot bumps")
        if self.limits != sorted(set(self.limits), reverse=True) or self.limits[-1] != 0:
            raise ValueError("deterministic limit must decrease to zero")
        for case in self.pilot + self.confirmation:
            if case.tau <= 0 or case.sigma <= 0 or case.case_id not in ("ordinary", "stress"):
                raise ValueError(f"{case.point_id}: expected a positive-time Heston query")
            if case.case_id == "ordinary" and not (case.in_box and case.passes_feller):
                raise ValueError(f"{case.point_id}: ordinary query outside its declared domain")
            if abs(case.x) >= self.domain[0][0] or case.nu >= self.domain[0][1]:
                raise ValueError(f"{case.point_id}: query outside coarsest PDE domain")
        return self


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def physical(point: Point) -> dict[str, float]:
    return {
        **point.model_dump(exclude={"point_id", "case_id"}),
        "spot": point.spot,
    }


def checked_values(values: Values) -> Values:
    if any(value is not None and not math.isfinite(value) for value in values):
        raise ArithmeticError(f"nonfinite values {values}")
    return values


def fourier(p: Point, cutoff: int, nodes: int, spot: float | None = None) -> Values:
    """Half-shift Riccati solution from P01; expm1 and log1p preserve the sigma-zero limit."""
    x = p.x if spot is None else math.log(spot / p.strike)
    y = math.exp(x)
    if p.tau == 0:
        return Values(max(math.expm1(x), 0.0), float(x > 0) if x else None, 0.0 if x else None)
    width = cutoff / nodes
    t = (np.arange(nodes, dtype=np.float64) + 0.5) * width
    z, q = 0.5 + 1j * t, 0.25 + t * t
    s2 = p.sigma**2
    b = p.kappa - p.rho * p.sigma * z
    d = np.sqrt(b * b + s2 * q)
    h = -q / (b + d)
    a = -np.expm1(-d * p.tau)
    w = h * a / (2 * d)
    v = s2 * w
    # Log of (1 - g exp(-d tau))/(1 - g), on the principal branch.
    log_ratio = w
    if s2:
        log_ratio = (
            0.5 * np.log1p(v.real * (2 + v.real) + v.imag**2) + 1j * np.arctan2(v.imag, 1 + v.real)
        ) / s2
    c = p.kappa * p.theta * (h * p.tau - 2 * log_ratio)
    loading = -q * a / (2 * d * (1 + v))
    moment = np.exp(z * (x + p.r * p.tau) + c + p.nu * loading)
    scale = math.exp(-p.r * p.tau) * width / math.pi
    return checked_values(
        Values(
            y - scale * float(np.sum(moment.real / q)),
            1 - scale * float(np.sum((z * moment).real / q)) / y,
            scale * float(np.sum(moment.real)) / y**2,
        )
    )


def black(p: Point) -> Values:
    """Independent lognormal price under the deterministic integrated variance."""
    variance = p.theta * p.tau - (p.nu - p.theta) * math.expm1(-p.kappa * p.tau) / p.kappa
    volatility = math.sqrt(variance)
    d1 = (p.x + p.r * p.tau + 0.5 * variance) / volatility
    delta = 0.5 * math.erfc(-d1 / math.sqrt(2))
    return Values(
        math.exp(p.x) * delta
        - math.exp(-p.r * p.tau) * 0.5 * math.erfc((volatility - d1) / math.sqrt(2)),
        delta,
        math.exp(-0.5 * d1**2 - p.x) / (volatility * math.sqrt(2 * math.pi)),
    )


def quantlib_pricer(p: Point, order: int, put: bool = False) -> Callable[[float], float]:
    """A clock change preserves arbitrary fractional years on QuantLib's date grid."""
    today = ql.Date(15, 1, 2026)
    days = max(1, round(365 * p.tau))
    clock = p.tau / (days / 365)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    rate = ql.YieldTermStructureHandle(ql.FlatForward(today, clock * p.r, dc))
    dividend = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, dc))
    quote = ql.SimpleQuote(p.spot)
    process = ql.HestonProcess(
        rate,
        dividend,
        ql.QuoteHandle(quote),
        clock * p.nu,
        clock * p.kappa,
        clock * p.theta,
        clock * p.sigma,
        p.rho,
    )
    option = ql.VanillaOption(
        ql.PlainVanillaPayoff(ql.Option.Put if put else ql.Option.Call, p.strike),
        ql.EuropeanExercise(today + days),
    )
    option.setPricingEngine(ql.AnalyticHestonEngine(ql.HestonModel(process), order))

    def price(spot: float) -> float:
        quote.setValue(spot)
        result = float(option.NPV())
        if not math.isfinite(result):
            raise ArithmeticError(f"nonfinite QuantLib value {result}")
        return result

    return price


def derivatives(size: int, step: float, variance: bool = False) -> tuple[Any, Any]:
    """One-sided variance derivatives keep the degenerate equation at zero in the system."""
    first = sparse.diags((-0.5, 0.5), (-1, 1), shape=(size, size), format="lil")
    second = sparse.diags((1.0, -2.0, 1.0), (-1, 0, 1), shape=(size, size), format="lil")
    for j in (0, size - 1):
        first[j, :] = 0
        second[j, :] = 0
    if variance:
        first[0, 0], first[0, 1] = -1, 1
        first[-1, -2], first[-1, -1] = -1, 1
    return first.tocsc() / step, second.tocsc() / step**2


def pde(p: Point, space: list[float], steps: int, domain: list[float]) -> Values:
    """Solve the physical log-spot/variance PDE with modified Craig–Sneyd ADI."""
    dx, dv = space
    xmax, vmax = domain
    nx, nv = 2 * round(xmax / dx) + 1, round(vmax / dv) + 1
    x, v = np.linspace(-xmax, xmax, nx), np.linspace(0, vmax, nv)
    if not (math.isclose(2 * xmax / (nx - 1), dx) and math.isclose(vmax / (nv - 1), dv)):
        raise ValueError("domain refinement must preserve the declared mesh intervals")
    dx1, dx2 = derivatives(nx, dx)
    dv1, dv2 = derivatives(nv, dv, variance=True)
    variance = sparse.diags(v)
    interior = sparse.diags(np.r_[0.0, np.ones(nx - 2), 0.0])
    lap_x = (
        sparse.kron(variance / 2, dx2, format="csc")
        + sparse.kron(sparse.diags(p.r - v / 2), dx1, format="csc")
        - p.r * sparse.kron(sparse.eye(nv), interior, format="csc")
    )
    lap_v = sparse.kron(
        (p.sigma**2 / 2) * variance @ dv2 + sparse.diags(p.kappa * (p.theta - v)) @ dv1,
        interior,
        format="csc",
    )
    mixed = p.rho * p.sigma * sparse.kron(variance @ dv1, dx1, format="csc")
    full = lap_x + lap_v + mixed

    # Cell-average the payoff at the strike. Adjacent nodes use the exact payoff.
    payoff = np.maximum(np.expm1(x), 0.0)
    payoff[nx // 2] = (math.expm1(dx / 2) - dx / 2) / dx
    value = np.tile(payoff, nv)
    dt = p.tau / steps
    implicit = dt / 3
    identity = sparse.eye(nx * nv, format="csc")
    solve_x = splu((identity - implicit * lap_x).tocsc()).solve
    solve_v = splu((identity - implicit * lap_v).tocsc()).solve
    for n in range(1, steps + 1):
        correction_x = implicit * (lap_x @ value)
        correction_v = implicit * (lap_v @ value)
        predictor = value + dt * (full @ value)
        predictor[nx - 1 :: nx] = math.exp(xmax) - math.exp(-p.r * n * dt)
        first_pass = solve_v(solve_x(predictor - correction_x) - correction_v)
        change = first_pass - value
        corrected = predictor + implicit * (mixed @ change) + (dt / 6) * (full @ change)
        value = solve_v(solve_x(corrected - correction_x) - correction_v)

    surface = RectBivariateSpline(v, x, value.reshape(nv, nx))
    slope = float(surface.ev(p.nu, p.x, dy=1))
    return checked_values(
        Values(
            float(surface.ev(p.nu, p.x)),
            math.exp(-p.x) * slope,
            math.exp(-2 * p.x) * (float(surface.ev(p.nu, p.x, dy=2)) - slope),
        )
    )


def spot_bumps(
    p: Point,
    fracs: list[float],
    price: Callable[[float], float],
) -> list[dict[str, Any]]:
    """Use centered differences in physical S and retain the small Gamma numerator."""
    base = price(p.spot)
    rows = []
    for frac in fracs:
        h = frac * p.spot
        low, high = price(p.spot - h), price(p.spot + h)
        numerator = math.fsum((high, -2 * base, low))
        roundoff = math.ulp(high) + 2 * math.ulp(base) + math.ulp(low)
        values = checked_values(
            Values(
                base / p.strike,
                (high - low) / (2 * h),
                p.strike * numerator / h**2,
            )
        )
        rows.append(
            {
                "h_over_s": frac,
                "h": h,
                "physical_prices_low_base_high": [low, base, high],
                "gamma_numerator": numerator,
                "k_gamma_roundoff_proxy": p.strike * roundoff / h**2,
                "values": values._asdict(),
            }
        )
    return rows


def attempt(settings: object, price: Callable[[], Values]) -> dict[str, Any]:
    try:
        result = checked_values(price())._asdict()
    except (ArithmeticError, RuntimeError) as exc:
        return {
            "settings": settings,
            "values": Values(None, None, None)._asdict(),
            "failure": f"{type(exc).__name__}: {exc}",
        }
    return {"settings": settings, "values": result, "failure": None}


def bump_attempt(
    p: Point,
    fractions: list[float],
    make_price: Callable[[], Callable[[float], float]],
) -> list[dict[str, Any]]:
    try:
        return spot_bumps(p, fractions, make_price())
    except (ArithmeticError, RuntimeError) as exc:
        return [
            {
                "h_over_s": fraction,
                "values": Values(None, None, None)._asdict(),
                "failure": f"{type(exc).__name__}: {exc}",
            }
            for fraction in fractions
        ]


def spot_shape(bumps: list[dict[str, Any]], spot: float) -> dict[str, Any]:
    """Report decreasing and nonconvex segments on the actual nonuniform spot grid."""
    prices = {}
    for row in bumps:
        if "physical_prices_low_base_high" not in row:
            return {"grid": [], "decreasing": None, "nonconvex": None}
        h = row["h"]
        prices.update(
            zip((spot - h, spot, spot + h), row["physical_prices_low_base_high"], strict=True)
        )
    grid = sorted(prices.items())
    slopes = [
        (hi - low) / (s_hi - s_low)
        for (s_low, low), (s_hi, hi) in zip(grid[:-1], grid[1:], strict=True)
    ]
    return {
        "grid": grid,
        "decreasing": sum(slope < 0 for slope in slopes),
        "nonconvex": sum(a > b for a, b in zip(slopes[:-1], slopes[1:], strict=True)),
    }


def fourier_price(p: Point, cfg: Config, spot: float) -> float:
    value = fourier(p, cfg.cutoffs[-1], cfg.nodes[-1], spot).u
    assert value is not None
    return p.strike * value


def normalized_price(p: Point, order: int, put: bool = False) -> Values:
    return Values(quantlib_pricer(p, order, put)(p.spot) / p.strike, None, None)


def key_rows(
    manifest: dict[str, Any],
    results: list[dict[str, Any]],
    engine_hash: str,
) -> dict[tuple[str, str], dict[str, Any]]:
    suite_hash = digest(manifest)
    expected = {
        (suite_hash, p["point_id"]): physical(Point.model_validate(p)) for p in manifest["points"]
    }
    if len(expected) != len(manifest["points"]):
        raise ValueError("duplicate query in suite")
    rows = {}
    for row in results:
        key = (row["suite_hash"], row["point_id"])
        if key in rows or key not in expected:
            raise ValueError(f"duplicate or unexpected query key {key}")
        if row["physical"] != expected[key] or row["engine_hash"] != engine_hash:
            raise ValueError(f"input or engine mismatch at {key}")
        rows[key] = row
    if rows.keys() != expected.keys():
        raise ValueError(f"missing query keys {expected.keys() - rows.keys()}")
    return rows


def refinements(p: Point, cfg: Config, method: str) -> dict[str, Any]:
    cutoff, nodes, order = cfg.cutoffs[-1], cfg.nodes[-1], cfg.orders[-1]
    domain, space, steps = cfg.domain[-1], cfg.space[-1], cfg.time[-1]
    if method == "fourier":
        return {
            "cutoff": [attempt([c, nodes], partial(fourier, p, c, nodes)) for c in cfg.cutoffs],
            "nodes": [attempt([cutoff, n], partial(fourier, p, cutoff, n)) for n in cfg.nodes],
            "bumps": bump_attempt(p, cfg.bumps, lambda: lambda spot: fourier_price(p, cfg, spot)),
        }
    if method == "quantlib":
        return {
            "order": [attempt(n, partial(normalized_price, p, n)) for n in cfg.orders],
            "put": attempt(order, lambda: normalized_price(p, order, put=True)),
            "bumps": bump_attempt(p, cfg.bumps, lambda: quantlib_pricer(p, order)),
        }
    final = attempt([space, steps, domain], partial(pde, p, space, steps, domain))
    return {
        "space": [
            attempt([s, steps, domain], partial(pde, p, s, steps, domain)) for s in cfg.space[:-1]
        ]
        + [final],
        "time": [
            attempt([space, t, domain], partial(pde, p, space, t, domain)) for t in cfg.time[:-1]
        ]
        + [final],
        "domain": [
            attempt([space, steps, d], partial(pde, p, space, steps, d)) for d in cfg.domain[:-1]
        ]
        + [final],
    }


def evaluate_suite(
    manifest: dict[str, Any],
    engines: dict[str, Any],
    cfg: Config,
) -> dict[str, list[dict[str, Any]]]:
    points = [Point.model_validate(raw) for raw in manifest["points"]]
    suite_hash = digest(manifest)
    results = {}
    for method, engine in engines.items():
        engine_hash = digest(engine)
        rows = []
        for p in points:
            print(f"{manifest['split']} {method} {p.point_id}", flush=True)
            rows.append(
                {
                    "suite_hash": suite_hash,
                    "point_id": p.point_id,
                    "engine_hash": engine_hash,
                    "physical": physical(p),
                    "estimates": refinements(p, cfg, method),
                }
            )
        key_rows(manifest, rows, engine_hash)
        results[method] = rows
    return results


def compare(
    manifest: dict[str, Any],
    rows: dict[str, list[dict[str, Any]]],
    engines: dict[str, Any],
    cfg: Config,
) -> list[dict[str, Any]]:
    indexed = {
        method: key_rows(manifest, result, digest(engines[method]))
        for method, result in rows.items()
    }
    records = []
    for raw in manifest["points"]:
        p = Point.model_validate(raw)
        key = (digest(manifest), p.point_id)
        four, ana, grid = (
            indexed[method][key]["estimates"] for method in ("fourier", "quantlib", "pde")
        )
        reference = four["nodes"][-1]["values"]
        checks = {}
        put_u = ana["put"]["values"]["u"]
        u = reference["u"]
        expected_parity = p.spot / p.strike - math.exp(-p.r * p.tau)
        parity = None if u is None or put_u is None else u - put_u - expected_parity
        for i, output in enumerate(OUTPUTS):
            comparisons: list[dict[str, Any]] = []

            def add(
                name: str,
                a: float | None,
                b: float | None,
                budget: float | None,
                destination: list[dict[str, Any]] = comparisons,
            ) -> None:
                signed = None if a is None or b is None else b - a
                destination.append({"check": name, "signed": signed, "tolerance": budget})

            def last_change(
                name: str,
                levels: list[dict[str, Any]],
                budget: float | None,
                quantity: str = output,
            ) -> None:
                a, b = [r["values"][quantity] for r in levels[-2:]]
                add(name, a, b, budget)

            # No independent analytic price tolerance is borrowed for the Greek budgets.
            tp = (
                cfg.tolerances.price
                if output == "u"
                else (None if cfg.tolerances.bumps is None else cfg.tolerances.bumps[i])
            )
            tb = None if cfg.tolerances.bumps is None else cfg.tolerances.bumps[i]
            td = None if cfg.tolerances.pde is None else cfg.tolerances.pde[i]
            final = reference[output]
            for axis in ("cutoff", "nodes"):
                last_change("fourier-" + axis, four[axis], tp)
            if output == "u":
                add("independent-price", final, ana["order"][-1]["values"][output], tp)
                last_change("quantlib-order", ana["order"], tp)
                add("independent-put-parity", 0.0, parity, cfg.tolerances.controls)
            else:
                for name, bump in (("fourier", four["bumps"]), ("quantlib", ana["bumps"])):
                    last_change(name + "-bump-refinement", bump, tb)
                    add(name + "-bump-agreement", final, bump[-1]["values"][output], tb)
            for axis in ("space", "time", "domain"):
                last_change("pde-" + axis, grid[axis], td)
            add("pde-agreement", final, grid["space"][-1]["values"][output], td)
            passed = [
                row["signed"] is not None
                and row["tolerance"] is not None
                and abs(row["signed"]) <= row["tolerance"]
                for row in comparisons
            ]
            signed = [row["signed"] for row in comparisons if row["signed"] is not None]
            failed = any(row["signed"] is None for row in comparisons)
            checks[output] = {
                "value": final,
                "status": "failed" if failed else "accepted" if all(passed) else "unresolved",
                "observed_max": max(map(abs, signed), default=None),
                "floor": max(map(abs, signed)) if all(passed) else None,
                "comparisons": comparisons,
            }
        lower = max(expected_parity, 0.0)
        slack = cfg.tolerances.controls
        delta, gamma = reference["delta"], reference["k_gamma"]
        valid = (
            u is not None
            and delta is not None
            and gamma is not None
            and (
                lower - slack <= u <= p.spot / p.strike + slack
                and -slack <= delta <= 1 + slack
                and gamma >= -slack
            )
        )
        if not valid:
            for row in checks.values():
                if row["status"] == "accepted":
                    row.update(status="unresolved", floor=None)
        records.append(
            {
                "point_id": p.point_id,
                "case_id": p.case_id,
                "x": p.x,
                "nu": p.nu,
                "tau": p.tau,
                "in_box": p.in_box,
                "passes_feller": p.passes_feller,
                "value_shape_ok": valid,
                "local_spot_shape": {
                    "fourier": spot_shape(four["bumps"], p.spot),
                    "quantlib": spot_shape(ana["bumps"], p.spot),
                },
                "normalization_checks": {
                    "lower": lower,
                    "upper": p.spot / p.strike,
                    "parity": parity,
                },
                "outputs": checks,
            }
        )
    return records


def saved_p01() -> tuple[dict[str, Any], list[Point]]:
    fixture = json.loads(P01.read_text())
    points = [Point.model_validate(p) for p in fixture["suite"]["points"]]
    if len(points) != 9:
        raise ValueError(f"expected 9 P01 points, found {len(points)}")
    rows = [
        {**row, "physical": {k: row[k] for k in physical(p)}}
        for p, row in zip(points, fixture["rows"], strict=True)
    ]
    key_rows(fixture["suite"], rows, digest(fixture["engine"]))
    return fixture, points


def control_results(cfg: Config, fixture: dict[str, Any], points: list[Point]) -> dict[str, Any]:
    """Distinct saved controls provide expiry, negative Feller, scale and limit evidence."""
    fc, fn, qo = cfg.cutoffs[-1], cfg.nodes[-1], cfg.orders[-1]
    tc, tl = cfg.tolerances.controls, cfg.tolerances.deterministic
    by_id = {p.point_id: p for p in points}
    stored = {r["point_id"]: r for r in fixture["rows"]}
    legacy = []
    for p in points:
        value = fourier(p, fc, fn)
        quantlib = attempt(qo, partial(normalized_price, p, qo)) if p.tau and p.sigma else None
        differences = {
            name: current - stored[p.point_id][name] if current is not None else None
            for name, current in zip(OUTPUTS, value, strict=True)
        }
        legacy.append(
            {
                "point_id": p.point_id,
                "saved_p01_difference": differences,
                "fourier": value._asdict(),
                "quantlib": quantlib,
            }
        )
    expiry = []
    for name in ("expiry-atm", "expiry-itm"):
        p = by_id[name]
        u, delta, gamma = fourier(p, fc, fn)
        expected = (
            max(p.spot - p.strike, 0.0) / p.strike,
            None if p.spot == p.strike else float(p.spot > p.strike),
            None if p.spot == p.strike else 0.0,
        )
        expiry.append(
            {
                "point_id": name,
                "expected": expected,
                "actual": [u, delta, gamma],
                "ok": u is not None
                and abs(u - expected[0]) <= tc
                and (delta, gamma) == expected[1:],
            }
        )
    # Price the other strike as a separate physical contract, including both bumps.
    base = by_id["itm"]
    scaled = base.model_copy(update={"strike": base.strike * cfg.scale})
    physical_scale: list[dict[str, Any]] = []
    for p in (base, scaled):
        ql_price = quantlib_pricer(p, qo)
        physical_scale.append(
            {
                "strike": p.strike,
                "spot": p.spot,
                "actual_physical_call": ql_price(p.spot),
                "fourier": fourier(p, fc, fn)._asdict(),
                "quantlib_bumps": spot_bumps(p, cfg.bumps, ql_price),
            }
        )
    a, b = physical_scale
    normalized_diff = b["actual_physical_call"] / scaled.strike - (
        a["actual_physical_call"] / base.strike
    )
    bad_scale = b["actual_physical_call"] - a["actual_physical_call"] / base.strike
    greek_diffs = {
        name: b["quantlib_bumps"][-1]["values"][name] - a["quantlib_bumps"][-1]["values"][name]
        for name in ("delta", "k_gamma")
    }

    # Deliberately substitute unnormalized physical V for u on the scaled contract.
    def scale_ok(u_difference: float) -> bool:
        return (
            all(abs(value) <= tc for value in (*greek_diffs.values(), u_difference))
            and a["fourier"] == b["fourier"]
        )

    limit_results = []
    deterministic = by_id["deterministic"]
    for case in (
        deterministic,
        deterministic.model_copy(
            update={"point_id": "constant-variance", "nu": deterministic.theta}
        ),
    ):
        benchmark = black(case)
        estimates: list[dict[str, Any]] = []
        for sigma in cfg.limits:
            values = fourier(case.model_copy(update={"sigma": sigma}), fc, fn)
            error = {
                label: float(actual) - float(expected)
                for label, actual, expected in zip(OUTPUTS, values, benchmark, strict=True)
                if actual is not None and expected is not None
            }
            estimates.append({"sigma": sigma, "fourier": values._asdict(), "signed_error": error})
        exact = estimates[-1]["signed_error"]
        monotonic = all(
            abs(a["signed_error"][label]) >= abs(b["signed_error"][label])
            for a, b in zip(estimates[:-1], estimates[1:], strict=True)
            for label in OUTPUTS
        )
        limit_results.append(
            {
                "point_id": case.point_id,
                "physical_at_limit": physical(case),
                "black": benchmark._asdict(),
                "estimates": estimates,
                "ok": monotonic and all(abs(exact[label]) <= tl for label in OUTPUTS),
            }
        )
    return {
        "p01_suite_hash": digest(fixture["suite"]),
        "p01_engine_hash": digest(fixture["engine"]),
        "p01_config_sha256": file_hash(ROOT / "config/reference.yaml"),
        "p01_reconciled": legacy,
        "expiry": expiry,
        "limits": limit_results,
        "scale": {
            "contracts": physical_scale,
            "normalized_u_difference": normalized_diff,
            "normalized_greek_differences": greek_diffs,
            "ok": scale_ok(normalized_diff),
        },
        "unit_fault": {"normalized_discrepancy": bad_scale, "rejected": not scale_ok(bad_scale)},
    }


def summarize(comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep ordinary, stress and overlapping spec §5 slices separate."""
    slices: dict[str, Callable[[dict[str, Any]], bool]] = {
        "ordinary": lambda r: r["case_id"] == "ordinary",
        "stress": lambda r: r["case_id"] == "stress",
        "atm": lambda r: abs(r["x"]) <= 0.05,
        "wings": lambda r: abs(r["x"]) > 0.05,
        "short_positive_time": lambda r: 0 < r["tau"] <= 0.05,
        "low_variance": lambda r: r["nu"] <= 0.04,
        "high_variance": lambda r: r["nu"] >= 0.3,
        "in_box": lambda r: r["in_box"],
        "out_of_box": lambda r: not r["in_box"],
        "passes_feller": lambda r: r["passes_feller"],
        "fails_feller": lambda r: not r["passes_feller"],
    }
    summaries = {}
    for name, predicate in slices.items():
        rows = [r for r in comparisons if predicate(r)]
        outputs = {}
        for label in OUTPUTS:
            accepted = [r for r in rows if r["outputs"][label]["status"] == "accepted"]
            status = Counter(r["outputs"][label]["status"] for r in rows)
            # Price's headline check is independent analytic; Greeks use the independent PDE.
            primary = "independent-price" if label == "u" else "pde-agreement"
            errors = [
                (
                    abs(
                        next(
                            c["signed"]
                            for c in r["outputs"][label]["comparisons"]
                            if c["check"] == primary
                        )
                    ),
                    r["point_id"],
                )
                for r in accepted
            ]
            ranked = sorted(errors)
            worst = min(errors, key=lambda pair: (-pair[0], pair[1])) if errors else None
            floor_worst = min(
                ((r["outputs"][label]["floor"], r["point_id"]) for r in accepted),
                key=lambda pair: (-pair[0], pair[1]),
                default=None,
            )
            outputs[label] = {
                "requested": len(rows),
                "eligible": len(rows),
                "scored": len(accepted),
                "failed": status["failed"],
                "unresolved": status["unresolved"],
                "undefined": status["undefined"],
                "mae": math.fsum(e for e, _ in errors) / len(errors) if errors else None,
                "rmse": math.sqrt(math.fsum(e**2 for e, _ in errors) / len(errors))
                if errors
                else None,
                "p95": ranked[math.ceil(0.95 * len(ranked)) - 1][0] if errors else None,
                "max_and_id": worst,
                "max_floor_and_id": floor_worst,
            }
        summaries[name] = outputs
    return summaries


def run(stage: str, cfg: Config) -> dict[str, Any]:
    fixture, old_points = saved_p01()
    all_points = (*old_points, *cfg.pilot, *cfg.confirmation)
    if len({point.point_id for point in all_points}) != len(all_points):
        raise ValueError("duplicate point IDs within or across P01, pilot and confirmation")
    actual_inputs = {digest(physical(point)) for point in all_points}
    if len(actual_inputs) != len(all_points):
        raise ValueError("duplicate physical inputs within or across P01, pilot and confirmation")
    settings_hash = file_hash(SETTINGS)
    fingerprint = {
        "script_sha256": file_hash(Path(__file__)),
        "settings_sha256": settings_hash,
        "binary_precision": "IEEE 754 binary64",
    }
    engines = {
        method: {"method": method, "parameters": parameters, **fingerprint}
        for method, parameters in {
            "fourier": {"cutoff": cfg.cutoffs, "nodes": cfg.nodes, "numpy": version("numpy")},
            "quantlib": {"orders": cfg.orders, "quantlib": version("QuantLib")},
            "pde": {
                "space": cfg.space,
                "time": cfg.time,
                "domain": cfg.domain,
                "theta_mcs": 1 / 3,
                "scipy": version("scipy"),
                "numpy": version("numpy"),
            },
        }.items()
    }
    points = cfg.pilot if stage == "pilot" else cfg.confirmation
    suite = {
        "split": stage,
        "recipe": "explicit P02 discovery cases, spec §2",
        "units": fixture["suite"]["units"],
        "points": [p.model_dump() for p in points],
    }
    if stage == "pilot":
        # The proposal is measured before any Greek or PDE numerical budget is frozen.
        cfg = cfg.model_copy(
            update={"tolerances": cfg.tolerances.model_copy(update={"bumps": None, "pde": None})}
        )
    elif cfg.tolerances.bumps is None or cfg.tolerances.pde is None:
        raise ValueError("freeze confirmation tolerances before running confirmation")
    runs = evaluate_suite(suite, engines, cfg)
    comparisons = compare(suite, runs, engines, cfg)
    controls = control_results(cfg, fixture, old_points) if stage == "confirmation" else None
    return {
        "suite": suite,
        "suite_hash": digest(suite),
        "engines": engines,
        "runs": runs,
        "comparisons": comparisons,
        "summary": summarize(comparisons),
        "controls": controls,
        "tolerances": cfg.tolerances.model_dump(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot", "confirmation"), required=True)
    parser.add_argument("--write", type=Path, help="Write numerical evidence and run provenance")
    parser.add_argument("--replay", type=Path, help="Compare with the saved experiment")
    args = parser.parse_args()
    if args.write is not None and args.replay is not None:
        parser.error("--write and --replay are mutually exclusive")
    cfg = Config.model_validate(yaml.safe_load(SETTINGS.read_text()))
    started = time.perf_counter()
    data = run(args.stage, cfg)
    provenance = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "python": platform.python_version(),
        "packages": {
            name: version(name) for name in ("numpy", "scipy", "QuantLib", "pydantic", "PyYAML")
        },
        "platform": platform.platform(),
        "hardware": platform.machine(),
        "elapsed_seconds": time.perf_counter() - started,
    }
    evidence = {"data": data, "data_sha256": digest(data), "provenance": provenance}
    if args.replay:
        saved = json.loads(args.replay.read_text())
        if (
            digest(saved["data"]) != saved["data_sha256"]
            or saved["data_sha256"] != evidence["data_sha256"]
        ):
            raise ValueError("saved content or numerical replay differs")
        print("Byte-identical numerical replay after canonical JSON encoding")
    if args.write:
        args.write.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print(
        f"{args.stage}: {len(data['comparisons'])} reconciled IDs, "
        f"{provenance['elapsed_seconds']:.2f}s"
    )
    for row in data["comparisons"]:
        print(
            row["point_id"],
            [(k, v["status"], v["observed_max"]) for k, v in row["outputs"].items()],
        )
    if args.stage == "confirmation":
        controls = data["controls"]
        okay = (
            all(r["ok"] for r in controls["expiry"] + controls["limits"])
            and controls["scale"]["ok"]
            and controls["unit_fault"]["rejected"]
            and all(
                r["status"] == "accepted"
                for case in data["comparisons"]
                if case["case_id"] == "ordinary"
                for r in case["outputs"].values()
            )
        )
        if not okay:
            raise SystemExit("Confirmation gate failed. Inspect recorded evidence.")


if __name__ == "__main__":
    main()
