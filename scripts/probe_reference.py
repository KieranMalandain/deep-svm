"""P01 discovery only. Run with uv run --locked python scripts/probe_reference.py.

Recompute on demand with --replay or --write. The default reports the saved sample.
A stable price alone cannot establish Greek precision. Preserve each refinement
and withhold every label until an independent engine has been checked.
"""

from __future__ import annotations

import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path
from typing import Any, NamedTuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/reference.json"
OUTPUTS = ("u", "delta", "k_gamma")


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False, strict=True)


class Point(Settings):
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


class Level(Settings):
    cutoff: int = Field(gt=0)
    nodes: int = Field(gt=0)


class Config(Settings):
    levels: list[Level] = Field(min_length=2)
    points: list[Point] = Field(min_length=1)

    @model_validator(mode="after")
    def unique(self) -> Config:
        ids = [p.point_id for p in self.points]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate point_id in {ids}")
        if len(set(self.levels)) != len(self.levels):
            raise ValueError(f"duplicate quadrature settings in {self.levels}")
        return self


class Values(NamedTuple):
    u: float
    delta: float | None
    k_gamma: float | None


def transform(p: Point, z: complex, q: float) -> complex:
    """E[(S_T/K)^z] at z=1/2+it. See findings for the Riccati solution.

    Rationalize b-d before dividing by sigma². The log1p form retains the
    small real correction as sigma approaches zero. Use its limit at zero.
    """
    s2 = p.sigma**2
    b = p.kappa - p.rho * p.sigma * z
    d = cmath.sqrt(b * b + s2 * q)
    h = -q / (b + d)
    a = 1 - cmath.exp(-d * p.tau)
    w = h * a / (2 * d)
    v = s2 * w
    if s2:
        log_abs = 0.5 * math.log1p(v.real * (2 + v.real) + v.imag**2)
        log_ratio = complex(log_abs, math.atan2(v.imag, 1 + v.real)) / s2
    else:
        log_ratio = w
    c = p.kappa * p.theta * (h * p.tau - 2 * log_ratio)
    # 1 - g exp(-d tau) = (1 - g)(1 + v), g = (b-d)/(b+d).
    loading = -q * a / (2 * d * (1 + v))
    return cmath.exp(z * (p.x + p.r * p.tau) + c + p.nu * loading)


def evaluate(p: Point, level: Level) -> Values:
    """Midpoint inversion and its analytic spot derivatives at the same nodes."""
    if p.tau == 0:
        if p.x == 0:
            return Values(0.0, None, None)
        return Values(max(math.expm1(p.x), 0.0), float(p.x > 0), 0.0)

    step = level.cutoff / level.nodes
    price, slope, curvature = [], [], []
    for i in range(level.nodes):
        t = (i + 0.5) * step
        z, q = complex(0.5, t), 0.25 + t * t
        m = transform(p, z, q)
        price.append(m.real / q)
        slope.append((z * m).real / q)
        curvature.append(m.real)  # z(z-1) = -q cancels the Fourier denominator
    scale = math.exp(-p.r * p.tau) * step / math.pi
    y = math.exp(p.x)
    return Values(
        y - scale * math.fsum(price),
        1 - scale * math.fsum(slope) / y,
        scale * math.fsum(curvature) / y**2,
    )


def deterministic(p: Point) -> Values:
    """Independent Black–Scholes control with the integrated mean-reverting variance."""
    variance = p.theta * p.tau - (p.nu - p.theta) * math.expm1(-p.kappa * p.tau) / p.kappa
    vol = math.sqrt(variance)
    d1 = (p.x + p.r * p.tau + variance / 2) / vol
    delta = 0.5 * math.erfc(-d1 / math.sqrt(2))
    u = math.exp(p.x) * delta - math.exp(-p.r * p.tau) * 0.5 * math.erfc((vol - d1) / math.sqrt(2))
    return Values(u, delta, math.exp(-(d1**2) / 2 - p.x) / (vol * math.sqrt(2 * math.pi)))


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def manifests(cfg: Config) -> tuple[dict[str, Any], dict[str, Any]]:
    suite = {
        "split": "discovery",
        "recipe": "explicit",
        "units": {
            "strike,spot": "currency",
            "tau": "years",
            "kappa,r": "per year, decimal",
            "theta,nu": "annualized variance",
            "sigma": "square root of annualized variance per square root year",
            "feller_margin": "variance per year",
            "rho,x,u,delta,k_gamma": "dimensionless",
        },
        "points": [p.model_dump() for p in cfg.points],
    }
    engine = {
        "method": "Heston half-shift midpoint, q=0, binary64",
        "levels": [level.model_dump() for level in cfg.levels],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "lock_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
    }
    return suite, engine


def sample(cfg: Config) -> dict[str, Any]:
    suite, engine = manifests(cfg)
    suite_hash, engine_hash = digest(suite), digest(engine)
    rows = []
    for p in cfg.points:
        margin = 2 * p.kappa * p.theta - p.sigma**2
        row: dict[str, Any] = {
            **p.model_dump(),
            "split": suite["split"],
            "suite_hash": suite_hash,
            "engine_hash": engine_hash,
            "provenance": "payoff" if p.tau == 0 else "fourier",
            "spot": p.strike * math.exp(p.x),
            "feller_margin": margin,
            "in_box": p.in_box,
            "passes_feller": margin > 0,
        }
        levels = cfg.levels if p.tau else cfg.levels[-1:]
        estimates = []
        for level in levels:
            try:
                values = evaluate(p, level)
                if any(v is not None and not math.isfinite(v) for v in values):
                    raise ArithmeticError(f"nonfinite output {values}")
            except (ArithmeticError, ValueError) as exc:
                raise ArithmeticError(f"{p.point_id} at {level}: {exc}") from exc
            estimates.append(values)
        row["refinements"] = [v._asdict() for v in estimates[:-1]]
        row["reason"] = "independent checks pending"
        for name, value in zip(OUTPUTS, estimates[-1], strict=True):
            if value is None:
                row["reason"] = "expiry strike derivatives undefined, price checks pending"
            row[name] = value
            row[name + "_status"] = "undefined" if value is None else "unresolved"
            row[name + "_floor"] = None
        rows.append(row)
    return {"suite": suite, "engine": engine, "rows": rows}


def check(data: dict[str, Any], cfg: Config) -> None:
    """Test the actual output, including the rows excluded from smooth comparisons."""
    rows = data["rows"]
    suite, engine = manifests(cfg)
    if data["suite"] != suite or data["engine"] != engine:
        raise ValueError("saved suite or engine differs from current config, code or lock")
    if sum(p.tau == 0 for p in cfg.points) != 2:
        raise ValueError("expected two expiry points")
    by_id = {row["point_id"]: row for row in rows}
    if len(rows) != 9 or len(by_id) != 9:
        raise ValueError("P01 requires nine distinct point IDs")
    if sum(r["in_box"] for r in rows) != 7 or sum(r["passes_feller"] for r in rows) != 8:
        raise ValueError("expected seven in-box cases and eight passing strict Feller")
    for p, row in zip(cfg.points, rows, strict=True):
        if row["suite_hash"] != digest(suite) or row["engine_hash"] != digest(engine):
            raise ValueError(f"{p.point_id}: manifest hash mismatch")
        if any(row[k] != v or type(row[k]) is not type(v) for k, v in p.model_dump().items()):
            raise ValueError(f"{p.point_id}: physical query or ID mismatch")
        if len(row["refinements"]) != (len(cfg.levels) - 1 if p.tau else 0):
            raise ValueError(f"{p.point_id}: missing refinement evidence")
        if not row["reason"] or row["split"] != "discovery":
            raise ValueError(f"{p.point_id}: missing reason or incorrect split")
        if row["provenance"] != ("fourier" if p.tau else "payoff"):
            raise ValueError(f"{p.point_id}: invalid provenance")
        margin = 2 * p.kappa * p.theta - p.sigma**2
        if (
            row["in_box"] is not p.in_box
            or row["passes_feller"] is not (margin > 0)
            or row["feller_margin"] != margin
            or not math.isclose(row["spot"], p.strike * math.exp(p.x), rel_tol=1e-15)
        ):
            raise ValueError(f"{p.point_id}: inconsistent derived inputs")
        for name in OUTPUTS:
            undefined = p.tau == p.x == 0 and name != "u"
            expected_status = "undefined" if undefined else "unresolved"
            if row[name + "_status"] != expected_status or row[name + "_floor"] is not None:
                raise ValueError(f"{p.point_id}: invalid {name} status or floor")
            for estimate in [*row["refinements"], row]:
                value = estimate[name]
                if undefined:
                    if value is not None:
                        raise ValueError(f"{p.point_id}: undefined {name} must be null")
                elif type(value) is not float or not math.isfinite(value):
                    raise ValueError(f"{p.point_id}: invalid {name}={value!r}")
        y = math.exp(row["x"])
        lower = max(y - math.exp(-row["r"] * row["tau"]), 0.0)
        if not lower - 1e-12 <= row["u"] <= y + 1e-12:
            raise ValueError(f"call bounds failed for {row['point_id']}")
        if row["tau"] == 0 and abs(row["u"] - lower) > 1e-15:
            raise ValueError(f"expiry mismatch for {row['point_id']}")
    control = next(p for p in cfg.points if p.point_id == "deterministic")
    for name, expected in zip(OUTPUTS, deterministic(control), strict=True):
        if expected is None or abs(by_id["deterministic"][name] - expected) > 1e-11:
            raise ValueError(f"deterministic limit failed for {name}")
        if by_id["itm"][name] != by_id["scaled"][name]:
            raise ValueError(f"strike scaling failed for {name}")
    if by_id["scaled"]["spot"] != 100 * by_id["itm"]["spot"]:
        raise ValueError("expected a 100-fold change in spot")


def compare(saved: dict[str, Any], replay: dict[str, Any]) -> None:
    """Allow libm rounding only on computed values. This is not a precision claim."""
    for old, new in zip(saved["rows"], replay["rows"], strict=True):
        for previous, current in zip(
            [*old["refinements"], old], [*new["refinements"], new], strict=True
        ):
            for name in OUTPUTS:
                if previous[name] is not None and abs(previous[name] - current[name]) > 1e-12:
                    raise ValueError(f"{old['point_id']}: replay differs for {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="regenerate the P01 fixture")
    mode.add_argument("--replay", action="store_true", help="recompute and compare every level")
    args = parser.parse_args()
    cfg = Config.model_validate(yaml.safe_load((ROOT / "config/reference.yaml").read_text()))
    if args.write or args.replay:
        data = sample(cfg)
        check(data, cfg)
        content = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
        if args.write:
            FIXTURE.write_bytes(content)
        else:
            saved = json.loads(FIXTURE.read_bytes())
            check(saved, cfg)
            compare(saved, data)
            print(
                "Byte-identical replay"
                if content == FIXTURE.read_bytes()
                else "Numerical replay within 1e-12 absolute tolerance"
            )
    else:
        data = json.loads(FIXTURE.read_text())
        check(data, cfg)
    print("P01 discovery only. 9 unique points, 7 positive-time, 2 expiry, 0 accepted labels.")
    for row in data["rows"]:
        print(row["point_id"], *(row[name] for name in OUTPUTS))


if __name__ == "__main__":
    main()
