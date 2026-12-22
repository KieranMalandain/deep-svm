"""B02 (A05 / Q-02): stretched-grid PDE refinement of the unresolved stress regimes.

Run from the repo root, with at most two threads, for example:

    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    uv run python scripts/probe_stress_pde.py run --store data/p03_frozen \
        --labels data/a02_labels --out OUT.json --workers 2

The question it answers (Q-A01, Q-A02). P02 and A02 left Delta and KΓ unresolved at short
maturity (tau <= 0.05) and Feller-failing parameters, and A02's PDE audit failed 15-40 % of the
near-the-money points there. Is the Fourier/QuantLib label wrong at those points, or is the
audit's *uniform-grid* PDE (dx 0.0125, dnu 0.005, 64 steps) too coarse? This script
re-solves every such point with an independent stretched-grid PDE that is refined in x, in nu
and in time separately, and compares each level against the Fourier label.

Scheme (kept independent of ``deep_svm.adi``, which is the audit's solver):

* modified Craig-Sneyd ADI, theta = 1/3 (same time scheme as P02), on non-uniform grids with
  second-order three-point derivatives, so the mixed term is also second order;
* sinh-clustered x grid (densest at the strike x = 0, where the payoff kink sits) and sinh-clustered
  nu grid (densest at nu = 0, where the variance equation degenerates);
* cell-averaged payoff on the non-uniform x grid (exact average of max(e^x - 1, 0) over each
  control cell) instead of P02's single-cell fix at the strike;
* one-sided second-order drift at nu = 0, the same degenerate boundary treatment as P02;
* Delta and KΓ from a bicubic spline of the final surface, as in P02.

Answer (2026-12-20, 99 points, see docs/findings/historical_and_stress_2026-12-20.md): the
stretched grid converges at second order to the Fourier label at every point (no LABEL_SUSPECT
verdict; worst finest-level gaps u 1.4e-5, Delta 5.5e-5, KΓ 4.5e-3, all inside the P02 PDE
budgets). The audit failures were uniform-grid PDE error, not label error. Run time 2,732 s.

Evidence only. Nothing here changes a label status, floor or gate: the "would-be" statuses it
prints use P02's rule (worst of the refinement changes and the Fourier agreement within the P02
PDE budgets) so Kieran can see what a relabel would look like. ``sealed_inputs`` is never read.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import sparse
from scipy.interpolate import RectBivariateSpline
from scipy.sparse.linalg import splu

from deep_svm.batch import fourier_batch
from deep_svm.frozen import load_diagnostic, load_validation
from deep_svm.reference import FourierSettings, Point, fourier, quantlib_price
from deep_svm.schema import PHYSICAL_FIELDS

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ("u", "delta", "k_gamma")
# P02 PDE-vs-Fourier budgets (config/convergence.yaml tolerances.pde) and their 1 % "small" level.
PDE_BUDGET = (1e-4, 1e-3, 2.5e-2)
GAP_FLOOR = tuple(0.01 * b for b in PDE_BUDGET)
# Joint refinement ladder: (nx, nv, steps) = (80, 40, 32) * 2^k + (1, 1, 0).
LEVELS = [(80 * 2**k + 1, 40 * 2**k + 1, 32 * 2**k) for k in range(5)]
BASE = 3  # index of the base level used for the one-axis-at-a-time studies
BUMPS = (4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4, 1.25e-4, 6.25e-5, 3.125e-5)
P02_CASES = (
    # (id, kappa, theta, sigma, rho, r, x, nu, tau, strike) from config/convergence.yaml
    ("pilot-atm", 1.32, 0.075, 0.22, -0.45, 0.024, 0.021, 0.061, 0.31, 47.0),
    ("pilot-wing", 2.48, 0.12, 0.32, -0.81, 0.011, -0.185, 0.115, 0.68, 125.0),
    ("pilot-short", 1.66, 0.05, 0.39, -0.64, 0.037, -0.009, 0.022, 0.039, 61.0),
    ("pilot-feller", 0.77, 0.046, 0.69, -0.54, 0.046, -0.073, 0.045, 0.57, 81.0),
    ("confirm-atm", 1.82, 0.058, 0.21, -0.74, 0.039, -0.027, 0.049, 0.34, 72.0),
    ("confirm-wing", 2.19, 0.095, 0.28, -0.38, 0.016, -0.211, 0.086, 0.62, 95.0),
    ("confirm-itm", 1.44, 0.11, 0.35, -0.59, 0.052, 0.231, 0.097, 0.47, 114.0),
    ("confirm-high-var", 2.52, 0.143, 0.31, -0.28, 0.028, 0.038, 0.319, 0.73, 53.0),
    ("confirm-short", 1.48, 0.052, 0.36, -0.67, 0.036, 0.012, 0.019, 0.03, 69.0),
    ("confirm-feller", 0.81, 0.035, 0.74, -0.57, 0.042, -0.091, 0.033, 0.53, 83.0),
)
NAMED_VALIDATION = ("validation-headline-v008-s01-x051",)


# ---------------------------------------------------------------------------------------------
# Stretched-grid ADI
# ---------------------------------------------------------------------------------------------


def x_grid(xmax: float, n: int, beta: float) -> np.ndarray:
    """Odd-size grid on [-xmax, xmax] with a node at 0; beta > 0 clusters nodes around x = 0."""
    xi = np.linspace(-1.0, 1.0, n)
    return xmax * xi if beta == 0 else xmax * np.sinh(beta * xi) / math.sinh(beta)


def v_grid(vmax: float, n: int, beta: float) -> np.ndarray:
    """Grid on [0, vmax]; beta > 0 clusters nodes at nu = 0."""
    z = np.linspace(0.0, 1.0, n)
    return vmax * z if beta == 0 else vmax * np.sinh(beta * z) / math.sinh(beta)


def extend_grid(g: np.ndarray, new_max: float, growth: float = 1.08) -> np.ndarray:
    """Append nodes above g[-1] up to new_max, each cell ``growth`` times the previous one."""
    nodes = list(g)
    step = g[-1] - g[-2]
    while nodes[-1] < new_max:
        step *= growth
        nodes.append(min(nodes[-1] + step, new_max))
    if len(nodes) > 1 and new_max - nodes[-2] < 0.5 * step:  # avoid a tiny last cell
        nodes.pop(-2)
    return np.array(nodes)


def derivative_matrices(
    g: np.ndarray, one_sided: bool = False
) -> tuple[sparse.csc_matrix, sparse.csc_matrix]:
    """Second-order three-point first and second derivatives on a non-uniform grid.

    End rows are zero (the PDE treats those boundaries separately), except that ``one_sided``
    gives the first derivative three-point one-sided stencils at both ends, which the degenerate
    variance edge needs: there the drift kappa (theta - nu) is the only transport term.
    """
    n = len(g)
    h = np.diff(g)
    a, b = h[:-1], h[1:]
    i = np.arange(1, n - 1)
    rows = np.r_[i, i, i]
    cols = np.r_[i - 1, i, i + 1]
    first = sparse.csc_matrix(
        (np.r_[-b / (a * (a + b)), (b - a) / (a * b), a / (b * (a + b))], (rows, cols)),
        shape=(n, n),
    ).tolil()
    second = sparse.csc_matrix(
        (np.r_[2 / (a * (a + b)), -2 / (a * b), 2 / (b * (a + b))], (rows, cols)), shape=(n, n)
    )
    if one_sided:
        h1, h2 = h[0], h[1]
        first[0, 0] = -(2 * h1 + h2) / (h1 * (h1 + h2))
        first[0, 1] = (h1 + h2) / (h1 * h2)
        first[0, 2] = -h1 / (h2 * (h1 + h2))
        h1, h2 = h[-1], h[-2]
        first[n - 1, n - 1] = (2 * h1 + h2) / (h1 * (h1 + h2))
        first[n - 1, n - 2] = -(h1 + h2) / (h1 * h2)
        first[n - 1, n - 3] = h1 / (h2 * (h1 + h2))
    return first.tocsc(), second.tocsc()


def cell_average_payoff(x: np.ndarray) -> np.ndarray:
    """Exact average of max(e^x - 1, 0) over each node's control cell (midpoint to midpoint)."""
    lo, hi = np.empty(len(x)), np.empty(len(x))
    lo[0], hi[-1] = x[0], x[-1]
    lo[1:] = 0.5 * (x[1:] + x[:-1])
    hi[:-1] = lo[1:]

    def primitive(a: np.ndarray) -> np.ndarray:
        return np.where(a > 0, np.expm1(a) - a, 0.0)

    return (primitive(hi) - primitive(lo)) / (hi - lo)


@dataclass(frozen=True)
class Grid:
    nx: int
    nv: int
    steps: int
    xmax: float = 1.6
    vmax: float = 0.8
    beta_x: float = 3.0
    beta_v: float = 3.0
    # Extend the domain beyond xmax and vmax with smoothly growing cells, leaving every inner
    # node untouched, so the change in the answer is the domain effect alone.
    extend_x: float | None = None
    extend_v: float | None = None


def stretched_solve(p: Point, g: Grid, theta: float = 1.0 / 3.0) -> tuple[float, float, float]:
    """Return u, Delta and KΓ at the query from one stretched-grid mCS-ADI solve."""
    x, v = x_grid(g.xmax, g.nx, g.beta_x), v_grid(g.vmax, g.nv, g.beta_v)
    if g.extend_x is not None:
        added = extend_grid(x, g.extend_x)[len(x) :]
        x = np.r_[-added[::-1], x, added]
    if g.extend_v is not None:
        v = extend_grid(v, g.extend_v)
    nx, nv = len(x), len(v)
    dx1, dx2 = derivative_matrices(x)
    dv1, dv2 = derivative_matrices(v, one_sided=True)
    var = sparse.diags(v)
    interior = sparse.diags(np.r_[0.0, np.ones(nx - 2), 0.0])
    lap_x = (
        sparse.kron(var / 2, dx2, format="csc")
        + sparse.kron(sparse.diags(p.r - v / 2), dx1, format="csc")
        - p.r * sparse.kron(sparse.eye(nv), interior, format="csc")
    )
    lap_v = sparse.kron(
        (p.sigma**2 / 2) * var @ dv2 + sparse.diags(p.kappa * (p.theta - v)) @ dv1,
        interior,
        format="csc",
    )
    mixed = p.rho * p.sigma * sparse.kron(var @ dv1, dx1, format="csc")
    full = lap_x + lap_v + mixed

    value = np.tile(cell_average_payoff(x), nv)
    size = nx * nv
    # lap_v couples nodes a stride nx apart. Solving in v-major order makes it block tridiagonal.
    perm = np.arange(size).reshape(nv, nx).T.ravel()
    dt = p.tau / g.steps
    step = theta * dt
    identity = sparse.eye(size, format="csc")
    lu_x = splu((identity - step * lap_x).tocsc(), permc_spec="NATURAL")
    lu_v = splu((identity - step * lap_v).tocsc()[perm][:, perm].tocsc(), permc_spec="NATURAL")

    def solve_v(rhs: np.ndarray) -> np.ndarray:
        out = np.empty_like(rhs)
        out[perm] = lu_v.solve(rhs[perm])
        return out

    for n in range(1, g.steps + 1):
        correction_x = step * (lap_x @ value)
        correction_v = step * (lap_v @ value)
        predictor = value + dt * (full @ value)
        predictor[nx - 1 :: nx] = math.exp(x[-1]) - math.exp(-p.r * n * dt)
        first_pass = solve_v(lu_x.solve(predictor - correction_x) - correction_v)
        change = first_pass - value
        corrected = predictor + step * (mixed @ change) + (0.5 - theta) * dt * (full @ change)
        value = solve_v(lu_x.solve(corrected - correction_x) - correction_v)

    surface = RectBivariateSpline(v, x, value.reshape(nv, nx))
    slope = float(surface.ev(p.nu, p.x, dy=1))
    values = (
        float(surface.ev(p.nu, p.x)),
        math.exp(-p.x) * slope,
        math.exp(-2 * p.x) * (float(surface.ev(p.nu, p.x, dy=2)) - slope),
    )
    if not all(math.isfinite(w) for w in values):
        raise ArithmeticError(f"{p.point_id}: nonfinite stretched-PDE estimates {values}")
    return values


# ---------------------------------------------------------------------------------------------
# Points
# ---------------------------------------------------------------------------------------------


@dataclass
class Case:
    point_id: str
    source: str  # p02, p03, a02-near-money, a02-other-failure
    group: str  # stress | ordinary
    full: bool  # run the k = 4 level and the full one-axis sequences
    inputs: dict[str, float]
    audit: dict[str, Any] = field(default_factory=dict)

    def point(self) -> Point:
        return Point(point_id=self.point_id, case_id="b02", **self.inputs)


def _inputs(row: Sequence[float]) -> dict[str, float]:
    return {name: float(value) for name, value in zip(PHYSICAL_FIELDS, row, strict=True)}


def build_cases(store: Path, labels: Path, include_all_audit_failures: bool) -> list[Case]:
    suite = load_validation(store)
    diagnostics: dict[str, Any] = {}

    def lookup(point_id: str, grid: str) -> dict[str, float]:
        # IDs are '<split>-<grid>-v<vector>-s<state>-x<strike>' (frozen.py _ID_FORMAT).
        head, tail = point_id.rsplit("-v", 1)
        vector, state, strike = (
            int(part[1:]) if i else int(part) for i, part in enumerate(tail.split("-"))
        )
        if grid in ("headline", "dense_strike"):
            array = suite.headline.points if grid == "headline" else suite.dense_strike.points
        else:
            if grid not in diagnostics:
                diagnostics[grid] = load_diagnostic(store, grid).points
            array = diagnostics[grid]
        assert head.endswith(grid), (point_id, grid)
        return _inputs(array[vector, state, strike])

    cases = [
        Case(
            name,
            "p02",
            "stress" if name.endswith(("short", "feller")) else "ordinary",
            True,
            _inputs((k, th, s, rho, r, x, nu, tau, strike)),
        )
        for name, k, th, s, rho, r, x, nu, tau, strike in P02_CASES
    ]
    audit = pl.concat([pl.read_parquet(f) for f in sorted((labels / "audit").glob("*.parquet"))])
    for point_id in NAMED_VALIDATION:
        row = audit.filter(pl.col("point_id") == point_id)
        grid = "headline"
        cases.append(
            Case(
                point_id,
                "p03",
                "stress",
                True,
                lookup(point_id, grid),
                row.row(0, named=True) if row.height else {},
            )
        )
    seen = {c.point_id for c in cases}
    for row in audit.sort("point_id").iter_rows(named=True):
        if row["point_id"] in seen:
            continue
        strata = str(row["strata"]).split(",")
        near = abs(row["x"]) <= 0.2 and ("short_maturity" in strata or "feller_failing" in strata)
        failed = any(row[f"audit_status_{o}"] != "accepted" for o in OUTPUTS)
        if not (near or (include_all_audit_failures and failed)):
            continue
        group = "stress" if near else "ordinary"
        source = "a02-near-money" if near else "a02-other-failure"
        cases.append(
            Case(row["point_id"], source, group, False, lookup(row["point_id"], row["grid"]), row)
        )
    return cases


# ---------------------------------------------------------------------------------------------
# One point: label, bump ladder, refinement studies, verdict
# ---------------------------------------------------------------------------------------------


def _timed(p: Point, g: Grid) -> dict[str, Any]:
    t0 = time.perf_counter()
    values = stretched_solve(p, g)
    return {
        "nx": g.nx,
        "nv": g.nv,
        "steps": g.steps,
        "xmax": g.xmax,
        "vmax": g.vmax,
        "beta_x": g.beta_x,
        "beta_v": g.beta_v,
        "values": list(values),
        "seconds": round(time.perf_counter() - t0, 2),
    }


def exact(p: Point, settings: FourierSettings | None = None) -> tuple[float, float, float]:
    """Fourier u, Delta, KΓ at a positive-time query, where none of them is undefined."""
    values = fourier(p) if settings is None else fourier(p, settings)
    assert values.delta is not None and values.k_gamma is not None
    return values.u, values.delta, values.k_gamma


def bump_ladder(case: Case, with_quantlib: bool) -> dict[str, Any]:
    """Centered physical-spot Delta and KΓ against the analytic Fourier value, per bump size."""
    p = case.point()
    row = np.array([[p.model_dump()[f] for f in PHYSICAL_FIELDS]], dtype=float)
    label = exact(p)
    spot = p.strike * math.exp(p.x)
    shifts = np.array(
        [[math.log((spot + s * f * spot) / p.strike) for f in BUMPS for s in (-1, 1)]]
    )
    base, bumped = fourier_batch(row, FourierSettings(), shifts)
    out: list[dict[str, Any]] = []
    for i, fraction in enumerate(BUMPS):
        h = fraction * spot
        low, high = p.strike * bumped[0, 2 * i], p.strike * bumped[0, 2 * i + 1]
        mid = p.strike * base[0, 0]
        entry: dict[str, Any] = {
            "bump": fraction,
            "fourier_delta_error": (high - low) / (2 * h) - label[1],
            "fourier_kgamma_error": p.strike * (high - 2 * mid + low) / h**2 - label[2],
        }
        if with_quantlib:
            q = [
                p.strike
                * quantlib_price(p.model_copy(update={"x": math.log((spot + s * h) / p.strike)}))
                for s in (-1, 0, 1)
            ]
            entry["quantlib_delta_error"] = (q[2] - q[0]) / (2 * h) - label[1]
            entry["quantlib_kgamma_error"] = p.strike * (q[2] - 2 * q[1] + q[0]) / h**2 - label[2]
        out.append(entry)
    return {"label": list(label), "bumps": out}


def run_case(case: Case) -> dict[str, Any]:
    p = case.point()
    label = list(exact(p))
    ultra = list(exact(p, FourierSettings(cutoff=4096, nodes=262144)))
    last = 5 if case.full else 4
    joint = [_timed(p, Grid(*LEVELS[k])) for k in range(last)]
    base = Grid(*LEVELS[BASE])
    independent: dict[str, list[dict[str, Any]]] = {"x": [], "v": [], "time": [], "domain": []}
    # Each axis is refined alone, the other two held at the base level. Full cases run the whole
    # sequence below the base, the others only the base itself (copied from the joint ladder).
    for k in range(BASE) if case.full else ():
        independent["x"].append(_timed(p, Grid(LEVELS[k][0], base.nv, base.steps)))
        independent["v"].append(_timed(p, Grid(base.nx, LEVELS[k][1], base.steps)))
        independent["time"].append(_timed(p, Grid(base.nx, base.nv, LEVELS[k][2])))
    for axis in ("x", "v", "time"):
        independent[axis].append(joint[BASE])
    independent["x"].append(_timed(p, Grid(LEVELS[4][0], base.nv, base.steps)))
    independent["v"].append(_timed(p, Grid(base.nx, LEVELS[4][1], base.steps)))
    independent["time"].append(_timed(p, Grid(base.nx, base.nv, LEVELS[4][2])))
    independent["domain"].append(_timed(p, Grid(*LEVELS[BASE], extend_x=2.4, extend_v=1.2)))
    stretch = (
        [_timed(p, Grid(base.nx, base.nv, base.steps, beta_x=b, beta_v=b)) for b in (0.0, 2.0, 4.0)]
        if case.full
        else []
    )
    result: dict[str, Any] = {
        "point_id": case.point_id,
        "source": case.source,
        "group": case.group,
        "inputs": case.inputs,
        "feller_margin": 2 * p.kappa * p.theta - p.sigma**2,
        "label_fourier": label,
        "label_vs_ultra_fourier": [a - b for a, b in zip(label, ultra, strict=True)],
        "joint": joint,
        "independent": independent,
        "stretch_strength": stretch,
        "bump_ladder": bump_ladder(case, with_quantlib=case.full),
        "a02_audit": {k: v for k, v in case.audit.items() if k != "audit_engine"},
    }
    result["analysis"] = analyse(result)
    return result


def _label_bound(gaps: list[float]) -> float:
    """|Richardson-extrapolated gap| plus the extrapolation's own error.

    The second term is the change between the extrapolations from the last two level pairs. The
    extrapolated gap alone is the best estimate of the label error; the sum is the conservative one.
    """
    ext = [gaps[k] + (gaps[k] - gaps[k - 1]) / 3.0 for k in (len(gaps) - 2, len(gaps) - 1)]
    return abs(ext[1]) + abs(ext[1] - ext[0])


def analyse(r: dict[str, Any]) -> dict[str, Any]:
    """Richardson analysis of the joint ladder and the P02-style would-be status."""
    label = r["label_fourier"]
    joint = [np.array(level["values"]) for level in r["joint"]]
    out: dict[str, Any] = {}
    changes = {
        axis: np.array(levels[-1]["values"]) - np.array(levels[-2]["values"])
        for axis, levels in r["independent"].items()
        if axis != "domain" and len(levels) >= 2
    }
    base_value = joint[BASE]
    changes["domain"] = np.array(r["independent"]["domain"][0]["values"]) - base_value
    for o, name in enumerate(OUTPUTS):
        series = [float(v[o]) for v in joint]
        gaps = [s - label[o] for s in series]
        d_last = series[-1] - series[-2]
        d_prev = series[-2] - series[-3]
        ratio = d_prev / d_last if d_last != 0 else math.nan
        extrapolated = series[-1] + d_last / 3.0
        uncertainty = abs(d_last) / 3.0
        gap_ext = extrapolated - label[o]
        asymptotic = 2.5 <= ratio <= 6.0
        small = abs(gap_ext) <= max(uncertainty, GAP_FLOOR[o])
        if not asymptotic:
            verdict = "INCONCLUSIVE"
        else:
            verdict = "PDE_ERROR" if small else "LABEL_SUSPECT"
        worst = max(
            abs(gaps[-1]),
            max(abs(float(c[o])) for c in changes.values()),
        )
        entry = {
            "gaps_by_level": gaps,
            "ratio_last": ratio,
            "extrapolated_gap": gap_ext,
            "label_error_bound": _label_bound(gaps),
            "detection_threshold": abs(d_last),
            "richardson_uncertainty": uncertainty,
            "finest_gap": gaps[-1],
            "finest_gap_over_budget": abs(gaps[-1]) / PDE_BUDGET[o],
            "p02_style_worst": worst,
            "p02_style_would_be_status": "accepted" if worst <= PDE_BUDGET[o] else "unresolved",
            "verdict": verdict,
            "one_axis_changes": {axis: float(c[o]) for axis, c in changes.items()},
        }
        audit = r["a02_audit"]
        if audit:
            entry["a02_audit_status"] = audit.get(f"audit_status_{name}")
            entry["a02_uniform_pde_agreement"] = audit.get(f"pde_agreement_{name}")
            entry["a02_uniform_pde_space_change"] = audit.get(f"pde_space_{name}")
        out[name] = entry
    return out


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else math.nan


def summarize(raw: Path, fig3: Path | None) -> dict[str, Any]:
    """Group the per-point analysis into the numbers the findings document quotes."""
    results = json.loads(raw.read_text(encoding="utf-8"))["results"]
    # Re-derive every stored quantity that depends on the verdict rule, so a raw file written by
    # an earlier rule (|gap| <= 3 x uncertainty) is re-judged by the current one without re-running.
    for r in results:
        for o, name in enumerate(OUTPUTS):
            a = r["analysis"][name]
            unc = a["richardson_uncertainty"]
            a["label_error_bound"] = _label_bound(a["gaps_by_level"])
            a["detection_threshold"] = 3 * unc
            if 2.5 <= a["ratio_last"] <= 6.0:
                small = abs(a["extrapolated_gap"]) <= max(unc, GAP_FLOOR[o])
                a["verdict"] = "PDE_ERROR" if small else "LABEL_SUSPECT"
            else:
                a["verdict"] = "INCONCLUSIVE"
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        tau, fm = r["inputs"]["tau"], r["feller_margin"]
        near = abs(r["inputs"]["x"]) <= 0.2
        keys = [f"{r['source']}"]
        if r["source"].startswith("a02") or r["source"] == "p03":
            keys += [f"tau<=0.05 & |x|<=0.2: {near and tau <= 0.05}", f"feller_failing: {fm <= 0}"]
        for key in keys:
            groups.setdefault(key, []).append(r)
    out: dict[str, Any] = {"groups": {}, "points": len(results)}
    near_money = [r for r in results if r["source"] == "a02-near-money"]
    out["label_error_bound_headline"] = {
        scope: {
            name: {
                "extrapolated_gap_max": max(
                    abs(r["analysis"][name]["extrapolated_gap"]) for r in rows
                ),
                "max": max(r["analysis"][name]["label_error_bound"] for r in rows),
                "median": _percentile([r["analysis"][name]["label_error_bound"] for r in rows], 50),
                "detection_threshold_median": _percentile(
                    [r["analysis"][name]["detection_threshold"] for r in rows], 50
                ),
                "detection_threshold_max": max(
                    r["analysis"][name]["detection_threshold"] for r in rows
                ),
            }
            for name in OUTPUTS
        }
        for scope, rows in (("near_money_audit_46", near_money), ("all_99", results))
    }
    for key, rows in sorted(groups.items()):
        entry: dict[str, Any] = {"points": len(rows)}
        for o, name in enumerate(OUTPUTS):
            a = [r["analysis"][name] for r in rows]
            gaps = [abs(x["finest_gap"]) for x in a]
            audit_fail = [x for x in a if x.get("a02_audit_status") not in (None, "accepted")]
            entry[name] = {
                "verdicts": {
                    v: sum(1 for x in a if x["verdict"] == v)
                    for v in ("PDE_ERROR", "LABEL_SUSPECT", "INCONCLUSIVE")
                },
                "finest_gap_median": _percentile(gaps, 50),
                "finest_gap_p95": _percentile(gaps, 95),
                "finest_gap_max": max(gaps),
                "finest_within_p02_budget": sum(1 for g in gaps if g <= PDE_BUDGET[o]),
                "extrapolated_gap_max": max(abs(x["extrapolated_gap"]) for x in a),
                "ratio_last_median": _percentile([x["ratio_last"] for x in a], 50),
                "stretched_would_be_accepted": sum(
                    1 for x in a if x["p02_style_would_be_status"] == "accepted"
                ),
                "p02_style_worst_p95": _percentile([x["p02_style_worst"] for x in a], 95),
                "p02_style_worst_max": max(x["p02_style_worst"] for x in a),
                "a02_audit_unresolved": len(audit_fail),
                "a02_audit_unresolved_now_within_budget": sum(
                    1 for x in audit_fail if x["p02_style_would_be_status"] == "accepted"
                ),
                "uniform_pde_gap_median_of_audit_unresolved": _percentile(
                    [abs(x["a02_uniform_pde_agreement"]) for x in audit_fail], 50
                ),
            }
        entry["label_vs_ultra_fourier_max"] = max(
            abs(v) for r in rows for v in r["label_vs_ultra_fourier"]
        )
        groups_out = out["groups"]
        groups_out[key] = entry
    out["label_suspects"] = [
        {
            "point_id": r["point_id"],
            "outputs": [o for o in OUTPUTS if r["analysis"][o]["verdict"] == "LABEL_SUSPECT"],
        }
        for r in results
        if any(r["analysis"][o]["verdict"] == "LABEL_SUSPECT" for o in OUTPUTS)
    ]
    out["inconclusive"] = [
        {
            "point_id": r["point_id"],
            "outputs": [o for o in OUTPUTS if r["analysis"][o]["verdict"] == "INCONCLUSIVE"],
        }
        for r in results
        if any(r["analysis"][o]["verdict"] == "INCONCLUSIVE" for o in OUTPUTS)
    ]
    out["points_detail"] = results
    if fig3 is not None:
        figure = json.loads(fig3.read_text(encoding="utf-8"))
        for entry in figure["digitized"].values():  # raw polyline vertices are not evidence
            entry.pop("vertices_x", None)
            entry.pop("vertices_y", None)
        out["fig3"] = figure
    out["task"] = "B02"
    out["note"] = "Evidence only. No label status, floor or gate is changed by this file."
    out["settings"] = {
        "levels_nx_nv_steps": LEVELS,
        "stretch_beta": [3.0, 3.0],
        "domain": [1.6, 0.8],
        "domain_check_extended_to": [2.4, 1.2],
        "p02_pde_budget": PDE_BUDGET,
        "gap_floor_small": GAP_FLOOR,
        "verdict_rule": (
            "ratio of the last two level changes in [2.5, 6] and |Richardson-extrapolated PDE - "
            "Fourier| <= max(|d_last|/3, 1% of the P02 budget): PDE_ERROR; same ratio but larger: "
            "LABEL_SUSPECT; ratio outside: INCONCLUSIVE. The rule cannot see a label error "
            "smaller than about |d_last| (detection_threshold)."
        ),
        "label_error_bound": "|extrapolated gap| + |change between the last two extrapolations|",
        "rounding": "6 significant digits",
    }
    return _round(out)


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return float(f"{value:.6g}") if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_round(v) for v in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="solve every case and write the raw JSON")
    run.add_argument("--store", type=Path, default=ROOT / "data/p03_frozen")
    run.add_argument("--labels", type=Path, default=ROOT / "data/a02_labels")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--workers", type=int, default=2, choices=(1, 2))
    run.add_argument("--limit", type=int, default=0, help="only the first N cases (smoke test)")
    run.add_argument(
        "--no-other-failures",
        action="store_true",
        help="skip audit failures outside the near-money short/Feller sets",
    )
    agg = sub.add_parser("summarize", help="group a raw run into the findings' numbers")
    agg.add_argument("--raw", type=Path, required=True)
    agg.add_argument("--fig3", type=Path, default=None, help="merge probe_fig3_fit.py output")
    agg.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "summarize":
        args.out.write_text(json.dumps(summarize(args.raw, args.fig3)), encoding="utf-8")
        return
    cases = build_cases(args.store, args.labels, not args.no_other_failures)
    if args.limit:
        cases = cases[: args.limit]
    print(f"{len(cases)} cases", flush=True)
    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    context = multiprocessing.get_context("spawn")
    with context.Pool(args.workers) as pool:
        for i, result in enumerate(pool.imap(run_case, cases), start=1):
            results.append(result)
            print(
                f"[{i}/{len(cases)}] {result['point_id']} {time.perf_counter() - t0:.0f}s",
                flush=True,
            )
            args.out.write_text(json.dumps({"results": results}, indent=1), encoding="utf-8")
    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
