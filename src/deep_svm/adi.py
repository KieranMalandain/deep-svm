"""Independent modified Craig–Sneyd ADI PDE, promoted unchanged from the P02 probe (A02).

`scripts/probe_convergence.py` is never imported (REPO_BUILD_GUIDE §4.1), so the audit needs its
own copy. The numerical recipe is identical; tests/test_adi.py replays a recorded P02 pilot solve
to hold the two together. The PDE is slow, so it is used only on the stratified audit (Q-02).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import sparse
from scipy.interpolate import RectBivariateSpline
from scipy.sparse.linalg import splu

from deep_svm.reference import Point, Values


def derivatives(size: int, step: float, variance: bool = False) -> tuple[Any, Any]:
    """One-sided variance derivatives keep the degenerate equation at zero in the system."""
    first = sparse.diags((-0.5, 0.5), (-1, 1), shape=(size, size)).tolil()
    second = sparse.diags((1.0, -2.0, 1.0), (-1, 0, 1), shape=(size, size)).tolil()
    for j in (0, size - 1):
        first[j, :] = 0
        second[j, :] = 0
    if variance:
        first[0, 0], first[0, 1] = -1, 1
        first[-1, -2], first[-1, -1] = -1, 1
    return first.tocsc() / step, second.tocsc() / step**2


def solve(p: Point, space: list[float], steps: int, domain: list[float]) -> Values:
    """Solve the physical log-spot/variance PDE; return u, Delta and KΓ at the query."""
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
    values = Values(
        float(surface.ev(p.nu, p.x)),
        math.exp(-p.x) * slope,
        math.exp(-2 * p.x) * (float(surface.ev(p.nu, p.x, dy=2)) - slope),
    )
    if any(value is not None and not math.isfinite(value) for value in values):
        raise ArithmeticError(f"{p.point_id}: nonfinite PDE estimates {values}")
    return values
