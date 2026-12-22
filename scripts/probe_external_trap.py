"""B12: does payoff + c_b, with no network and no fitted number, reproduce external DeepSVM errors?

Lara Rangel and Vazquez Mendoza (arXiv 2610.19254v1, Appendix E.6, Table 18) reimplemented DeepSVM
on a wider domain and report price, Delta, K*Gamma and u_nu MAE against a Heston oracle. Our B03 and
B05 reading is that the Eq. 10 loss omits the payoff's strike source. u = payoff + c_b, with
c_b = r int_0^tau (u_x - u) ds on the true solution, is then the full-space solution of the
pointwise-residual problem. On a finite domain with no condition at the nu edges it is one of many
near-zero-loss solutions, not the only one, and being only C1 at the strike it can be approached by
a smooth network but not attained. This script scores that function (and the bare payoff) on their
domain, and, post hoc after review, other wrong functions that show how much the match can tell
apart. The domain, metric and criteria are fixed by
docs/campaigns/2026-12-phase-b/tasks/B12.md and are constants below. Nothing here trains, and
``sealed_inputs`` is never opened.

Method. With w = u_x - u = e^{-rs} Q(S_s > K), c_b = r int_0^tau w ds and every derivative of
c_b is the integral of the same derivative of w. w, w_x, w_xx and w_nu have half-shift Fourier
forms on the nodes of ``deep_svm.reference.fourier``. The s integral is Gauss-Legendre in log s:
B05's s = tau t^2 rule is enough for the price at x = 0 but not for K*Gamma at small nonzero |x|,
whose integrand peaks at s ~ x^2/(3 nu). Below s0 = 2e-4 the Fourier integral needs a very long
cutoff, so w is replaced there by its Black-Scholes short-time limit; the ``checks`` stage measures
what that costs. The reference price, Delta and K*Gamma are ``deep_svm.reference.fourier`` itself;
u_nu comes from the kernel and is checked against finite differences of that pricer.

Reproduce from the worktree root (3 worker processes, one thread each)::

    OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run python scripts/probe_external_trap.py all

Per-point arrays go to ``data/b12_eval/`` (gitignored); the evidence JSON is committed.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deep_svm.pde import boundary_target
from deep_svm.reference import FourierSettings, Point, fourier, quantlib_price

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/b12_eval"
EVIDENCE = ROOT / "docs/campaigns/2026-12-phase-b/results/B12_evidence.json"

# Fixed in advance by the task specification.
DOMAIN = {
    "tau": (0.0, 5.0),
    "x": (-2.0, 2.0),
    "nu": (0.1, 1.0),
    "r": (0.0, 0.2),
    "rho": (-0.9, 0.1),
    "kappa": (0.5, 3.0),
    "theta": (0.01, 1.0),
    "sigma": (0.1, 1.0),
}
TABLE_18 = {"u": 0.1258, "delta": 0.2073, "k_gamma": 0.376, "u_nu": 0.0567}
TABLE_18_STD = {"u": 0.0004, "delta": 0.0003, "k_gamma": 0.002, "u_nu": 0.0004}
TOLERANCE = 0.10
OUT = ("u", "delta", "k_gamma", "u_nu")
SEEDS = (0, 1, 2, 3, 4)
N_POINTS = 10_000
WORKERS = 3

H = 0.125  # midpoint step in t; the pole at t = +-i/2 makes the error about exp(-pi/H)
CUTOFFS = 32.0 * 2.0 ** np.arange(10)  # 32 ... 16384
S0 = 2e-4
S_MIN = 1e-12
N_HIGH = 48
LOW_PANELS = 8


def panel(seed: int, n: int = N_POINTS) -> np.ndarray:
    """Independent uniform draws, columns in DOMAIN order. Feller-failing rows are kept."""
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(lo, hi, n) for lo, hi in DOMAIN.values()])


def _riccati(
    s: np.ndarray, t: np.ndarray, p: dict[str, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z, the constant term C and the nu loading B, exactly as ``reference.fourier`` forms them."""
    z, q = 0.5 + 1j * t, 0.25 + t * t
    s2 = p["sigma"] ** 2
    b = p["kappa"] - p["rho"] * p["sigma"] * z
    d = np.sqrt(b * b + s2 * q)
    h = -q / (b + d)
    a = -np.expm1(-d * s)
    w = h * a / (2 * d)
    v = s2 * w
    log_ratio = (
        0.5 * np.log1p(v.real * (2 + v.real) + v.imag**2) + 1j * np.arctan2(v.imag, 1 + v.real)
    ) / s2
    return z, p["kappa"] * p["theta"] * (h * s - 2 * log_ratio), -q * a / (2 * d * (1 + v))


def _cutoffs(s: np.ndarray, p: dict[str, float]) -> np.ndarray:
    """Smallest cutoff at which |exp(C + nu B)| has fallen below e^-34, one per maturity."""
    _, c, load = _riccati(s[:, None], CUTOFFS[None, :], p)
    small = (c + p["nu"] * load).real < -34.0
    if not small.any(axis=1).all():
        raise ArithmeticError(f"Fourier tail not reached at {CUTOFFS[-1]} for {p}")
    return CUTOFFS[small.argmax(axis=1)]


def _moment(s: float, cutoff: float, p: dict[str, float]) -> tuple[np.ndarray, ...]:
    t = (np.arange(int(cutoff / H)) + 0.5) * H
    z, c, load = _riccati(np.array(s), t, p)
    return z, np.exp(z * (p["x"] + p["r"] * s) + c + p["nu"] * load), load


def _w_fourier(s: np.ndarray, p: dict[str, float]) -> np.ndarray:
    """Rows w, w_x, w_xx, w_nu at each maturity in ``s``."""
    out = np.empty((4, s.size))
    for i, (si, cut) in enumerate(zip(s, _cutoffs(s, p), strict=True)):
        z, m, load = _moment(float(si), float(cut), p)
        m_z = m / z
        scale = math.exp(-p["r"] * si) * H / math.pi
        out[:, i] = (
            scale * m_z.real.sum(),
            scale * m.real.sum(),
            scale * (z.real @ m.real - z.imag @ m.imag),
            scale * (m_z.real @ load.real - m_z.imag @ load.imag),
        )
    return out


def _w_short(s: np.ndarray, p: dict[str, float]) -> np.ndarray:
    """Black-Scholes limit of the same four rows, with total variance nu*s."""
    sd = np.sqrt(p["nu"] * s)
    d2 = (p["x"] + p["r"] * s - 0.5 * p["nu"] * s) / sd
    disc = np.exp(-p["r"] * s)
    phi = np.exp(-0.5 * d2 * d2) / math.sqrt(2 * math.pi)
    cdf = np.array([0.5 * math.erfc(-v / math.sqrt(2)) for v in d2])
    dd2 = -(p["x"] + p["r"] * s) / (2 * p["nu"] * sd) - sd / (4 * p["nu"])
    return np.stack([disc * cdf, disc * phi / sd, -disc * phi * d2 / sd**2, disc * phi * dd2])


_GL: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _log_nodes(lo: float, hi: float, n: int, panels: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre in log s; returns s and the ds weights."""
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    t, w = _GL[n]
    edges = np.linspace(math.log(lo), math.log(hi), panels + 1)
    half = 0.5 * np.diff(edges)[:, None]
    s = np.exp(edges[:-1, None] + half * (t[None, :] + 1.0)).ravel()
    return s, (half * w[None, :]).ravel() * s


def c_b(
    p: dict[str, float], n_high: int = N_HIGH, s0: float = S0, low_panels: int = LOW_PANELS
) -> np.ndarray:
    """c_b and its x, xx and nu derivatives at one point."""
    s, ds = _log_nodes(S_MIN, min(s0, p["tau"]), 16, low_panels)
    total = _w_short(s, p) @ ds
    if p["tau"] > s0:
        s, ds = _log_nodes(s0, p["tau"], n_high, 1)
        total += _w_fourier(s, p) @ ds
    return p["r"] * total


def trap_values(p: dict[str, float], c: np.ndarray) -> list[float]:
    """price, Delta, K*Gamma, u_nu of payoff + c_b. The payoff adds nothing to K*Gamma off x=0."""
    x = p["x"]
    return [
        max(math.expm1(x), 0.0) + c[0],
        float(x > 0) + math.exp(-x) * c[1],
        math.exp(-2 * x) * (c[2] - c[1]),
        c[3],
    ]


def _params(row: np.ndarray) -> dict[str, float]:
    return {k: float(v) for k, v in zip(DOMAIN, row, strict=True)}


def _point(p: dict[str, float]) -> Point:
    return Point(point_id="b12", case_id="b12", strike=1.0, **p)


def u_nu_reference(p: dict[str, float]) -> float:
    s = np.array([p["tau"]])
    z, m, load = _moment(p["tau"], float(_cutoffs(s, p)[0]), p)
    q = (z * z.conj()).real
    return float(-math.exp(-p["r"] * p["tau"]) * H / math.pi * ((m * load).real / q).sum())


def score_row(row: np.ndarray) -> list[float]:
    """Reference, trap and bare payoff (price, Delta, K*Gamma, u_nu each), then c_b."""
    p = _params(row)
    ref = fourier(_point(p))
    assert ref.delta is not None and ref.k_gamma is not None
    c = c_b(p)
    return [
        ref.u, ref.delta, ref.k_gamma, u_nu_reference(p),
        *trap_values(p, c),
        max(math.expm1(p["x"]), 0.0), float(p["x"] > 0), 0.0, 0.0,
        c[0],
    ]  # fmt: skip


def cmd_panels(pool: Any) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        start = time.time()
        rows = panel(seed)
        out = np.array(pool.map(score_row, list(rows), chunksize=50))
        if not np.isfinite(out).all():
            raise ArithmeticError(f"panel {seed}: nonfinite values")
        np.save(RAW / f"panel_{seed}.npy", np.column_stack([rows, out]))
        print(f"panel {seed}: {time.time() - start:.0f} s", flush=True)


# --------------------------------------------------------------------------------- checks


def _fine_reference(row: np.ndarray) -> list[float]:
    p = _params(row)
    a = fourier(_point(p))
    b = fourier(_point(p), FourierSettings(cutoff=8192, nodes=262144))
    assert a.delta is not None and a.k_gamma is not None
    assert b.delta is not None and b.k_gamma is not None
    h = 1e-4
    up = fourier(_point({**p, "nu": p["nu"] + h})).u
    dn = fourier(_point({**p, "nu": p["nu"] - h})).u
    return [
        abs(a.u - b.u),
        abs(a.delta - b.delta),
        abs(a.k_gamma - b.k_gamma),
        abs(u_nu_reference(p) - (up - dn) / (2 * h)),
        abs(a.u - quantlib_price(_point(p))),
    ]


def _fine_trap(row: np.ndarray) -> list[float]:
    """Production rule against: finer s nodes, and a lower hand-over to the Fourier kernel."""
    p = _params(row)
    base = np.array(trap_values(p, c_b(p)))
    nodes = np.array(trap_values(p, c_b(p, n_high=128, low_panels=24)))
    split = np.array(trap_values(p, c_b(p, n_high=128, s0=2e-5, low_panels=24)))
    return [*np.abs(base - nodes), *np.abs(nodes - split)]


def _cb_repo(p: dict[str, float], nodes: int = 96) -> float:
    """B05's quadrature (s = tau t^2) on ``reference.fourier``: the independent price route."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    t, w = 0.5 * (t + 1.0), 0.5 * w
    total = 0.0
    for ti, wi in zip(t, w, strict=True):
        v = fourier(_point({**p, "tau": p["tau"] * ti * ti}))
        assert v.delta is not None
        total += wi * (v.delta * math.exp(p["x"]) - v.u) * 2.0 * p["tau"] * ti
    return p["r"] * total


def _pde_row(row: np.ndarray) -> dict[str, float]:
    """c_tau - N[c] by central differences of c_b itself; the target is r for x>0 and 0 for x<0."""
    p = _params(row)
    hx, hv, ht = 2e-3, 2e-3, 2e-3

    def c(dx: float = 0.0, dv: float = 0.0, dt: float = 0.0) -> float:
        q = {**p, "x": p["x"] + dx, "nu": p["nu"] + dv, "tau": p["tau"] + dt}
        return float(c_b(q, n_high=128, low_panels=24)[0])

    mid = c()
    xp, xm, vp, vm = c(dx=hx), c(dx=-hx), c(dv=hv), c(dv=-hv)
    c_t = (c(dt=ht) - c(dt=-ht)) / (2 * ht)
    c_x, c_v = (xp - xm) / (2 * hx), (vp - vm) / (2 * hv)
    c_xx, c_vv = (xp - 2 * mid + xm) / hx**2, (vp - 2 * mid + vm) / hv**2
    c_xv = (c(hx, hv) - c(hx, -hv) - c(-hx, hv) + c(-hx, -hv)) / (4 * hx * hv)
    nu, sig = p["nu"], p["sigma"]
    n_c = (
        0.5 * nu * c_xx
        + (p["r"] - 0.5 * nu) * c_x
        + p["rho"] * sig * nu * c_xv
        + 0.5 * sig**2 * nu * c_vv
        + p["kappa"] * (p["theta"] - nu) * c_v
        - p["r"] * mid
    )
    d = c_b(p)
    analytic = np.array(trap_values(p, d))
    pay = max(math.expm1(p["x"]), 0.0)
    fd_delta = float(p["x"] > 0) + math.exp(-p["x"]) * c_x
    fd_kg = math.exp(-2 * p["x"]) * (c_xx - c_x)
    repo = _cb_repo(p)
    repo_dx = (_cb_repo({**p, "x": p["x"] + hx}) - _cb_repo({**p, "x": p["x"] - hx})) / (2 * hx)
    return {
        "x": p["x"],
        "tau": p["tau"],
        "nu": nu,
        "r": p["r"],
        "target": p["r"] if p["x"] > 0 else 0.0,
        "c_tau_minus_Nc": c_t - n_c,
        "c_b": mid,
        "price_vs_repo_quadrature": abs(analytic[0] - pay - repo),
        "delta_vs_fd": abs(analytic[1] - fd_delta),
        "delta_vs_repo_fd": abs(analytic[1] - float(p["x"] > 0) - math.exp(-p["x"]) * repo_dx),
        "k_gamma_vs_fd": abs(analytic[2] - fd_kg),
        "u_nu_vs_fd": abs(analytic[3] - c_v),
        "c_at_tau_1e-8": float(c_b({**p, "tau": 1e-8})[0]),
    }


def _dirichlet_right(p: dict[str, float]) -> float:
    """This repo's x = +2 target (``deep_svm.pde.boundary_target``)."""
    branch = torch.tensor([[0.0, 0.0, 0.0, 0.0, p["r"]]], dtype=torch.float64)
    trunk = torch.tensor([[2.0, p["nu"], p["tau"]]], dtype=torch.float64)
    return float(boundary_target(branch, trunk)[0])


def _boundary_row(row: np.ndarray) -> list[float]:
    """Misses of trap and truth at x = -2 and +2, under two candidate boundary conditions.

    E.6 of the paper states none for its DeepSVM. The two candidates are the paper's controlled
    benchmark (u = 0 at -2, u_x = e^2 at +2) and this repo's Dirichlet form.
    """
    p = _params(row)
    left, right = {**p, "x": -2.0}, {**p, "x": 2.0}
    lo = fourier(_point(left))
    hi = fourier(_point(right))
    assert hi.delta is not None
    c_left, c_right = c_b(left), c_b(right)
    target = _dirichlet_right(p)
    return [
        abs(c_left[0]),
        abs(c_right[1]),
        abs(math.expm1(2.0) + c_right[0] - target),
        abs(lo.u),
        abs(math.exp(2.0) * (hi.delta - 1.0)),
        abs(hi.u - target),
    ]


def _summ(a: np.ndarray) -> dict[str, float]:
    return {
        "max": float(a.max()),
        "p99": float(np.quantile(a, 0.99)),
        "median": float(np.median(a)),
    }


def cmd_checks(pool: Any) -> None:
    rows = panel(SEEDS[0])
    rng = np.random.default_rng(1234)
    corners = np.array(
        np.meshgrid(*[DOMAIN[k] for k in DOMAIN], indexing="ij"), dtype=float
    ).reshape(8, -1).T  # fmt: skip
    corners[:, 0] = np.where(corners[:, 0] == 0, 1e-3, corners[:, 0])
    sample = np.vstack(
        [
            rows[rng.choice(len(rows), 1000, replace=False)],
            rows[np.argsort(rows[:, 0] * rows[:, 2])[:200]],
            corners,
        ]
    )
    ref = np.array(pool.map(_fine_reference, list(sample), chunksize=8))
    out: dict[str, Any] = {
        "reference": {
            "points": len(sample),
            "corner_points": len(corners),
            **{
                name: _summ(ref[:, i])
                for i, name in enumerate(
                    (
                        "u_vs_fine",
                        "delta_vs_fine",
                        "k_gamma_vs_fine",
                        "u_nu_vs_fd",
                        "u_vs_quantlib",
                    )
                )
            },
        }
    }
    print("reference checked", flush=True)
    near = rows[np.argsort(np.abs(rows[:, 1]))[:100]]
    short = rows[np.argsort(rows[:, 0])[:50]]
    sample = np.vstack([rows[rng.choice(len(rows), 300, replace=False)], near, short])
    trap = np.array(pool.map(_fine_trap, list(sample), chunksize=4))
    out["trap_quadrature"] = {
        "points": len(sample),
        "near_strike_points": len(near),
        "nodes": {k: _summ(trap[:, i]) for i, k in enumerate(OUT)},
        "short_time_split": {k: _summ(trap[:, 4 + i]) for i, k in enumerate(OUT)},
    }
    print("trap quadrature checked", flush=True)
    # A few interior points, both signs of x, away enough from the kink for central differences.
    picks = []
    for x in (-1.2, -0.4, -0.1, 0.1, 0.4, 1.2):
        for _ in range(2):
            row = panel(int(rng.integers(1 << 30)), 1)[0]
            row[0] = rng.uniform(0.3, 4.9)
            row[1] = x
            row[2] = rng.uniform(0.11, 0.99)
            picks.append(row)
    out["pde"] = pool.map(_pde_row, picks, chunksize=1)
    print("pde checked", flush=True)
    bnd = np.array(pool.map(_boundary_row, list(rows[:1000]), chunksize=10))
    names = (
        "trap_u_at_xmin",
        "trap_ux_minus_e2_at_xmax",
        "trap_u_dirichlet_at_xmax",
        "truth_u_at_xmin",
        "truth_ux_minus_e2_at_xmax",
        "truth_u_dirichlet_at_xmax",
    )
    out["boundary"] = {
        "points": len(bnd),
        **{f"{k}_mean_abs": float(bnd[:, i].mean()) for i, k in enumerate(names)},
    }
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# -------------------------------------------------------------------------------- summary


def _mae(d: np.ndarray, mask: np.ndarray) -> dict[str, dict[str, float]]:
    ref, trap, pay = d[:, 8:12], d[:, 12:16], d[:, 16:20]
    return {
        who: {k: float(np.abs(v[mask, i] - ref[mask, i]).mean()) for i, k in enumerate(OUT)}
        for who, v in (("trap", trap), ("payoff", pay))
    }


def _across(per_panel: list[dict[str, dict[str, float]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for who in ("trap", "payoff"):
        for k in OUT:
            v = np.array([m[who][k] for m in per_panel])
            out.setdefault(who, {})[k] = {
                "mean": float(v.mean()),
                "std": float(v.std(ddof=1)),
                "min": float(v.min()),
                "max": float(v.max()),
                "panels": [float(a) for a in v],
            }
    return out


def _ramp(d: np.ndarray, z: np.ndarray, sd: Any, dz_dnu: Any) -> np.ndarray:
    """payoff + (1 - e^{-r tau}) N(z), with z_x = 1/sd, as price, Delta, K*Gamma, u_nu."""
    x, height = d[:, 1], -np.expm1(-d[:, 3] * d[:, 0])
    phi = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    cdf = np.array([0.5 * math.erfc(-v / math.sqrt(2)) for v in z])
    c, cx, cxx = height * cdf, height * phi / sd, -height * phi * z / sd**2
    return np.column_stack(
        [
            d[:, 16] + c,
            d[:, 17] + np.exp(-x) * cx,
            np.exp(-2 * x) * (cxx - cx),
            height * phi * dz_dnu,
        ]
    )


RAMP_WIDTHS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5)


def alternatives(d: np.ndarray) -> dict[str, np.ndarray]:
    """POST HOC, chosen after the verdict: other wrong functions, to see what the test separates."""
    tau, x, nu, r = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    ref, trap, pay = d[:, 8:12], d[:, 12:16], d[:, 16:20]
    sd = np.sqrt(nu * tau)
    d2 = (x + r * tau - 0.5 * nu * tau) / sd
    dd2 = -(x + r * tau) / (2 * nu * sd) - np.sqrt(tau / nu) / 4
    zero = np.zeros_like(x)
    out = {"ramp N(d2), constant-nu Black-Scholes": _ramp(d, d2, sd, dd2)}
    for w in RAMP_WIDTHS:
        out[f"ramp N(x/{w})"] = _ramp(d, x / w, w, zero)
    for a in (0.9, 1.1):
        out[f"{a} c_b"] = pay + a * (trap - pay)
    out["c_b + 5% of the missing time value"] = trap + 0.05 * (ref - trap)
    intrinsic = np.maximum(np.exp(x) - np.exp(-r * tau), 0.0)
    step = (x > -r * tau).astype(float)
    out["discounted intrinsic"] = np.column_stack([intrinsic, step, zero, zero])
    for a in (0.1, 0.2, 0.43):
        out[f"payoff + {a} of the true time value"] = pay + a * (ref - pay)
    return out


def _alternative_table(data: list[np.ndarray]) -> dict[str, Any]:
    per_panel: dict[str, list[np.ndarray]] = {}
    for d in data:
        for name, value in alternatives(d).items():
            per_panel.setdefault(name, []).append(np.abs(value - d[:, 8:12]).mean(axis=0))
    table = np.array([TABLE_18[k] for k in OUT])
    out: dict[str, Any] = {}
    for name, rows in per_panel.items():
        mae = np.array(rows)
        ratio = mae.mean(axis=0) / table
        within = np.abs(mae[:, :2] / table[:2] - 1) <= TOLERANCE
        out[name] = {
            "mae": {k: float(mae[:, i].mean()) for i, k in enumerate(OUT)},
            "over_table": {k: float(ratio[i]) for i, k in enumerate(OUT)},
            "passes_price_and_delta": bool(np.all(np.abs(ratio[:2] - 1) <= TOLERANCE)),
            "panels_passing": int(within.all(axis=1).sum()),
        }
    return out


def _joint_gap(data: list[np.ndarray]) -> dict[str, Any]:
    """The four gaps to Table 18 taken together, if the trap were their error function.

    Their one panel and our five then share a law, so the gap (theirs minus our mean) has
    covariance (1/n + 1/(5n)) S, with S the per-point covariance of the absolute errors.
    """
    err = np.vstack([np.abs(d[:, 12:16] - d[:, 8:12]) for d in data])
    cov = np.cov(err.T) * (1 / N_POINTS + 1 / len(err))
    gap = np.array([TABLE_18[k] for k in OUT]) - err.mean(axis=0)
    sd = np.sqrt(np.diag(cov))
    corr = np.corrcoef(err.T)

    def chi2(idx: list[int]) -> float:
        return float(gap[idx] @ np.linalg.solve(cov[np.ix_(idx, idx)], gap[idx]))

    return {
        "correlation": {
            a: {b: float(corr[i, j]) for j, b in enumerate(OUT)} for i, a in enumerate(OUT)
        },
        "gap_theirs_minus_ours": {k: float(gap[i]) for i, k in enumerate(OUT)},
        "gap_in_sd": {k: float(gap[i] / sd[i]) for i, k in enumerate(OUT)},
        "chi2_price_u_nu_2dof": chi2([0, 3]),
        "chi2_all_4dof": chi2([0, 1, 2, 3]),
    }


def _strike_time_value(data: list[np.ndarray]) -> dict[str, float]:
    d = np.vstack(data)
    d = d[np.abs(d[:, 1]) <= 0.05]
    truth, cb = float((d[:, 8] - d[:, 16]).mean()), float(d[:, 20].mean())
    return {"points": len(d), "true": truth, "c_b": cb, "share": cb / truth}


def cmd_summarize() -> None:
    data = [np.load(RAW / f"panel_{s}.npy") for s in SEEDS]
    masks = {
        "all": lambda d: np.ones(len(d), dtype=bool),
        "atm_abs_x_le_0.05": lambda d: np.abs(d[:, 1]) <= 0.05,
        "feller_fails": lambda d: 2 * d[:, 5] * d[:, 6] < d[:, 7] ** 2,
    }
    slices = {name: _across([_mae(d, f(d)) for d in data]) for name, f in masks.items()}
    main = slices["all"]
    verdict_rows = {}
    for k in OUT:
        ratio = main["trap"][k]["mean"] / TABLE_18[k]
        verdict_rows[k] = {
            "table_18": TABLE_18[k],
            "table_18_std": TABLE_18_STD[k],
            "trap_over_table": ratio,
            "payoff_over_table": main["payoff"][k]["mean"] / TABLE_18[k],
            "within_10pct": bool(abs(ratio - 1) <= TOLERANCE),
            "panels_within_10pct": int(
                sum(abs(v / TABLE_18[k] - 1) <= TOLERANCE for v in main["trap"][k]["panels"])
            ),
        }
    passed = sum(int(bool(verdict_rows[k]["within_10pct"])) for k in ("u", "delta"))
    evidence = {
        "task": "B12",
        "domain": DOMAIN,
        "panels": {"seeds": list(SEEDS), "points_each": N_POINTS},
        "quadrature": {"H": H, "S0": S0, "S_MIN": S_MIN, "N_HIGH": N_HIGH},
        "criteria": {"decides": ["u", "delta"], "relative_tolerance": TOLERANCE},
        "verdict": ("Not supported", "Partly supported", "Supported")[passed],
        "comparison": verdict_rows,
        "slices": slices,
        "post_hoc_alternatives": _alternative_table(data),
        "joint_gap": _joint_gap(data),
        "time_value_at_strike_abs_x_le_0.05": _strike_time_value(data),
        "feller_fail_fraction": float(np.mean([masks["feller_fails"](d).mean() for d in data])),
        "atm_fraction": float(np.mean([masks["atm_abs_x_le_0.05"](d).mean() for d in data])),
        "mean_reference_price_minus_payoff": float(
            np.mean([(d[:, 8] - d[:, 16]).mean() for d in data])
        ),
        "mean_c_b": float(np.mean([d[:, 20].mean() for d in data])),
        "checks": json.loads((RAW / "checks.json").read_text(encoding="utf-8")),
    }
    EVIDENCE.write_text(
        json.dumps(evidence, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({k: evidence[k] for k in ("verdict", "comparison")}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("panels", "checks", "summarize", "all"))
    stage = parser.parse_args().stage
    with Pool(WORKERS) as pool:
        if stage in ("panels", "all"):
            cmd_panels(pool)
        if stage in ("checks", "all"):
            cmd_checks(pool)
    if stage in ("summarize", "all"):
        cmd_summarize()


if __name__ == "__main__":
    main()
