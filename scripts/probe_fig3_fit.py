"""B02 (A05 / Q-01): digitize Figure 3's dashed reference curves and infer (nu, tau, K).

Run from the repo root, with at most two threads:

    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    uv run python scripts/probe_fig3_fit.py \
        --pdf docs/original-paper/Final_Report/Figures/price_resid_greeks_grid.pdf --out OUT.json

Figure 3 omits K, nu and tau. The plan (A7) fixes the fallback (K, nu, tau) = (1, 0.04, 0.25) and
allows a closer reconstruction that digitizes ONLY the dashed "semi-analytic" curves, calibrates
each panel's axes, searches nu and tau over the Table I ranges against the reference prices,
Deltas and Gammas, and uses the Gamma scale to constrain K. This script does that.

Digitization. The report's PDF is a vector Matplotlib figure, so no pixels are read. The dashed
curves are polylines in the page content stream. They carry the 401 x points only as simplified
vertices (Matplotlib's path simplification drops vertices that deviate less than 1/9 pt from the
chord), which bounds the digitization error at 1/9 pt, about 0.003 in x, 0.005 in price, 0.0016
in Delta and 0.008 in Gamma. The axes are calibrated from tick marks, each panel separately,
because Matplotlib autoscaled every panel (the three columns have different tick spacing):

* x: the ticks at -2..2 (every panel; exact, 40.909 pt per unit, x = 0 at the axes centre);
* price and Delta: the first y tick is 0 in every panel (the data minimum is 0, and Matplotlib's
  5 % margin puts that tick 0.05/1.1 of the axes height above the bottom), with tick steps 1
  and 0.5. Delta(-2) = 0 and Delta(+2) = 1 are physical anchors that test the Delta scale;
* Gamma: the tick step is NOT assumed. Matplotlib autoscaled each panel and only column 1 prints
  labels, so each column is fitted with steps 1, 2 and 2.5 and the best one kept. Zero is fixed by
  the Gamma -> 0 wings. (Run 1 of B02 assumed step 2 for all columns, which is wrong for column
  3 and produced a false "column 3 does not fit" conclusion; the review round corrected it.)

Printed labels exist only on the first column. The other columns use the step rules above, so
their calibration is INFERRED, and the anchor residuals (price(-2), Delta(+-2)) are reported.

Answer (2026-12-20, after review): all three columns fit once Gamma is calibrated per column
(column 3's Gamma step is 1, not 2). Columns 1 and 2 give nu about 0.042, tau about 0.48, K = 1;
column 3 gives nu about 0.056, tau about 0.44, K = 1 (INFERRED, with a nu-tau degeneracy). The A7
fallback tau = 0.25 does not fit. See docs/findings/historical_and_stress_2026-12-20.md.

Evidence only. Every state here is INFERRED. The A7 fallback is always reported alongside, and no
neural network is fitted to anything: only the dashed curves are used and the NN curves are never
read.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from deep_svm.reference import FourierSettings, Point, fourier

COLUMNS = (
    # kappa, theta, sigma, rho, r (rounded plot labels, plan A7)
    {"kappa": 0.72, "theta": 0.10, "sigma": 0.50, "rho": -0.60, "r": 0.06},
    {"kappa": 1.16, "theta": 0.20, "sigma": 0.73, "rho": -0.68, "r": 0.06},
    {"kappa": 1.27, "theta": 0.17, "sigma": 0.59, "rho": -0.20, "r": 0.01},
)
ROWS = ("price", "delta", "gamma")
FALLBACK = {"K": 1.0, "nu": 0.04, "tau": 0.25}
# Table I ranges for the unknown state (nu in [0.01, 0.4], tau <= 1); K is free.
NU_RANGE, TAU_RANGE, K_RANGE = (0.01, 0.4), (0.02, 1.0), (0.25, 40.0)
GAMMA_STEPS = (1.0, 2.0, 2.5)
SCAN_STARTS = ((0.04, 0.48, 1.0), (0.06, 0.42, 1.0), (0.03, 0.55, 1.0))
X_GRID = np.linspace(-2.0, 2.0, 401)
SIMPLIFY_PT = 1.0 / 9.0  # Matplotlib's default path.simplify_threshold, in points
SEGMENT = re.compile(
    r"q ([\d.\-]+) ([\d.\-]+) ([\d.\-]+) ([\d.\-]+) re W n(.*?)\n"
    r"((?:[\d.\-]+ [\d.\-]+ [ml]\n)+)\s*S",
    re.S,
)
TICK = re.compile(r"([\d.\-]+) ([\d.\-]+) m\n([\d.\-]+) ([\d.\-]+) l\n\s*\nB")


def page_content(pdf: Path) -> str:
    data = pdf.read_bytes()
    objects = {
        int(m.group(1)): m.group(2) for m in re.finditer(rb"(\d+) 0 obj\n(.*?)endobj", data, re.S)
    }
    page = next(o for o in objects.values() if b"/Type /Page " in o)
    match = re.search(rb"/Contents (\d+) 0 R", page)
    assert match, "no content stream"
    stream = objects[int(match.group(1))].split(b"stream\n", 1)[1].rsplit(b"endstream", 1)[0]
    return zlib.decompress(stream).decode("latin1")


@dataclass
class Panel:
    column: int
    row: str
    x0: float
    y0: float
    width: float
    height: float
    y_ticks: list[float]  # major y ticks, bottom to top, in PDF points
    vertices: NDArray[np.float64]  # dashed reference polyline, PDF points


def extract(pdf: Path) -> dict[tuple[int, str], Panel]:
    text = page_content(pdf)
    left_ticks: dict[tuple[float, float], list[float]] = {}
    for m in TICK.finditer(text):
        xa, ya, xb, yb = (float(g) for g in m.groups())
        if ya == yb and abs(xb - xa - 5.0) < 1e-9:  # a 5 pt major tick on the left spine
            left_ticks.setdefault((round(xa, 3), 0.0), []).append(ya)
    panels: dict[tuple[int, str], Panel] = {}
    dashed = [m for m in SEGMENT.finditer(text) if "5.55 2.4" in m.group(5)]
    x_origins = sorted({round(float(m.group(1)), 3) for m in dashed})
    # PDF y grows upward, so the price panel (top) has the largest origin; Delta and Gamma follow.
    y_origins = sorted({round(float(m.group(2)), 3) for m in dashed}, reverse=True)
    for m in dashed:
        x0, y0, w, h = (float(g) for g in m.groups()[:4])
        column = x_origins.index(round(x0, 3))
        row_name = ROWS[y_origins.index(round(y0, 3))]
        verts = np.array(
            [[float(a) for a in line.split()[:2]] for line in m.group(6).strip().split("\n")]
        )
        ticks = sorted(
            y
            for (xt, _), ys in left_ticks.items()
            if abs(xt - x0) < 1e-3
            for y in ys
            if y0 - 1e-6 <= y <= y0 + h + 1e-6
        )
        panels[(column, row_name)] = Panel(column, row_name, x0, y0, w, h, ticks, verts)
    assert len(panels) == 9, f"expected 9 dashed curves, found {len(panels)}"
    return panels


def calibrate(panel: Panel, gamma_step: float = 2.0) -> dict[str, Any]:
    """Pixel -> data maps and the evidence for them. Gamma's zero is set after resampling."""
    ticks = panel.y_ticks
    step_pt = float(np.mean(np.diff(ticks)))
    info: dict[str, Any] = {
        "tick_y_pt": ticks,
        "tick_step_pt": step_pt,
        "tick_spacing_spread_pt": float(np.ptp(np.diff(ticks))),
        "axes_height_pt": panel.height,
        "x_pt_per_unit": panel.width / 4.4,
    }
    if panel.row == "price":
        info |= {"value_per_tick": 1.0, "zero_pt": ticks[0], "labelled": panel.column == 0}
    elif panel.row == "delta":
        info |= {"value_per_tick": 0.5, "zero_pt": ticks[0], "labelled": panel.column == 0}
    else:
        info |= {"value_per_tick": gamma_step, "zero_pt": math.nan, "labelled": panel.column == 0}
    info["pt_per_unit"] = step_pt / info["value_per_tick"]
    if panel.row in ("price", "delta"):
        # Matplotlib's 5 % margin: the data minimum (0) sits 0.05/1.1 of the height above bottom.
        info["zero_margin_check_pt"] = (ticks[0] - panel.y0) - 0.05 / 1.1 * panel.height
        # Data range implied by the step rule; it must equal the largest plotted value.
        info["implied_ylim_span"] = panel.height / info["pt_per_unit"]
    info["simplify_tolerance"] = {
        "x": SIMPLIFY_PT / info["x_pt_per_unit"],
        "y": SIMPLIFY_PT / info["pt_per_unit"],
    }
    return info


def digitize(
    panels: dict[tuple[int, str], Panel], gamma_steps: tuple[float, float, float] = (2.0, 2.0, 2.0)
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for column in range(3):
        for row in ROWS:
            panel = panels[(column, row)]
            cal = calibrate(panel, gamma_steps[column])
            xc = panel.x0 + panel.width / 2
            x = (panel.vertices[:, 0] - xc) / cal["x_pt_per_unit"]
            if row == "gamma":
                # Gamma -> 0 at both ends. Average the two wings, then check against the ticks.
                raw = panel.vertices[:, 1]
                left, right = (
                    float(np.interp(w, x, raw)) for w in (-2.0, 2.0)
                )  # in pt, before zeroing
                zero = 0.5 * (left + right)
                cal["zero_pt"] = zero
                cal["gamma_wing_spread_pt"] = abs(left - right)
                cal["zero_to_nearest_tick_pt"] = float(min(abs(zero - t) for t in panel.y_ticks))
            y = (panel.vertices[:, 1] - cal["zero_pt"]) / cal["pt_per_unit"]
            resampled = np.interp(X_GRID, x, y)
            out[f"{column}:{row}"] = {
                "calibration": cal,
                "vertices_x": x.tolist(),
                "vertices_y": y.tolist(),
                "resampled_401": resampled.tolist(),
            }
    return out


# ---------------------------------------------------------------------------------------------
# Fourier curves, vectorized over x for one (nu, tau)
# ---------------------------------------------------------------------------------------------


def fourier_curve(
    col: dict[str, float], nu: float, tau: float, x: NDArray[np.float64], s: FourierSettings
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """u, Delta, KΓ on many x at once. Same expressions as ``deep_svm.reference.fourier``."""
    width = s.cutoff / s.nodes
    t = (np.arange(s.nodes, dtype=np.float64) + 0.5) * width
    z, q = 0.5 + 1j * t, 0.25 + t * t
    s2 = col["sigma"] ** 2
    b = col["kappa"] - col["rho"] * col["sigma"] * z
    d = np.sqrt(b * b + s2 * q)
    h = -q / (b + d)
    a = -np.expm1(-d * tau)
    w = h * a / (2 * d)
    v = s2 * w
    log_ratio = (
        0.5 * np.log1p(v.real * (2 + v.real) + v.imag**2) + 1j * np.arctan2(v.imag, 1 + v.real)
    ) / s2
    c = col["kappa"] * col["theta"] * (h * tau - 2 * log_ratio)
    exponent = z * col["r"] * tau + c + nu * (-q * a / (2 * d * (1 + v)))
    moment = np.exp(np.outer(x, z) + exponent[None, :])
    scale = math.exp(-col["r"] * tau) * width / math.pi
    y = np.exp(x)
    u = y - scale * np.sum(moment.real / q, axis=1)
    delta = 1 - scale * np.sum((z * moment).real / q, axis=1) / y
    k_gamma = scale * np.sum(moment.real, axis=1) / y**2
    return u, delta, k_gamma


def self_check() -> float:
    """The vectorized curve must equal the audited scalar pricer, to rounding."""
    col = COLUMNS[0]
    x = np.array([-1.3, -0.05, 0.4])
    got = fourier_curve(col, 0.04, 0.25, x, FourierSettings())
    worst = 0.0
    for i, xi in enumerate(x):
        p = Point(
            point_id="check",
            case_id="b02",
            strike=1.0,
            nu=0.04,
            tau=0.25,
            x=float(xi),
            **col,
        )
        ref = fourier(p)
        assert ref.delta is not None and ref.k_gamma is not None
        ref_values = (ref.u, ref.delta, ref.k_gamma)
        worst = max(worst, *(abs(float(got[o][i]) - ref_values[o]) for o in range(3)))
    assert worst < 1e-12, worst
    return worst


# ---------------------------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------------------------


def noise_scales(digital: dict[str, Any], column: int) -> dict[str, float]:
    """Per-curve sigma: the digitization bound plus 0.5 % of the curve's range."""
    scales = {}
    for row in ROWS:
        entry = digital[f"{column}:{row}"]
        curve = np.array(entry["resampled_401"])
        tol = entry["calibration"]["simplify_tolerance"]["y"]
        scales[row] = math.hypot(tol, 0.005 * float(np.ptp(curve)))
    return scales


def residuals(
    digital: dict[str, Any],
    column: int,
    nu: float,
    tau: float,
    k: float,
    settings: FourierSettings,
    curves: tuple[NDArray[np.float64], ...] | None = None,
    rows: tuple[str, ...] = ROWS,
) -> NDArray[np.float64]:
    """(digitized - model) / sigma for the chosen rows. Price = K u, Gamma = KΓ / K."""
    u, delta, k_gamma = curves or fourier_curve(COLUMNS[column], nu, tau, X_GRID, settings)
    sigma = noise_scales(digital, column)
    d = {row: np.array(digital[f"{column}:{row}"]["resampled_401"]) for row in ROWS}
    model = {"price": k * u, "delta": delta, "gamma": k_gamma / k}
    return np.concatenate([(d[row] - model[row]) / sigma[row] for row in rows])


def components(
    digital: dict[str, Any], column: int, nu: float, tau: float, k: float, s: FourierSettings
) -> dict[str, float]:
    """RMS and max absolute residual per curve, in data units, for one state."""
    u, delta, k_gamma = fourier_curve(COLUMNS[column], nu, tau, X_GRID, s)
    d = {row: np.array(digital[f"{column}:{row}"]["resampled_401"]) for row in ROWS}
    model = {"price": k * u, "delta": delta, "gamma": k_gamma / k}
    out = {}
    for row in ROWS:
        err = d[row] - model[row]
        out[f"{row}_rms"] = float(np.sqrt(np.mean(err**2)))
        out[f"{row}_max"] = float(np.max(np.abs(err)))
    return out


def grid_tables(
    digital: dict[str, Any], settings: FourierSettings, n_nu: int, n_tau: int, n_k: int
) -> dict[str, Any]:
    nus = np.geomspace(*NU_RANGE, n_nu)
    taus = np.geomspace(*TAU_RANGE, n_tau)
    ks = np.geomspace(*K_RANGE, n_k)
    # chi2[c, i, j, m] = mean squared residual (units of sigma) of column c at (nu_i, tau_j, K_m)
    chi2 = np.empty((3, n_nu, n_tau, n_k))
    for c in range(3):
        sigma = noise_scales(digital, c)
        d = {row: np.array(digital[f"{c}:{row}"]["resampled_401"]) for row in ROWS}
        for i, nu in enumerate(nus):
            for j, tau in enumerate(taus):
                u, delta, kg = fourier_curve(COLUMNS[c], float(nu), float(tau), X_GRID, settings)
                for m, k in enumerate(ks):
                    r = np.concatenate(
                        [
                            (d["price"] - k * u) / sigma["price"],
                            (d["delta"] - delta) / sigma["delta"],
                            (d["gamma"] - kg / k) / sigma["gamma"],
                        ]
                    )
                    chi2[c, i, j, m] = float(np.mean(r**2))
    return {"nus": nus, "taus": taus, "ks": ks, "chi2": chi2}


def refine(
    digital: dict[str, Any],
    columns: tuple[int, ...],
    start: tuple[float, float, float],
    settings: FourierSettings,
    nu_min: float = NU_RANGE[0],
    rows: tuple[str, ...] = ROWS,
) -> dict[str, Any]:
    """Least squares in (nu, tau, log K) from a grid start, within the Table I box."""

    def fun(theta: NDArray[np.float64]) -> NDArray[np.float64]:
        nu, tau, logk = (float(a) for a in theta)
        return np.concatenate(
            [residuals(digital, c, nu, tau, math.exp(logk), settings, rows=rows) for c in columns]
        )

    result = least_squares(
        fun,
        np.array([start[0], start[1], math.log(start[2])]),
        bounds=(
            [nu_min, TAU_RANGE[0], math.log(K_RANGE[0])],
            [NU_RANGE[1], TAU_RANGE[1], math.log(K_RANGE[1])],
        ),
        x_scale=[0.05, 0.1, 0.2],
        diff_step=1e-4,
        max_nfev=60,
    )
    nu, tau, logk = (float(a) for a in result.x)
    return {
        "nu": nu,
        "tau": tau,
        "K": math.exp(logk),
        "mean_sq_residual": float(np.mean(result.fun**2)),
    }


def describe(
    digital: dict[str, Any], columns: tuple[int, ...], state: dict[str, float], s: FourierSettings
) -> dict[str, Any]:
    fit = {c: components(digital, c, state["nu"], state["tau"], state["K"], s) for c in columns}

    def mean_sq(rows: tuple[str, ...]) -> float:
        r = np.concatenate(
            [
                residuals(digital, c, state["nu"], state["tau"], state["K"], s, rows=rows)
                for c in columns
            ]
        )
        return float(np.mean(r**2))

    return {
        **state,
        "nu_tau": state["nu"] * state["tau"],
        "mean_sq_residual": mean_sq(ROWS),
        # Delta alone is calibration-independent: both ends are pinned at 0 and 1 by physics.
        "mean_sq_residual_delta_only": mean_sq(("delta",)),
        "mean_sq_residual_price_delta": mean_sq(("price", "delta")),
        "per_column_rms_max": fit,
    }


def plausible(
    tables: dict[str, Any], columns: tuple[int, ...], best: float, slack: float
) -> list[dict[str, float]]:
    """Grid states whose mean-squared residual is within ``slack`` x the best (and >= 1)."""
    objective = np.mean(tables["chi2"][list(columns)], axis=0)
    limit = max(best * slack, 1.0)
    found = np.argwhere(objective <= limit)
    states = [
        {
            "nu": float(tables["nus"][i]),
            "tau": float(tables["taus"][j]),
            "K": float(tables["ks"][m]),
            "mean_sq_residual": float(objective[i, j, m]),
        }
        for i, j, m in found
    ]
    states.sort(key=lambda s: s["mean_sq_residual"])
    return states


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-nu", type=int, default=28)
    parser.add_argument("--n-tau", type=int, default=36)
    parser.add_argument("--n-k", type=int, default=48)
    args = parser.parse_args()

    check = self_check()
    panels = extract(args.pdf)
    coarse = FourierSettings(cutoff=512, nodes=4096)
    fine = FourierSettings()
    # Only column 1 prints its tick labels, and Matplotlib autoscaled each panel, so the Gamma
    # tick step of columns 2 and 3 is not known. Fit each column with every candidate step and
    # keep the one that fits (a wrong step leaves a residual of order 100, the right one ~ 0.02).
    gamma_scan: dict[str, Any] = {}
    chosen = [2.0, 2.0, 2.0]
    for column in range(3):
        scores = {}
        for step in GAMMA_STEPS:
            steps = (step, step, step)
            trial = digitize(panels, steps)
            best_trial = min(
                (refine(trial, (column,), start, coarse) for start in SCAN_STARTS),
                key=lambda r: r["mean_sq_residual"],
            )
            scores[str(step)] = best_trial
        gamma_scan[str(column)] = scores
        chosen[column] = float(min(scores, key=lambda k: scores[k]["mean_sq_residual"]))
    digital = digitize(panels, (chosen[0], chosen[1], chosen[2]))
    tables = grid_tables(digital, coarse, args.n_nu, args.n_tau, args.n_k)

    fits: dict[str, Any] = {}
    groups = {
        "shared": (0, 1, 2),
        "shared_columns_1_2": (0, 1),
        "column1": (0,),
        "column2": (1,),
        "column3": (2,),
    }
    for name, columns in groups.items():
        objective = np.mean(tables["chi2"][list(columns)], axis=0)
        # Start the local search from the three best distinct grid cells.
        order = np.argsort(objective, axis=None)[:3]
        starts = [
            (
                float(tables["nus"][i]),
                float(tables["taus"][j]),
                float(tables["ks"][m]),
            )
            for i, j, m in (np.unravel_index(o, objective.shape) for o in order)
        ]
        refined = [refine(digital, columns, s, coarse) for s in starts]
        best = min(refined, key=lambda r: r["mean_sq_residual"])
        state = {k: best[k] for k in ("nu", "tau", "K")}
        fits[name] = {
            "columns": list(columns),
            "status": "INFERRED",
            "grid_best": {
                "nu": starts[0][0],
                "tau": starts[0][1],
                "K": starts[0][2],
                "mean_sq_residual": float(objective.min()),
            },
            "refined": describe(digital, columns, state, fine),
            "plausible_grid_states": plausible(tables, columns, float(objective.min()), 1.5)[:40],
            "plausible_count": len(plausible(tables, columns, float(objective.min()), 1.5)),
            "a7_fallback": describe(digital, columns, dict(FALLBACK), fine),
            "fallback_with_K_free": describe(
                digital,
                columns,
                {**FALLBACK, **{"K": refine_k(digital, columns, FALLBACK, coarse)}},
                fine,
            ),
        }
    # Price and Delta only: independent of every Gamma calibration choice.
    for column in range(3):
        best = min(
            (
                refine(digital, (column,), start, coarse, rows=("price", "delta"))
                for start in SCAN_STARTS
            ),
            key=lambda r: r["mean_sq_residual"],
        )
        fits[f"column{column + 1}_price_delta_only"] = {
            "columns": [column],
            "status": "INFERRED",
            "refined": describe(digital, (column,), {k: best[k] for k in ("nu", "tau", "K")}, fine),
        }
    anchors = {
        f"{c}": {
            "price_at_minus2": digital[f"{c}:price"]["resampled_401"][0],
            "price_at_plus2": digital[f"{c}:price"]["resampled_401"][-1],
            "price_at_plus2_if_K1": math.exp(2.0)
            - math.exp(-COLUMNS[c]["r"] * 0.25),  # tau = 0.25 fallback, for scale only
            "delta_at_minus2": digital[f"{c}:delta"]["resampled_401"][0],
            "delta_at_plus2": digital[f"{c}:delta"]["resampled_401"][-1],
            "gamma_at_minus2": digital[f"{c}:gamma"]["resampled_401"][0],
            "gamma_at_plus2": digital[f"{c}:gamma"]["resampled_401"][-1],
            "gamma_peak": max(digital[f"{c}:gamma"]["resampled_401"]),
            "delta_max": max(digital[f"{c}:delta"]["resampled_401"]),
        }
        for c in range(3)
    }
    payload = {
        "task": "B02/Q-01",
        "status": "INFERRED",
        "pdf": str(args.pdf.name),
        "vectorized_vs_scalar_fourier_max_abs": check,
        "gamma_step_scan": gamma_scan,
        "gamma_steps_chosen": chosen,
        "digitized": digital,
        "anchors": anchors,
        "grid": {
            "n_nu": args.n_nu,
            "n_tau": args.n_tau,
            "n_k": args.n_k,
            "nu_range": NU_RANGE,
            "tau_range": TAU_RANGE,
            "K_range": K_RANGE,
        },
        "fits": fits,
    }
    args.out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(
        json.dumps(
            {
                k: v["refined"] | {"a7": v["a7_fallback"]["mean_sq_residual"]}
                for k, v in fits.items()
            },
            indent=1,
        )[:3000]
    )


def refine_k(
    digital: dict[str, Any], columns: tuple[int, ...], base: dict[str, float], s: FourierSettings
) -> float:
    """Best K at the fixed fallback (nu, tau): isolates how much of the misfit K can absorb."""
    ks = np.geomspace(*K_RANGE, 400)
    curves = {c: fourier_curve(COLUMNS[c], base["nu"], base["tau"], X_GRID, s) for c in columns}
    scores = [
        float(
            np.mean(
                np.concatenate(
                    [
                        residuals(digital, c, base["nu"], base["tau"], float(k), s, curves[c])
                        for c in columns
                    ]
                )
                ** 2
            )
        )
        for k in ks
    ]
    return float(ks[int(np.argmin(scores))])


if __name__ == "__main__":
    main()
