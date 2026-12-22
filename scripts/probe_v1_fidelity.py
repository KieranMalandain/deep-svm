"""B11: compare run R with the ORIGINAL DeepSVM v1.0.0 curves in the report's figures.

Run from the repo root (at most 8 threads)::

    uv run python scripts/probe_v1_fidelity.py all --figures-dir ORIG/Final_Report/Figures

Stages: ``fig3`` (digitize Figure 3, evaluate the runs at B02's inferred states, apply criteria
1 to 4), ``fig2`` (loss curve, criterion 5), ``fig4`` (residual maps, plan A8), ``plots`` and
``evidence``. ``posthoc`` holds the checks added at review and ``table`` prints criteria 1 to 5 per
run. ``all`` runs everything. Raw outputs go to ``data/b11_fidelity/`` (not committed).

Further runs (seeds 29 and 43) are added by path. ``seeds`` is the quick route (fig3, fig2, table,
no Figure 4); give it its own ``--data-dir`` so B11's outputs are not overwritten::

    uv run python scripts/probe_v1_fidelity.py seeds --data-dir data/b11_seeds \\
        --run R29=/path/to/seed29/baseline_r --run R43=/path/to/seed43/baseline_r

Run ``R`` is
the v1.0.0 reconstruction; ``B`` is v1.1 and appears only for context.

The original figures are vector Matplotlib PDFs, so curves are read from the content stream and the
Figure 4 maps from the embedded indexed images. No state, scale or model is fitted to the network
curves. The (nu, tau, K) states are B02's, fitted to the dashed reference curves only, and are
INFERRED. The criteria and their operational readings were committed before this script compared
anything (docs/findings/v1_fidelity_2026-12-21.md).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import torch
from numpy.typing import NDArray

from deep_svm.pde import boundary_target, derivatives, greeks, residual
from deep_svm.reference import Point, fourier
from deep_svm.train.evaluate import delta_one_sided_limits, model_from_checkpoint

Array = NDArray[np.float64]

OUT = Path("data/b11_fidelity")
FIGDIR = Path("docs/findings/figures")
B02 = Path("docs/campaigns/2026-12-phase-b/results/B02_evidence.json")
EVIDENCE = Path("docs/campaigns/2026-12-phase-b/results/B11_evidence.json")
PROD = Path.home() / "deep-svm-runs/colab/v0.3.0rc3"

COLUMNS = (  # kappa, theta, sigma, rho, r: the rounded plot labels (plan A7)
    (0.72, 0.10, 0.50, -0.60, 0.06),
    (1.16, 0.20, 0.73, -0.68, 0.06),
    (1.27, 0.17, 0.59, -0.20, 0.01),
)
FALLBACK = (0.04, 0.25, 1.0)  # A7 (nu, tau, K)
# The original's vertices fall on this grid (no node at x = 0).
XG = np.linspace(-2.0, 2.0, 400)
BAND = np.abs(XG) <= 0.5
PT = 1.0 / 9.0  # Matplotlib path simplification bound, points, perpendicular to the path
X_PT = 180.0 / 4.4  # Figure 3 points per unit of x
GAMMA_STEPS = (2.0, 2.0, 1.0)  # B02: fitted to the dashed curves
CB_NODES = 48
ANCHOR_X = (-0.15, -0.1, -0.05, -0.005, 0.015, 0.05, 0.1, 0.15)
# Midpoint spacing 0.0625 in both rules: 0.25 aliases at about exp(-4 pi) = 3.5e-6 in price.
CUTOFF, NODES = 4096.0, 65536  # c_b integrand (needs the long cutoff at small s)
REF_CUTOFF, REF_NODES = 2048.0, 32768  # reference curves, the reference.fourier defaults
CHUNK = 8192
F64 = torch.float64

# ---------------------------------------------------------------------------------------------
# PDF content streams
# ---------------------------------------------------------------------------------------------

TOKEN = re.compile(r"\((?:\\.|[^\\)])*\)|\[[^\]]*\]|/[^\s/\[\]]+|[^\s\[\]/()]+")
NUMBER = re.compile(r"-?[\d.]+")


def pdf_objects(path: Path) -> dict[int, bytes]:
    data = path.read_bytes()
    return {
        int(m.group(1)): m.group(2) for m in re.finditer(rb"(\d+) 0 obj\n(.*?)endobj", data, re.S)
    }


def stream_bytes(obj: bytes) -> bytes:
    return obj.split(b"stream\n", 1)[1].rsplit(b"endstream", 1)[0]


def content(path: Path) -> str:
    objs = pdf_objects(path)
    page = next(o for o in objs.values() if b"/Type /Page " in o)
    match = re.search(rb"/Contents (\d+) 0 R", page)
    assert match, "no content stream"
    return zlib.decompress(stream_bytes(objs[int(match.group(1))])).decode("latin1")


def strokes(text: str) -> list[dict[str, Any]]:
    """Every stroked path with its clip rectangle, stroke colour and dash."""
    state: dict[str, Any] = {"rgb": "0", "dash": "[]", "clip": None}
    stack: list[dict[str, Any]] = []
    args: list[str] = []
    path: list[tuple[float, float]] = []
    rect: tuple[float, ...] | None = None
    out: list[dict[str, Any]] = []
    for tok in TOKEN.findall(text):
        if NUMBER.fullmatch(tok) or tok[0] in "[/(":
            args.append(tok)
            continue
        if tok == "q":
            stack.append(dict(state))
        elif tok == "Q":
            state = stack.pop()
        elif tok == "RG":
            state["rgb"] = " ".join(args[-3:])
        elif tok == "G":
            state["rgb"] = args[-1]
        elif tok == "d":
            state["dash"] = args[-2]
        elif tok == "re":
            rect = tuple(float(a) for a in args[-4:])
        elif tok == "W":
            state["clip"] = rect
        elif tok in ("m", "l", "c"):
            path.append((float(args[-2]), float(args[-1])))
        elif tok in ("S", "s", "B", "b", "f", "f*", "n"):
            if tok in ("S", "B") and path:
                out.append({**state, "v": np.array(path)})
            path = []
        args = []
    return out


def colour(rgb: str) -> str:
    if rgb.startswith("0.298"):
        return "nn"
    if rgb.startswith("0.545"):
        return "orange"
    return "black"


def y_ticks(text: str, x0: float) -> list[float]:
    """Major (5 pt) ticks on the left spine at ``x0``, bottom to top."""
    ticks = re.compile(r"([\d.\-]+) ([\d.\-]+) m\n([\d.\-]+) ([\d.\-]+) l\n\s*\nB")
    found = []
    for m in ticks.finditer(text):
        xa, ya, xb, yb = (float(g) for g in m.groups())
        if ya == yb and abs(xa - x0) < 1e-2 and abs(xb - xa - 5.0) < 1e-6:
            found.append(ya)
    return sorted(set(found))


# ---------------------------------------------------------------------------------------------
# Figure 3 digitization
# ---------------------------------------------------------------------------------------------

ROW_Y = {"price": 273.053, "error": 222.571, "delta": 128.969, "gamma": 36.419}
COL_X = (43.325, 232.325, 421.325)
Curve = tuple[Array, Array]


def digitize_fig3(pdf: Path) -> dict[str, Any]:
    """Vertices in data units for the network, dashed and error curves of all twelve panels."""
    text = content(pdf)
    panels: dict[tuple[int, str, str], Array] = {}
    frames: dict[tuple[int, str], tuple[float, ...]] = {}
    for s in strokes(text):
        clip = s["clip"]
        if clip is None or len(s["v"]) < 9:
            continue
        col = min(range(3), key=lambda c: abs(clip[0] - COL_X[c]))
        row = min(ROW_Y, key=lambda r: abs(clip[1] - ROW_Y[r]))
        kind = "ref" if s["dash"] != "[]" else colour(s["rgb"])
        panels[(col, row, kind)] = s["v"]
        frames[(col, row)] = clip
    assert len(panels) == 21, f"expected 9 network, 9 dashed and 3 error curves, got {len(panels)}"

    curves: dict[tuple[int, str, str], Curve] = {}
    info: dict[str, Any] = {}
    for (col, row), (x0, y0, w, h) in sorted(frames.items()):
        ticks = [y for y in y_ticks(text, x0) if y0 - 1e-3 <= y <= y0 + h + 1e-3]
        step_pt = float(np.mean(np.diff(ticks)))

        def xdata(v: Array, x0: float = x0, w: float = w) -> Array:
            return (v[:, 0] - (x0 + w / 2)) / (w / 4.4)

        if row == "error":
            info[f"{col}:{row}"] = {"ticks": ticks, "tick_step_pt": step_pt}
            continue
        if row == "gamma":
            ref = panels[(col, row, "ref")]
            zero = 0.5 * float(sum(np.interp(e, xdata(ref), ref[:, 1]) for e in (-2.0, 2.0)))
            value = GAMMA_STEPS[col]
        else:
            zero, value = ticks[0], 1.0 if row == "price" else 0.5
        per_unit = step_pt / value
        for kind in ("nn", "ref"):
            v = panels[(col, row, kind)]
            curves[(col, row, kind)] = (xdata(v), (v[:, 1] - zero) / per_unit)
        info[f"{col}:{row}"] = {
            "pt_per_unit": per_unit,
            "tick_step_value": value,
            "simplify_bound": PT / per_unit,
        }

    # Error panels: log10 axis. Only column 1 prints labels (1e-14, 1e-9, 1e-4). For columns 2
    # and 3 the decades per tick and the first tick's decade are fitted to the SAME figure's price
    # panel, |network - dashed| at several x where that gap is well above the vertex tolerance.
    # Column 1 is fitted the same way as a check against its labels. No model of ours is used.
    for col in range(3):
        x0, _, w, _ = frames[(col, "error")]
        ticks = info[f"{col}:error"]["ticks"]
        step_pt = info[f"{col}:error"]["tick_step_pt"]
        v = panels[(col, "error", "black")]
        ex = (v[:, 0] - (x0 + w / 2)) / (w / 4.4)
        tol = info[f"{col}:price"]["simplify_bound"]
        xa = np.array(ANCHOR_X)
        gap = np.abs(
            np.interp(xa, *curves[(col, "price", "nn")])
            - np.interp(xa, *curves[(col, "price", "ref")])
        )
        use = gap > 4 * tol
        sigma = np.log10((gap[use] + 2 * tol) / gap[use])
        frac = (np.interp(xa[use], ex, v[:, 1]) - ticks[0]) / step_pt
        fits = []
        for step in range(1, 11):
            resid = np.log10(gap[use]) - frac * step
            first = round(float(np.average(resid, weights=sigma**-2)))
            fits.append((float(np.mean(((resid - first) / sigma) ** 2)), step, first))
        fits.sort()
        chi2, step, first = fits[0]
        logs = first + (v[:, 1] - ticks[0]) / step_pt * step
        curves[(col, "error", "black")] = (ex, logs)
        info[f"{col}:error"] |= {
            "decades_per_tick": step,
            "first_tick_decade": first,
            "labelled": col == 0,
            "anchor_x": xa[use].tolist(),
            "fit_mean_sq": chi2,
            "next_best": {"mean_sq": fits[1][0], "decades_per_tick": fits[1][1]},
            "simplify_bound_decades": PT / step_pt * step,
        }
        if col == 0:
            assert (step, first) == (5, -14), "anchor fit disagrees with the printed labels"
    for (col, row, kind), curve in curves.items():
        if kind != "nn":
            continue
        ppu = info[f"{col}:{row}"]["pt_per_unit"]
        bounds = [vertical_bound(curve, float(x), ppu) for x in XG]
        info[f"{col}:{row}"]["vertical_bound_max"] = max(bounds)
        info[f"{col}:{row}"]["vertical_bound_max_near_strike"] = max(
            b for x, b in zip(XG, bounds, strict=True) if abs(x) <= 0.03
        )
    return {"curves": curves, "info": info}


def on_grid(curve: Curve, x: Array) -> Array:
    """The drawn path: linear interpolation between retained vertices, including beside x = 0.

    Matplotlib drops a vertex that lies within 1/9 pt of the line joining its neighbours, so a
    missing grid point is read from that line. (Extrapolating one side's last segment instead
    put the original's Gamma at x = -0.005 far off the drawn curve in columns 2 and 3.)
    """
    return np.interp(x, curve[0], curve[1])


def vertical_bound(curve: Curve, x: float, pt_per_unit: float) -> float:
    """Vertical error of the drawn path at ``x``: zero on a retained vertex, else 1/9 pt taken
    PERPENDICULAR to the chord, so it grows with the chord's slope on the page."""
    cx, cy = curve
    if np.abs(cx - x).min() < 2e-4:
        return 0.0
    j = int(np.searchsorted(cx, x))
    slope = (cy[j] - cy[j - 1]) * pt_per_unit / ((cx[j] - cx[j - 1]) * X_PT)
    return float(PT / pt_per_unit * math.hypot(1.0, slope))


def original_limits(curve: Curve, bound: float) -> dict[str, float]:
    """Delta left and right limits at 0 by linear extrapolation, with the digitization error."""
    cx, cy = curve
    left, right = np.flatnonzero(cx < 0)[-2:], np.flatnonzero(cx > 0)[:2]
    out: dict[str, float] = {}
    error = 0.0
    for name, idx, near in (("left", left, left[1]), ("right", right, right[0])):
        slope = (cy[idx[1]] - cy[idx[0]]) / (cx[idx[1]] - cx[idx[0]])
        limit = float(cy[near] - slope * cx[near])
        out[name] = limit
        error += abs(limit - float(cy[near])) + bound
    out["jump"] = out["right"] - out["left"]
    out["jump_error"] = error
    return out


# ---------------------------------------------------------------------------------------------
# Fourier reference and the trap solution payoff + c_b
# ---------------------------------------------------------------------------------------------


def moments(col: tuple[float, ...], nu: float, tau: float, x: Array) -> tuple[Array, Array, Array]:
    """scale * sum Re(M z^k) / q for k = 0, and sum Re(M), sum Re(z M): u_x - u and derivatives.

    Returns (w, w_x, w_xx) with w = u_x - u = scale*sum Re((1-z) M)/q, and since z(1-z) = q,
    w_x = scale*sum Re(M) (the K*Gamma integrand), w_xx = scale*sum Re(z M).
    """
    kappa, theta, sigma, rho, r = col
    width = CUTOFF / NODES
    t = (np.arange(NODES, dtype=np.float64) + 0.5) * width
    z, q = 0.5 + 1j * t, 0.25 + t * t
    s2 = sigma**2
    b = kappa - rho * sigma * z
    d = np.sqrt(b * b + s2 * q)
    h = -q / (b + d)
    a = -np.expm1(-d * tau)
    w = h * a / (2 * d)
    v = s2 * w
    log_ratio = (
        0.5 * np.log1p(v.real * (2 + v.real) + v.imag**2) + 1j * np.arctan2(v.imag, 1 + v.real)
    ) / s2
    exponent = z * r * tau + kappa * theta * (h * tau - 2 * log_ratio)
    exponent += nu * (-q * a / (2 * d * (1 + v)))
    keep = int(np.flatnonzero(exponent.real > -40.0).max()) + 1  # drop a dead tail
    z, q, exponent = z[:keep], q[:keep], exponent[:keep]
    scale = math.exp(-r * tau) * width / math.pi
    out = np.empty((3, x.size))
    for start in range(0, x.size, 50):
        m = np.exp(np.outer(x[start : start + 50], z) + exponent[None, :])
        out[0, start : start + 50] = scale * np.sum(((1 - z) * m).real / q, axis=1)
        out[1, start : start + 50] = scale * np.sum(m.real, axis=1)
        out[2, start : start + 50] = scale * np.sum((z * m).real, axis=1)
    return out[0], out[1], out[2]


def reference_curves(col: tuple[float, ...], nu: float, tau: float, x: Array) -> dict[str, Array]:
    """Fourier u, Delta, K*Gamma (same expressions as ``deep_svm.reference.fourier``)."""
    kappa, theta, sigma, rho, r = col
    width = REF_CUTOFF / REF_NODES
    t = (np.arange(REF_NODES, dtype=np.float64) + 0.5) * width
    z, q = 0.5 + 1j * t, 0.25 + t * t
    s2 = sigma**2
    b = kappa - rho * sigma * z
    d = np.sqrt(b * b + s2 * q)
    h = -q / (b + d)
    a = -np.expm1(-d * tau)
    v = s2 * h * a / (2 * d)
    log_ratio = (
        0.5 * np.log1p(v.real * (2 + v.real) + v.imag**2) + 1j * np.arctan2(v.imag, 1 + v.real)
    ) / s2
    exponent = z * r * tau + kappa * theta * (h * tau - 2 * log_ratio)
    exponent += nu * (-q * a / (2 * d * (1 + v)))
    scale = math.exp(-r * tau) * width / math.pi
    u, delta, kg = (np.empty(x.size) for _ in range(3))
    for start in range(0, x.size, 50):
        s = slice(start, start + 50)
        m = np.exp(np.outer(x[s], z) + exponent[None, :])
        y = np.exp(x[s])
        u[s] = y - scale * np.sum(m.real / q, axis=1)
        delta[s] = 1 - scale * np.sum((z * m).real / q, axis=1) / y
        kg[s] = scale * np.sum(m.real, axis=1) / y**2
    return {"u": u, "delta": delta, "kg": kg}


def trap_curves(
    col: tuple[float, ...], nu: float, tau: float, x: Array, nodes: int = CB_NODES
) -> dict[str, Array]:
    """payoff + c_b, with c_b = r int_0^tau (u_x - u)(x, s) ds (B03 section 8), s = tau t^2."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    t, w = 0.5 * (t + 1.0), 0.5 * w
    total = np.zeros((3, x.size))
    for ti, wi in zip(t, w, strict=True):
        total += wi * 2.0 * tau * ti * np.stack(moments(col, nu, float(tau * ti * ti), x))
    c, cx, cxx = col[4] * total
    pay = np.where(x > 0, np.expm1(x), 0.0)
    return {
        "u": pay + c,
        "delta": np.where(x > 0, 1.0, 0.0) + np.exp(-x) * cx,
        "kg": np.exp(-2 * x) * (cxx - cx),
        "c_b": c,
    }


def reference_self_check() -> float:
    """The vectorized reference against the audited scalar pricer (u, Delta, K*Gamma)."""
    worst = 0.0
    for column, col in enumerate(COLUMNS):
        x = np.array([-2.0, -0.5, -0.005, 0.4, 2.0])
        got = reference_curves(col, 0.0421, 0.4864, x)
        for i, xi in enumerate(x):
            kappa, theta, sigma, rho, r = col
            point = Point(
                point_id="check", case_id=f"b11-{column}", kappa=kappa, theta=theta,
                sigma=sigma, rho=rho, r=r, x=float(xi), nu=0.0421, tau=0.4864, strike=1.0,
            )  # fmt: skip
            ref = fourier(point)
            assert ref.delta is not None and ref.k_gamma is not None
            pairs = (("u", ref.u), ("delta", ref.delta), ("kg", ref.k_gamma))
            worst = max(worst, *(abs(float(got[n][i]) - v) for n, v in pairs))
    return worst


def trap_self_check() -> dict[str, float]:
    """Quadrature refinement and finite differences of c_b, at the first column's B02 state."""
    x = np.array([-0.3, -0.05, -0.005, 0.005, 0.05, 0.3])
    col, nu, tau = COLUMNS[0], 0.0422, 0.4845
    base = trap_curves(col, nu, tau, x)
    fine = trap_curves(col, nu, tau, x, 96)
    h = 1e-4
    up, down = trap_curves(col, nu, tau, x + h), trap_curves(col, nu, tau, x - h)
    pay = np.where(x > 0, np.expm1(x), 0.0)
    pay_up = np.where(x > 0, np.expm1(x + h), 0.0)
    pay_dn = np.where(x > 0, np.expm1(x - h), 0.0)
    cp, cm, c0 = up["u"] - pay_up, down["u"] - pay_dn, base["u"] - pay
    dx, dxx = (cp - cm) / (2 * h), (cp - 2 * c0 + cm) / h**2
    delta_fd = np.where(x > 0, 1.0, 0.0) + np.exp(-x) * dx
    kg_fd = np.exp(-2 * x) * (dxx - dx)
    return {
        "u_48_vs_96": float(np.abs(base["u"] - fine["u"]).max()),
        "delta_48_vs_96": float(np.abs(base["delta"] - fine["delta"]).max()),
        "kg_48_vs_96": float(np.abs(base["kg"] - fine["kg"]).max()),
        "delta_vs_fd": float(np.abs(base["delta"] - delta_fd).max()),
        "kg_vs_fd": float(np.abs(base["kg"] - kg_fd).max()),
    }


# ---------------------------------------------------------------------------------------------
# States and model evaluation
# ---------------------------------------------------------------------------------------------


def plausible_states(column: int) -> list[dict[str, Any]]:
    """B02's refined fits and stored plausible grid states that include this column."""
    fits = json.loads(B02.read_text())["fig3"]["fits"]
    groups = [f"column{column + 1}", "shared", f"column{column + 1}_price_delta_only"]
    if column < 2:
        groups.append("shared_columns_1_2")
    states: list[dict[str, Any]] = []
    seen: set[tuple[float, float, float]] = set()
    for group in groups:
        fit = fits[group]
        found = [("refined", fit["refined"])]
        found += [("grid", s) for s in fit.get("plausible_grid_states", [])]
        for kind, s in found:
            key = (round(s["nu"], 5), round(s["tau"], 5), round(s["K"], 4))
            if key not in seen:
                seen.add(key)
                states.append(
                    {"nu": s["nu"], "tau": s["tau"], "K": s["K"], "source": f"{group}:{kind}"}
                )
    return states


def model_curves(model: Any, col: tuple[float, ...], nu: float, tau: float) -> dict[str, Any]:
    n = XG.size
    branch = torch.tensor(col, dtype=F64).repeat(n, 1)
    trunk = torch.stack(
        [torch.as_tensor(XG), torch.full((n,), nu, dtype=F64), torch.full((n,), tau, dtype=F64)], 1
    )
    u, delta, kg = (v.detach().numpy() for v in greeks(model, branch, trunk))
    zero = torch.tensor([[0.0, nu, tau]], dtype=F64)
    left, right = delta_one_sided_limits(model, branch[:1], zero)
    return {"u": u, "delta": delta, "kg": kg, "left": float(left), "right": float(right)}


def rmse(a: Array, b: Array, mask: NDArray[np.bool_] | None = None) -> float:
    d = a - b if mask is None else (a - b)[mask]
    return float(np.sqrt(np.mean(d**2)))


def lobes(gamma: Array) -> dict[str, float]:
    left, right = XG < 0, XG > 0
    i = int(np.argmax(np.where(left, gamma, -np.inf)))
    j = int(np.argmin(np.where(right, gamma, np.inf)))
    return {
        "peak": float(gamma[i]),
        "peak_x": float(XG[i]),
        "trough": float(gamma[j]),
        "trough_x": float(XG[j]),
    }


def peak_error(err: Array) -> dict[str, float]:
    i = int(np.argmax(err))
    return {"peak": float(err[i]), "x": float(XG[i])}


def evaluate_state(
    column: int,
    state: dict[str, Any],
    models: dict[str, Any],
    orig: dict[str, Any],
    with_trap: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """All numbers for one column at one state, plus the curves."""
    col = COLUMNS[column]
    nu, tau, k = state["nu"], state["tau"], state["K"]
    ref = reference_curves(col, nu, tau, XG)
    trap = trap_curves(col, nu, tau, XG) if with_trap else None
    curves = orig["curves"]
    o = {row: on_grid(curves[(column, row, "nn")], XG) for row in ("price", "delta", "gamma")}
    bound = {row: orig["info"][f"{column}:{row}"]["simplify_bound"] for row in o}
    r_map = {"price": lambda c: k * c["u"], "delta": lambda c: c["delta"]}
    r_map["gamma"] = lambda c: c["kg"] / k
    refs = {row: f(ref) for row, f in r_map.items()}
    traps = {row: f(trap) for row, f in r_map.items()} if trap is not None else {}

    ex, elog = curves[(column, "error", "black")]
    o_peak_i = int(np.argmax(elog))
    o_err = {"peak": float(10 ** elog[o_peak_i]), "x": float(ex[o_peak_i])}
    o_lim = original_limits(curves[(column, "delta", "nn")], bound["delta"])
    o_lobes = lobes(o["gamma"])
    o_over = float(curves[(column, "delta", "nn")][1].max()) - 1.0

    out: dict[str, Any] = {
        "state": state,
        "reference_vs_dashed_rmse": {
            row: rmse(refs[row], on_grid(curves[(column, row, "ref")], XG)) for row in o
        },
        "original": {
            "delta_limits": o_lim,
            "delta_overshoot": o_over,
            "gamma": o_lobes,
            "price_error": o_err,
        },
        "runs": {},
    }
    keep: dict[str, Any] = {"ref": refs, "trap": traps, "orig": o}
    extra = (("trap", None),) if with_trap else ()
    for name, model in (*models.items(), *extra):
        if isinstance(model, str):
            assert model == "payoff"
            pay = np.where(XG > 0, np.expm1(XG), 0.0)
            c = {"price": k * pay, "delta": np.where(XG > 0, 1.0, 0.0), "gamma": np.zeros(XG.size)}
            left, right = 0.0, 1.0
        elif model is None:
            c = traps
            left = float(trap_curves(col, nu, tau, np.array([-1e-6]))["delta"][0])
            right = float(trap_curves(col, nu, tau, np.array([1e-6]))["delta"][0])
        else:
            m = model_curves(model, col, nu, tau)
            c = {row: f(m) for row, f in r_map.items()}
            left, right = m["left"], m["right"]
            keep[name] = c
        err = peak_error(np.abs(c["price"] - refs["price"]))
        lob = lobes(c["gamma"])
        dist: dict[str, Any] = {}
        for row in ("price", "delta", "gamma"):
            for label, mask in (("all", None), ("band", BAND)):
                to_run = rmse(o[row], c[row], mask)
                to_ref = rmse(o[row], refs[row], mask)
                dist[f"{row}_{label}"] = {
                    "orig_to_run": to_run,
                    "orig_to_ref": to_ref,
                    "ratio": to_run / to_ref,
                    "max_abs": float(
                        np.abs(o[row] - c[row])[mask if mask is not None else slice(None)].max()
                    ),
                }
        jump = right - left
        xs = np.array([-2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0])
        floor = np.maximum(np.abs(c["price"] - refs["price"]), 1e-19)
        log_diff = np.log10(floor) - np.interp(XG, ex, elog)
        near = [int(i) for i in (198, 199, 200, 201)]  # x = -0.015, -0.005, 0.005, 0.015
        ratio_err = o_err["peak"] / err["peak"]
        c1 = abs(jump - 1) <= o_lim["jump_error"] and abs(o_lim["jump"] - 1) <= o_lim["jump_error"]
        ratio2 = dist["delta_band"]["ratio"]
        signs = all(v > 0 for v in (lob["peak"], o_lobes["peak"])) and all(
            v < 0 for v in (lob["trough"], o_lobes["trough"])
        )
        rel = {key: abs(lob[key] - o_lobes[key]) / abs(o_lobes[key]) for key in ("peak", "trough")}
        c3 = signs and max(rel.values()) <= 0.3
        c4 = 1 / 1.5 <= ratio_err <= 1.5 and abs(err["x"]) <= 0.02 and abs(o_err["x"]) <= 0.02
        out["runs"][name] = {
            "delta_limits": {"left": left, "right": right, "jump": jump},
            "delta_overshoot": float(max(c["delta"].max(), right)) - 1.0,
            "gamma": lob,
            "gamma_rel_diff": rel,
            "price_error": err,
            "error_curve": {
                "x": xs.tolist(),
                "log10_original": np.interp(xs, ex, elog).tolist(),
                "log10_run": np.interp(xs, XG, np.log10(floor)).tolist(),
                "median_abs_log10_diff": float(np.median(np.abs(log_diff))),
                "median_abs_log10_diff_band": float(np.median(np.abs(log_diff)[BAND])),
            },
            "gamma_next_to_strike": {
                "x": [float(XG[i]) for i in near],
                "original_vertical_bound": [
                    vertical_bound(
                        curves[(column, "gamma", "nn")],
                        float(XG[i]),
                        orig["info"][f"{column}:gamma"]["pt_per_unit"],
                    )
                    for i in near
                ],
                "original": [float(o["gamma"][i]) for i in near],
                "run": [float(c["gamma"][i]) for i in near],
            },
            "price_error_ratio_orig_over_run": ratio_err,
            "distance": dist,
            "criteria": {
                "c1": {"pass": bool(c1), "value": jump},
                "c2": {"pass": bool(ratio2 <= 0.2), "value": ratio2},
                "c3": {"pass": bool(c3), "value": max(rel.values()), "signs": bool(signs)},
                "c4": {"pass": bool(c4), "value": ratio_err},
            },
        }
    return out, keep


def summarise(states: list[dict[str, Any]], name: str) -> dict[str, Any]:
    out = {}
    for crit in ("c1", "c2", "c3", "c4"):
        passes = [s["runs"][name]["criteria"][crit]["pass"] for s in states]
        values = [s["runs"][name]["criteria"][crit]["value"] for s in states]
        verdict = "pass" if all(passes) else ("fail" if not any(passes) else "state-dependent")
        out[crit] = {
            "verdict": verdict,
            "states_passing": sum(passes),
            "states": len(passes),
            "min": min(values),
            "max": max(values),
        }
    return out


def span(states: list[dict[str, Any]], *path: str) -> list[float]:
    values = []
    for s in states:
        v: Any = s
        for key in path:
            v = v[key]
        values.append(v)
    return [min(values), max(values)]


def cmd_fig3(figures: Path, runs: dict[str, Path]) -> None:
    orig = digitize_fig3(figures / "price_resid_greeks_grid.pdf")
    models = {n: model_from_checkpoint(p / "ckpt_final.pt")[0] for n, p in runs.items()}
    result: dict[str, Any] = {
        "digitization": orig["info"],
        "trap_check": trap_self_check(),
        "reference_vs_scalar_max_abs": reference_self_check(),
    }
    arrays: dict[str, Any] = {}
    columns = []
    for column in range(3):
        states = []
        listed = plausible_states(column)
        nu, tau, k = FALLBACK
        listed.append({"nu": nu, "tau": tau, "K": k, "source": "a7_fallback"})
        for i, state in enumerate(listed):
            numbers, curves = evaluate_state(column, state, models, orig)
            states.append(numbers)
            own = state["source"] == f"column{column + 1}:refined"
            if own:
                for key, rows in curves.items():
                    for row, values in rows.items():
                        arrays[f"{column}:{key}:{row}"] = values
            print(f"column {column + 1} state {i + 1}/{len(listed)} {state['source']}", flush=True)
        plausible = [s for s in states if s["state"]["source"] != "a7_fallback"]
        summary = {name: summarise(plausible, name) for name in (*runs, "trap")}
        ranges: dict[str, Any] = {}
        for name in (*runs, "trap"):
            keys: list[tuple[str, ...]] = [
                ("delta_limits", "left"),
                ("delta_limits", "right"),
                ("delta_overshoot",),
            ]
            keys += [("gamma", k_) for k_ in ("peak", "peak_x", "trough", "trough_x")]
            keys += [("price_error", "peak"), ("price_error", "x")]
            keys += [("price_error_ratio_orig_over_run",)]
            keys += [("gamma_rel_diff", "peak"), ("gamma_rel_diff", "trough")]
            for row in ("price", "delta", "gamma"):
                for label in ("all", "band"):
                    for q in ("orig_to_run", "orig_to_ref", "ratio", "max_abs"):
                        keys.append(("distance", f"{row}_{label}", q))
            ranges[name] = {".".join(k_): span(plausible, "runs", name, *k_) for k_ in keys}
        columns.append(
            {
                "summary": summary,
                "summary_refined": {
                    name: summarise(
                        [s for s in plausible if s["state"]["source"].endswith(":refined")], name
                    )
                    for name in (*runs, "trap")
                },
                "ranges": ranges,
                "plausible_states": [s["state"] for s in plausible],
                "n_plausible": len(plausible),
                "primary": next(
                    s for s in states if s["state"]["source"] == f"column{column + 1}:refined"
                ),
                "a7_fallback": states[-1],
                "reference_vs_dashed_rmse": {
                    row: span(plausible, "reference_vs_dashed_rmse", row)
                    for row in ("price", "delta", "gamma")
                },
            }
        )
    for (column, row, kind), (x, y) in orig["curves"].items():
        arrays[f"{column}:vertices:{row}:{kind}:x"] = x
        arrays[f"{column}:vertices:{row}:{kind}:y"] = y
    result["columns"] = columns
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fig3.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(OUT / "fig3_curves.npz", **arrays)


# ---------------------------------------------------------------------------------------------
# Figure 2
# ---------------------------------------------------------------------------------------------


def digitize_fig2(pdf: Path) -> dict[str, Curve]:
    text = content(pdf)
    paths = [s for s in strokes(text) if s["clip"] is not None and len(s["v"]) > 100]
    x0 = paths[0]["clip"][0]
    xt = []
    for m in re.finditer(r"([\d.]+) ([\d.]+) m\n([\d.]+) ([\d.]+) l\n\s*\nB", text):
        xa, ya, xb, yb = (float(g) for g in m.groups())
        if xa == xb and abs(yb - ya - 5.0) < 1e-6:  # bottom major x ticks, 0 .. 14000
            xt.append(xa)
    xt = sorted(set(xt))
    yt = y_ticks(text, x0)
    assert len(xt) == 8 and len(yt) == 5, (xt, yt)
    per_iter = (xt[-1] - xt[0]) / 14000.0
    decade = float(np.mean(np.diff(yt)))  # major ticks 1e-5 .. 1e-1
    out = {}
    for s in paths:
        v = s["v"]
        out["adam" if colour(s["rgb"]) == "nn" else "lbfgs"] = (
            (v[:, 0] - xt[0]) / per_iter,
            -5.0 + (v[:, 1] - yt[0]) / decade,
        )
    return out


def moving_mean(v: Array, window: int) -> Array:
    c = np.concatenate([[0.0], np.cumsum(v)])
    return (c[window:] - c[:-window]) / window


def cmd_fig2(figures: Path, runs: dict[str, Path]) -> None:
    orig = digitize_fig2(figures / "loss.pdf")
    ax, ay = orig["adam"]
    lx, ly = orig["lbfgs"]
    result: dict[str, Any] = {
        "original": {
            "adam_end_x": float(ax[-1]),
            "adam_end": float(10 ** ay[-1]),
            "final_x": float(lx[-1]),
            "final": float(10 ** ly[-1]),
            "adam_at": {str(i): float(10 ** np.interp(i, ax, ay)) for i in (500, 2000, 5000)},
            "lbfgs_at": {
                str(i): float(10 ** np.interp(10000 + i, lx, ly))
                for i in (250, 1000, 2500, 4000, 4750)
            },
        },
        "runs": {},
    }
    arrays = {"orig_adam_x": ax, "orig_adam_y": ay, "orig_lbfgs_x": lx, "orig_lbfgs_y": ly}
    for name, path in runs.items():
        history = json.loads((path / "history.json").read_text())
        summary = json.loads((path / "summary.json").read_text())
        total = np.array([e["total"] for e in history["adam"]])
        lb = np.array(history["lbfgs_closures"])
        ma = moving_mean(total, 100)
        adam_end, final = float(ma[-1]), float(summary["phases"]["final"]["total"])
        o = result["original"]
        ratios = {
            "adam_end_ma100_over_orig": adam_end / o["adam_end"],
            "adam_end_whole_pool_over_orig": float(lb[0, 1]) / o["adam_end"],
            "final_over_orig": final / o["final"],
        }
        passes = all(
            1 / 3 <= ratios[k] <= 3 for k in ("adam_end_ma100_over_orig", "final_over_orig")
        )
        events = []
        for step in range(500, 10000, 500):  # step i is the loss before update i's RAR
            before = float(total[step - 100 : step].mean())
            after = float(total[step : step + 20].mean())
            events.append(after / before)
        result["runs"][name] = {
            "adam_end_ma100": adam_end,
            "adam_end_whole_pool": float(lb[0, 1]),  # first L-BFGS closure, frozen pools
            "adam_end_last_minibatch": summary["phases"]["adam_end"]["total"],
            "final": final,
            "ratios": ratios,
            "c5_pass": passes,
            "ma100_at": {str(i): float(ma[i - 100]) for i in (500, 2000, 5000)},
            "lbfgs_at": {
                str(i): float(np.interp(i, lb[:, 0], lb[:, 1]))
                for i in (250, 1000, 2500, 4000, 4750)
            },
            "rar_jump_median_ratio": float(np.median(events)),
            "rar_jump_max_ratio": float(max(events)),
        }
        arrays[f"{name}_adam"] = ma
        arrays[f"{name}_lbfgs"] = lb[:, :2]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fig2.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(OUT / "fig2_curves.npz", **arrays)


# ---------------------------------------------------------------------------------------------
# Figure 4
# ---------------------------------------------------------------------------------------------

TOP_TAU = (0.10, 0.35, 0.50)
BOTTOM = (
    (1.38, 0.18, 0.83, -0.27, 0.10),
    (0.14, 0.17, 0.38, -0.71, 0.07),
    (1.04, 0.10, 0.41, -0.86, 0.04),
)
PRINTED = (7.565e-11, 1.805e-10, 3.003e-10, 1.4e-8, 4.4e-9, 1.1e-11)
PANELS = ("top_left", "top_mid", "top_right", "bot_left", "bot_mid", "bot_right")
PANEL_NOTE = {"bot_left": " (r = 0.10, outside Table I)", "bot_mid": " (kappa = 0.14, outside)"}
XM = np.linspace(-2.0, 2.0, 201)
NM = np.linspace(0.0, 0.8, 81)
INBOX = (NM >= 0.01) & (NM <= 0.4)  # the training range of nu


def pdf_string(raw: bytes) -> bytes:
    """Decode the body of a PDF literal string."""
    escapes = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f"}
    out, i = bytearray(), 0
    while i < len(raw):
        c = raw[i : i + 1]
        if c != b"\\":
            out += c
            i += 1
            continue
        n = raw[i + 1 : i + 2]
        if n in b"01234567":
            m = re.match(rb"[0-7]{1,3}", raw[i + 1 :])
            assert m
            out.append(int(m.group(0), 8))
            i += 1 + len(m.group(0))
        else:
            out += b"" if n == b"\n" else escapes.get(n, n)
            i += 2
    return bytes(out)


def indexed_image(obj: bytes) -> NDArray[np.float64]:
    """An indexed, PNG-predicted PDF image XObject as an RGB array (via a PNG wrapper)."""
    head = obj.split(b"stream\n", 1)[0]
    width = int(re.search(rb"/Width (\d+)", head).group(1))  # type: ignore[union-attr]
    height = int(re.search(rb"/Height (\d+)", head).group(1))  # type: ignore[union-attr]
    pal = re.search(rb"/Indexed /DeviceRGB (\d+)\s*\((.*)\)\s*\]", head, re.S)
    assert pal
    table = pdf_string(pal.group(2))
    assert len(table) == 3 * (int(pal.group(1)) + 1), len(table)

    def chunk(tag: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(tag + body)
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", crc)

    data = zlib.decompressobj().decompress(stream_bytes(obj))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 3, 0, 0, 0))
        + chunk(b"PLTE", table)
        + chunk(b"IDAT", zlib.compress(data))
        + chunk(b"IEND", b"")
    )
    with tempfile.NamedTemporaryFile(suffix=".png") as fh:
        fh.write(png)
        fh.flush()
        return np.asarray(mpimg.imread(fh.name), dtype=np.float64)[..., :3]


def digitize_fig4(pdf: Path) -> dict[str, Any]:
    """log10 MSE of the six maps, sampled on (XM, NM), read through the figure's colour bar."""
    objs = pdf_objects(pdf)
    text = content(pdf)
    table = next(o for o in objs.values() if b"/I1 " in o and b"/I7 " in o)
    ids = {int(a): int(b) for a, b in re.findall(rb"/I(\d) (\d+) 0 R", table)}
    images = {i: indexed_image(objs[n]) for i, n in ids.items()}
    place = re.search(r"q ([\d.]+) 0 0 ([\d.]+) ([\d.]+) ([\d.]+) cm /I7 Do Q", text)
    assert place
    _, height, _, bottom = (float(g) for g in place.groups())
    # Colour-bar labels are 10^-5, 10^-9, ...: match each label's baseline to its tick.
    labels = []
    for m in re.finditer(r"1 0 -0 1 ([\d.]+) ([\d.]+) cm\nBT\n(.*?)ET", text, re.S):
        if float(m.group(1)) > 1030:
            digits = re.findall(r"/F1 [\d.]+ Tf|\((\d)\) Tj", m.group(3))
            joined = "".join(d for d in digits if d)
            if joined.startswith("10"):
                labels.append((float(m.group(2)), -int(joined[2:])))
    ticks = []
    for m in re.finditer(r"([\d.]+) ([\d.]+) m\n([\d.]+) ([\d.]+) l\n\s*\nB", text):
        xa, ya, xb, yb = (float(g) for g in m.groups())
        if ya == yb and xa > 1030:
            ticks.append(ya)
    assert len(labels) >= 5, labels
    pairs = [(min(ticks, key=lambda t: abs(t - (y + 3.0))), v) for y, v in labels]
    slope, intercept = np.polyfit([p[0] for p in pairs], [p[1] for p in pairs], 1)
    fit_error = float(max(abs(slope * y + intercept - v) for y, v in pairs))
    bar = images[7].mean(axis=1)  # top row is the largest value
    rows = bar.shape[0]
    bar_log = intercept + slope * (bottom + height * (1 - (np.arange(rows) + 0.5) / rows))
    colours, inverse = np.unique(bar.round(6), axis=0, return_inverse=True)
    colour_log = np.array([bar_log[inverse.ravel() == i].mean() for i in range(len(colours))])
    maps, worst = [], 0.0
    for i in range(1, 7):
        img = images[i]
        h, w = img.shape[:2]
        cols = np.clip(((XM + 2) / 4 * w).astype(int), 0, w - 1)
        lines = np.clip(((1 - NM / 0.8) * h).astype(int), 0, h - 1)
        pixels = img[np.ix_(lines, cols)].reshape(-1, 3)
        dist = ((pixels[:, None, :] - colours[None, :, :]) ** 2).sum(axis=2)
        best = np.argmin(dist, axis=1)
        worst = max(worst, float(np.sqrt(dist[np.arange(best.size), best]).max()))
        maps.append(colour_log[best].reshape(NM.size, XM.size))
    return {
        "maps": np.stack(maps),
        "info": {
            "labels": sorted(v for _, v in labels),
            "label_fit_max_error_decades": fit_error,
            "vmin_log10": float(bar_log.min()),
            "vmax_log10": float(bar_log.max()),
            "colour_levels": len(colours),
            "decades_per_level": float((bar_log.max() - bar_log.min()) / (len(colours) - 1)),
            "max_rgb_distance_to_colour_bar": worst,
            "image_pixels": [images[1].shape[1], images[1].shape[0]],
        },
    }


def draws(n: int, seed: int, feller: bool) -> Array:
    rng = np.random.default_rng(seed)
    low = np.array([0.5, 0.01, 0.1, -0.95, 0.0])
    high = np.array([3.0, 0.20, 1.0, -0.05, 0.08])
    kept = np.empty((0, 5))
    while len(kept) < n:
        p = low + (high - low) * rng.random((4 * n, 5))
        if feller:
            p = p[2 * p[:, 0] * p[:, 1] > p[:, 2] ** 2]
        kept = np.concatenate([kept, p])
    return kept[:n]


def residual_squared(model: Any, branch: Array, trunk: Array) -> Array:
    out = np.empty(len(trunk))
    for start in range(0, len(trunk), CHUNK):
        s = slice(start, start + CHUNK)
        e = residual(
            model,
            torch.as_tensor(branch[s]),
            torch.as_tensor(trunk[s]),
            create_graph=False,
        )
        out[s] = (e.detach().numpy()) ** 2
    return out


def map_over_parameters(model: Any, x: Array, nu: Array, tau: float, params: Array) -> Array:
    """mean_mu e^2 on the (nu, x) grid at one tau, with common draws."""
    xx, nn = np.meshgrid(x, nu)
    points = np.stack([xx.ravel(), nn.ravel(), np.full(xx.size, tau)], axis=1)
    total = np.zeros(len(points))
    for p in params:
        total += residual_squared(model, np.tile(p, (len(points), 1)), points)
    return (total / len(params)).reshape(nu.size, x.size)


def map_over_tau(model: Any, x: Array, nu: Array, params: tuple[float, ...], n_tau: int) -> Array:
    xx, nn = np.meshgrid(x, nu)
    total = np.zeros(xx.size)
    branch = np.tile(params, (xx.size, 1))
    for tau in np.linspace(0.0, 1.0, n_tau):
        points = np.stack([xx.ravel(), nn.ravel(), np.full(xx.size, tau)], axis=1)
        total += residual_squared(model, branch, points)
    return (total / n_tau).reshape(nu.size, x.size)


def reductions(m: Array) -> dict[str, float]:
    log = np.log10(np.maximum(m, 1e-300))
    return {
        "arithmetic_mean": float(m.mean()),
        "geometric_mean": float(10 ** log.mean()),
        "median": float(10 ** np.median(log)),
    }


def structure(log: Array) -> dict[str, float]:
    """Ridge at the strike and concentration at low variance, on log10 maps."""
    strike = np.abs(XM) <= 0.05
    near = np.abs(XM) <= 0.5
    low = NM <= 0.05
    off = (np.abs(XM) >= 0.5) & (np.abs(XM) <= 1.5)
    argmax = XM[near][np.argmax(log[:, near], axis=1)]
    return {
        "strike_minus_off_decades": float(log[:, strike].mean() - log[:, off].mean()),
        "lownu_atm_minus_inbox_atm_decades": float(
            log[np.ix_(low, strike)].mean() - log[np.ix_(INBOX, strike)].mean()
        ),
        "median_ridge_x": float(np.median(argmax)),
        "max_x": float(XM[np.unravel_index(np.argmax(log), log.shape)[1]]),
        "max_nu": float(NM[np.unravel_index(np.argmax(log), log.shape)[0]]),
        "max_log10": float(log.max()),
        "min_log10": float(log.min()),
    }


def compare_maps(
    orig: Array, mine: Array, vmin: float, vmax: float, rows: NDArray[np.bool_]
) -> dict[str, float]:
    a, b = orig[rows], np.clip(np.log10(np.maximum(mine[rows], 1e-300)), vmin, vmax)
    region = np.abs(XM) <= 0.5
    return {
        "correlation_log10": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
        "median_signed_diff_decades": float(np.median(b - a)),
        "median_abs_diff_decades": float(np.median(np.abs(b - a))),
        "median_abs_diff_decades_near_strike": float(np.median(np.abs(b - a)[:, region])),
    }


def cmd_fig4(figures: Path, runs: dict[str, Path], only: tuple[str, ...]) -> None:
    orig = digitize_fig4(figures / "avg_losses_3x2.pdf")
    info, maps = orig["info"], orig["maps"]
    OUT.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "digitization": info,
        "printed_mse": dict(zip(PANELS, PRINTED, strict=True)),
        "original": {
            panel: {
                **reductions(10 ** maps[i]),
                **structure(maps[i]),
                "in_domain": reductions(10 ** maps[i][INBOX]),
                "beyond_nu_040": reductions(10 ** maps[i][NM > 0.4]),
            }
            for i, panel in enumerate(PANELS)
        },
        "runs": {},
    }
    arrays: dict[str, Any] = {"orig": maps}
    feller, any_ = draws(512, 20261221, True), draws(256, 20261222, False)
    centres_x = 0.5 * (XM[1:] + XM[:-1])
    centres_n = 0.5 * (NM[1:] + NM[:-1])
    for name in only:
        model, _ = model_from_checkpoint(runs[name] / "ckpt_final.pt")
        base, variants = [], {"no_feller": [], "doubled": [], "cell_centres": []}
        for tau in TOP_TAU:
            first = map_over_parameters(model, XM, NM, tau, feller[:256])
            second = map_over_parameters(model, XM, NM, tau, feller[256:])
            base.append(first)
            variants["doubled"].append(0.5 * (first + second))
            variants["no_feller"].append(map_over_parameters(model, XM, NM, tau, any_))
            variants["cell_centres"].append(
                map_over_parameters(model, centres_x, centres_n, tau, feller[:256])
            )
            print(f"{name} fig4 top tau={tau}", flush=True)
        for params in BOTTOM:
            base.append(map_over_tau(model, XM, NM, params, 101))
            variants["doubled"].append(map_over_tau(model, XM, NM, params, 201))
            variants["cell_centres"].append(map_over_tau(model, centres_x, centres_n, params, 101))
            print(f"{name} fig4 bottom {params}", flush=True)
        variants["no_feller"] += base[3:]
        panels: dict[str, Any] = {}
        for i, panel in enumerate(PANELS):
            log = np.log10(np.maximum(base[i], 1e-300))
            red = reductions(base[i])
            panels[panel] = {
                **red,
                **structure(log),
                "printed_over_run": {k: PRINTED[i] / v for k, v in red.items()},
                "variants": {k: reductions(v[i]) for k, v in variants.items()},
                "in_domain": reductions(base[i][INBOX]),
                "beyond_nu_040": reductions(base[i][NM > 0.4]),
                "vs_original": compare_maps(
                    maps[i], base[i], info["vmin_log10"], info["vmax_log10"], NM >= 0
                ),
                "vs_original_in_domain": compare_maps(
                    maps[i], base[i], info["vmin_log10"], info["vmax_log10"], INBOX
                ),
            }
        result["runs"][name] = panels
        arrays[name] = np.stack(base)
        (OUT / "fig4.json").write_text(json.dumps(result, indent=1))
        np.savez_compressed(OUT / "fig4_maps.npz", **arrays)


# ---------------------------------------------------------------------------------------------
# Post hoc checks (added at review, after the criteria had been applied; none changes a verdict)
# ---------------------------------------------------------------------------------------------

PILOTS = Path.home() / "deep-svm-runs/b04m_pilot"  # PILOT: warp B, L-BFGS cut at 500
TROUGH_CHECKPOINTS = (
    "ckpt_adam_end",
    "ckpt_lbfgs_000250",
    "ckpt_lbfgs_001000",
    "ckpt_lbfgs_002500",
    "ckpt_lbfgs_004000",
    "ckpt_final",
)


def discriminating_power(orig: dict[str, Any], run: Path) -> dict[str, Any]:
    """C1 to C4 for models that are not the reconstruction, over the same plausible states."""
    models: dict[str, Any] = {"payoff": "payoff"}
    models["R_adam_end"] = model_from_checkpoint(run / "ckpt_adam_end.pt")[0]
    for pilot in ("ctl", "bs", "a010", "a030"):
        models[pilot] = model_from_checkpoint(PILOTS / pilot / "ckpt_final.pt")[0]
    out: dict[str, Any] = {name: [] for name in models}
    for column in range(3):
        states = [
            evaluate_state(column, state, models, orig, with_trap=False)[0]
            for state in plausible_states(column)
        ]
        primary = next(s for s in states if s["state"]["source"] == f"column{column + 1}:refined")
        for name in models:
            entry = summarise(states, name)
            entry["c3"]["states_with_signs"] = sum(
                s["runs"][name]["criteria"]["c3"]["signs"] for s in states
            )
            entry["c2"]["primary"] = primary["runs"][name]["criteria"]["c2"]["value"]
            out[name].append(entry)
        print(f"post hoc: discriminating power, column {column + 1}", flush=True)
    return out


def strike_and_wing(orig: dict[str, Any], run: Path) -> list[dict[str, Any]]:
    """Per column, at B02's column state: bare payoff, L-BFGS stages, far-left wing."""
    out = []
    models = {name: model_from_checkpoint(run / f"{name}.pt")[0] for name in TROUGH_CHECKPOINTS}
    for column in range(3):
        state = plausible_states(column)[0]
        assert state["source"] == f"column{column + 1}:refined"
        col, nu, tau, k = COLUMNS[column], state["nu"], state["tau"], state["K"]
        ref = reference_curves(col, nu, tau, XG)
        delta = on_grid(orig["curves"][(column, "delta", "nn")], XG)
        payoff_delta = np.where(XG > 0, 1.0, 0.0)
        curves = {name: model_curves(m, col, nu, tau) for name, m in models.items()}
        final = curves["ckpt_final"]
        ratios = {
            label: rmse(delta, payoff_delta, mask) / rmse(delta, final["delta"], mask)
            for label, mask in (("all", None), ("band", BAND))
        }
        ex, elog = orig["curves"][(column, "error", "black")]
        err = np.abs(k * (final["u"] - ref["u"]))
        left = XG <= -0.5
        out.append(
            {
                "payoff_over_run_delta_distance": ratios,
                "gamma_extrema": {
                    name: {key: lobes(c["kg"] / k)[key] for key in ("peak", "trough")}
                    for name, c in curves.items()
                },
                "wing": {
                    "at_minus_2": {"original": float(10 ** elog[0]), "run": float(err[0])},
                    "max_x_le_minus_0.5": {
                        "original": float(10 ** np.interp(XG[left], ex, elog).max()),
                        "run": float(err[left].max()),
                    },
                },
            }
        )
    return out


def loss_under_readings(run: Path, original: dict[str, float]) -> dict[str, Any]:
    """Whole-pool loss of the stored checkpoints under other readings of Eqs. 11 to 13."""
    out: dict[str, Any] = {}
    for stage, key in (("ckpt_adam_end", "adam_end"), ("ckpt_final", "final")):
        model, payload = model_from_checkpoint(run / f"{stage}.pt")
        pools = payload["pools"]
        e = {}
        for name in ("interior", "atm"):
            branch = pools[name]["branch"].double().numpy()
            trunk = pools[name]["trunk"].double().numpy()
            e[name] = residual_squared(model, branch, trunk)
        branch_b = pools["boundary"]["branch"].double()
        trunk_b = pools["boundary"]["trunk"].double()
        with torch.no_grad():
            gap = model(branch_b, trunk_b) - boundary_target(branch_b, trunk_b)
        boundary = float((gap**2).mean())

        def term(v: Array) -> float:
            return float(v.mean() + 0.1 * (v**2).mean())

        totals = {
            "as_run": term(e["interior"]) + term(e["atm"]) + boundary,
            "no_atm_term": term(e["interior"]) + boundary,
            "atm_pooled_into_interior": term(np.concatenate([e["interior"], e["atm"]])) + boundary,
        }
        out[key] = {
            name: {"total": v, "over_original": v / original[key]} for name, v in totals.items()
        }
    return out


def box_and_feller(run: Path) -> dict[str, Any]:
    """Which plotted parameter sets lie inside Table I and pass Feller; what training saw."""
    payload = model_from_checkpoint(run / "ckpt_final.pt")[1]
    branch = torch.cat([p["branch"] for p in payload["pools"].values()]).numpy()
    low = np.array([0.5, 0.01, 0.1, -0.95, 0.0])
    high = np.array([3.0, 0.20, 1.0, -0.05, 0.08])
    panels = {f"fig3_column_{i + 1}": c for i, c in enumerate(COLUMNS)}
    panels |= {f"fig4_{n}": c for n, c in zip(PANELS[3:], BOTTOM, strict=True)}
    return {
        "training_pools_min_feller_margin": float(
            (2 * branch[:, 0] * branch[:, 1] - branch[:, 2] ** 2).min()
        ),
        "panels": {
            name: {
                "feller_margin": 2 * c[0] * c[1] - c[2] ** 2,
                "inside_table_1": bool(np.all((np.array(c) >= low) & (np.array(c) <= high))),
            }
            for name, c in panels.items()
        },
    }


def derivative_check(run: Path) -> dict[str, float]:
    """Plan A8: autodiff against centred differences in physical coordinates, bottom panels."""
    model = model_from_checkpoint(run / "ckpt_final.pt")[0]
    points = [
        (x, nu, tau)
        for x in (-1.0, -0.2, -0.02, 0.02, 0.2, 1.0)
        for nu in (0.05, 0.2, 0.6)
        for tau in (0.1, 0.5, 0.9)
    ]
    trunk = torch.tensor(points, dtype=F64)
    worst: dict[str, float] = {}
    h = 1e-4
    step = torch.eye(3, dtype=F64) * h
    for params in BOTTOM:
        branch = torch.tensor(params, dtype=F64).repeat(len(points), 1)
        d = derivatives(model, branch, trunk, create_graph=False)

        def u(shift: torch.Tensor, b: torch.Tensor = branch) -> torch.Tensor:
            with torch.no_grad():
                return model(b, trunk + shift)

        dx, dn, dt = step[0], step[1], step[2]
        fd = {
            "u_x": (u(dx) - u(-dx)) / (2 * h),
            "u_nu": (u(dn) - u(-dn)) / (2 * h),
            "u_tau": (u(dt) - u(-dt)) / (2 * h),
            "u_xx": (u(dx) - 2 * u(0 * dx) + u(-dx)) / h**2,
            "u_nunu": (u(dn) - 2 * u(0 * dn) + u(-dn)) / h**2,
            "u_xnu": (u(dx + dn) - u(dx - dn) - u(dn - dx) + u(-dx - dn)) / (4 * h**2),
        }
        for name, value in fd.items():
            gap = float((getattr(d, name) - value).abs().max())
            worst[f"{name}_max_abs_diff"] = max(worst.get(f"{name}_max_abs_diff", 0.0), gap)
    return worst


def cmd_posthoc(figures: Path, runs: dict[str, Path]) -> None:
    orig = digitize_fig3(figures / "price_resid_greeks_grid.pdf")
    two = json.loads((OUT / "fig2.json").read_text())
    original = two["original"]
    result: dict[str, Any] = {
        "note": "post hoc: added at review, after the criteria had been applied",
        "discriminating_power": discriminating_power(orig, runs["R"]),
        "strike_and_wing": strike_and_wing(orig, runs["R"]),
        "loss_readings": {n: loss_under_readings(p, original) for n, p in runs.items()},
        "lbfgs_reduction": {
            "original": original["adam_end"] / original["final"],
            **{n: v["adam_end_whole_pool"] / v["final"] for n, v in two["runs"].items()},
        },
        "box_and_feller": box_and_feller(runs["R"]),
        "derivative_check_fig4_bottom": derivative_check(runs["R"]),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "posthoc.json").write_text(json.dumps(result, indent=1))


def cmd_table(runs: dict[str, Path]) -> None:
    """Compact per-run table of criteria 1 to 5 over the plausible states."""
    three = json.loads((OUT / "fig3.json").read_text())["columns"]
    two = json.loads((OUT / "fig2.json").read_text())["runs"]

    def cell(entry: dict[str, Any], crit: str) -> str:
        e = entry[crit]
        word = {"pass": "pass", "fail": "FAIL", "state-dependent": "dep"}[e["verdict"]]
        counts = f"{e['states_passing']}/{e['states']}"
        if crit == "c1":
            return f"{word} {counts}"
        return f"{word} {counts} [{e['min']:.3g}, {e['max']:.3g}]"

    print("| run | criterion | column 1 | column 2 | column 3 |")
    print("| --- | --- | --- | --- | --- |")
    for name in runs:
        for crit in ("c1", "c2", "c3", "c4"):
            cells = " | ".join(cell(c["summary"][name], crit) for c in three)
            print(f"| {name} | {crit.upper()} | {cells} |")
        v = two[name]
        word = "pass" if v["c5_pass"] else "FAIL"
        print(
            f"| {name} | C5 | {word}: Adam end {v['ratios']['adam_end_ma100_over_orig']:.3g}, "
            f"final {v['ratios']['final_over_orig']:.3g} | | |"
        )
    print("C1-C4: verdict, states passing, [min, max] of the criterion's value. 'dep' = mixed.")


# ---------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------


def split(x: Array, y: Array) -> tuple[Array, Array]:
    """Insert a NaN at x = 0 so no line is drawn across the strike."""
    i = int(np.searchsorted(x, 0.0))
    return np.insert(x, i, 0.0), np.insert(y, i, np.nan)


def cmd_plots(runs: dict[str, Path]) -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    data = np.load(OUT / "fig3_curves.npz")
    style = {
        "ref": ("Reference (Fourier)", "0.6", "--"),
        "trap": ("payoff + c_b", "tab:green", ":"),
        "orig": ("Original DeepSVM (digitized)", "black", "-"),
    }
    palette = itertools.cycle(["tab:red", "tab:blue", "tab:purple", "tab:orange", "tab:brown"])
    for name in runs:
        style[name] = (f"Our {name}", next(palette), "-")
    shown = ["ref", "trap", "orig", "R"]
    for zoom, filename in ((2.0, "b11_fig3_overlay.png"), (0.4, "b11_fig3_zoom.png")):
        fig, axes = plt.subplots(4, 3, figsize=(12, 12), sharex=True)
        for col in range(3):
            for i, row in enumerate(("price", "delta", "gamma")):
                ax = axes[(0, 2, 3)[i], col]
                for key in shown:
                    label, c, ls = style[key]
                    ax.plot(*split(XG, data[f"{col}:{key}:{row}"]), ls, color=c, lw=1.3,
                            label=label)  # fmt: skip
                ax.set_xlim(-zoom, zoom)
                if zoom < 1 and row == "price":
                    ax.set_ylim(-0.02, 0.5)
            ax = axes[1, col]
            ex = data[f"{col}:vertices:error:black:x"]
            ax.semilogy(ex, 10 ** data[f"{col}:vertices:error:black:y"], "k", lw=1.3,
                        label="Original")  # fmt: skip
            for key in ("R", "trap"):
                label, c, ls = style[key]
                err = np.abs(data[f"{col}:{key}:price"] - data[f"{col}:ref:price"])
                ax.semilogy(XG, np.maximum(err, 1e-19), ls, color=c, lw=1.2, label=label)
            ax.set_ylim(1e-19, 1.0) if zoom > 1 else ax.set_ylim(1e-5, 0.3)
            axes[0, col].set_title(f"Column {col + 1} (B02 column state, INFERRED)", fontsize=10)
            axes[3, col].set_xlabel("x = log(S/K)")
        for i, label in enumerate(("Price", "|price error|", "Delta", "Gamma")):
            axes[i, 0].set_ylabel(label)
        axes[0, 0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGDIR / filename, dpi=100)
        plt.close(fig)

    two = np.load(OUT / "fig2_curves.npz")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(two["orig_adam_x"], 10 ** two["orig_adam_y"], "k", label="Original (digitized)")
    ax.semilogy(two["orig_lbfgs_x"], 10 ** two["orig_lbfgs_y"], "k")
    for name in runs:
        ma, lb = two[f"{name}_adam"], two[f"{name}_lbfgs"]
        c = style[name][1]
        ax.semilogy(np.arange(100, 100 + ma.size), ma, color=c, lw=1, label=f"Our {name}")
        ax.semilogy(10000 + lb[:, 0], lb[:, 1], color=c, lw=1)
    ax.axvline(10000, color="0.8", lw=0.8)
    ax.set(xlabel="Iteration (Adam, then L-BFGS)", ylabel="Total loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGDIR / "b11_fig2_loss.png", dpi=100)
    plt.close(fig)

    four = np.load(OUT / "fig4_maps.npz")
    info = json.loads((OUT / "fig4.json").read_text())["digitization"]
    fig, axes = plt.subplots(4, 3, figsize=(13, 13), sharex=True, sharey=True)
    extent = (-2.0, 2.0, 0.0, 0.8)
    im = None
    for i, panel in enumerate(PANELS):
        r, c = divmod(i, 3)
        for block, (label, values) in enumerate(
            (("original", four["orig"][i]), ("our R", np.log10(np.maximum(four["R"][i], 1e-300))))
        ):
            ax = axes[2 * r + block, c]
            im = ax.imshow(values, origin="lower", extent=extent, aspect="auto",
                           vmin=info["vmin_log10"], vmax=info["vmax_log10"])  # fmt: skip
            ax.set_title(f"{label}: {panel}{PANEL_NOTE.get(panel, '')}", fontsize=9)
    assert im is not None
    fig.colorbar(im, ax=axes, label="log10 residual MSE", shrink=0.6)
    fig.savefig(FIGDIR / "b11_fig4_maps.png", dpi=80)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------------------------


def rounded(obj: Any, digits: int = 5) -> Any:
    if isinstance(obj, float):
        return float(f"{obj:.{digits}g}") if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v, digits) for v in obj]
    return obj


def cmd_evidence(runs: dict[str, Path], path: Path) -> None:
    payload = {
        "task": "B11",
        "status": "states INFERRED",
        "runs": {n: p.name for n, p in runs.items()},
        "fig3": json.loads((OUT / "fig3.json").read_text()),
        "fig2": json.loads((OUT / "fig2.json").read_text()),
        "fig4": json.loads((OUT / "fig4.json").read_text()),
        "posthoc": json.loads((OUT / "posthoc.json").read_text()),
    }
    text = json.dumps(rounded(payload), separators=(",", ":"))
    assert len(text) <= 200_000, len(text)
    path.write_text(text + "\n")
    print(f"{path}: {len(text)} bytes")


def main() -> None:
    global OUT, FIGDIR
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    stage_names = ("fig3", "fig2", "fig4", "posthoc", "table", "plots", "evidence")
    parser.add_argument("stage", choices=(*stage_names, "seeds", "all"))
    parser.add_argument(
        "--figures-dir", type=Path, default=Path("docs/original-paper/Final_Report/Figures")
    )
    parser.add_argument("--run", action="append", default=[], help="NAME=run directory")
    parser.add_argument("--fig4-runs", default="R", help="comma-separated run names for Figure 4")
    parser.add_argument("--data-dir", type=Path, default=OUT, help="raw outputs")
    parser.add_argument("--plot-dir", type=Path, default=FIGDIR)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(min(args.threads, 8))
    OUT, FIGDIR = args.data_dir, args.plot_dir
    runs = {"R": PROD / "baseline_r", "B": PROD / "baseline_b"}
    for item in args.run:
        name, sep, path = item.partition("=")
        if not sep or not name or name in ("trap", "orig", "ref"):
            parser.error(f"--run wants NAME=PATH with a new name, got {item!r}")
        runs[name] = Path(path).expanduser()
        if not (runs[name] / "ckpt_final.pt").is_file():
            parser.error(f"no ckpt_final.pt in {runs[name]}")
    groups = {
        "seeds": ("fig3", "fig2", "table"),
        "all": ("fig3", "fig2", "fig4", "posthoc", "table", "plots", "evidence"),
    }
    for stage in groups.get(args.stage, (args.stage,)):
        if stage == "fig3":
            cmd_fig3(args.figures_dir, runs)
        elif stage == "fig2":
            cmd_fig2(args.figures_dir, runs)
        elif stage == "fig4":
            cmd_fig4(args.figures_dir, runs, tuple(args.fig4_runs.split(",")))
        elif stage == "posthoc":
            cmd_posthoc(args.figures_dir, runs)
        elif stage == "table":
            cmd_table(runs)
        elif stage == "plots":
            cmd_plots(runs)
        else:
            cmd_evidence(runs, args.evidence)


if __name__ == "__main__":
    main()
