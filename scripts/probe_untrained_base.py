"""B13: score untrained closed-form bases against the A02 labels, and check their Heston residual.

No network and no training. The question is what a base function already gives before a model is
fitted, because a trained model that loses to its own base has added nothing (B05M).

Bases, all u = C/K with the exact payoff at tau = 0:

    payoff   max(exp(x) - 1, 0)                       Eq. 10's base
    bs       Black-Scholes, total variance nu * tau   the V2-B base, src's own ``base_value``
    iv       Black-Scholes, w = theta tau + (nu - theta) g,  g = (1 - exp(-kappa tau)) / kappa
    iv1      iv + rho sigma I1 B_xw                   iv plus the first-order term in sigma
    iv1w     Black-Scholes at w exp(dw / w)           the same term moved into the variance

``iv1`` is Duhamel's formula applied to iv's rho sigma source. Along the zero-vol-of-vol path
B_xw is a discounted martingale, so it leaves the time integral and only
I1 = int_0^tau (theta + (nu - theta) e^{-kappa s}) g(tau - s) ds remains. It is here to show how
far closed forms go, not as a proposed model. Dividing it by B_w gives a variance shift
dw = rho sigma I1 (1/2 - (x + r tau) / w), linear in x. ``iv1w`` exponentiates dw / w, so the
variance stays positive and both price bounds hold by construction.

Stages: ``residual`` (operator identity and small-tau behaviour), ``grids`` (B05M's bare-base
method on both validation grids), ``external`` (our own uniform panels on the wider domain of
arXiv:2610.19254, NOT that paper's unpublished panel). Labels are read from
``data/a02_labels``; ``sealed_inputs`` is never opened.

    uv run python scripts/probe_untrained_base.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deep_svm.labeling import read_grid_labels
from deep_svm.model import DeepONet, DeepONetConfig, payoff
from deep_svm.reference import FourierSettings, Point, deterministic, fourier

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "data/a02_labels"
EVIDENCE = ROOT / "docs/campaigns/2026-12-phase-b/results/B13_evidence.json"
BASES = ("payoff", "bs", "iv", "iv1", "iv1w")
FIELDS = ("kappa", "theta", "sigma", "rho", "r", "x", "nu", "tau")
OUTPUTS = ("u", "delta", "k_gamma")
# arXiv:2610.19254 section 5: uniform and independent, Feller failures kept.
EXTERNAL_BOX = {
    "kappa": (0.5, 3.0), "theta": (0.01, 1.0), "sigma": (0.1, 1.0), "rho": (-0.9, 0.1),
    "r": (0.0, 0.2), "x": (-2.0, 2.0), "nu": (0.1, 1.0), "tau": (0.0, 5.0),
}  # fmt: skip
Row = dict[str, torch.Tensor]


def _g(q: Row) -> torch.Tensor:
    return -torch.expm1(-q["kappa"] * q["tau"]) / q["kappa"]


def _black_scholes(x: torch.Tensor, w: torch.Tensor, rt: torch.Tensor) -> torch.Tensor:
    s = torch.sqrt(w)
    d1 = (x + rt + w / 2) / s
    return torch.exp(x) * torch.special.ndtr(d1) - torch.exp(-rt) * torch.special.ndtr(d1 - s)


def base_price(name: str, q: Row) -> torch.Tensor:
    """u of one untrained base. Needs tau > 0 except for ``payoff``."""
    if name == "payoff":
        return payoff(q["x"])
    if name == "bs":
        branch = torch.stack([q[n] for n in FIELDS[:5]], -1)
        trunk = torch.stack([q[n] for n in FIELDS[5:]], -1)
        return DeepONet(DeepONetConfig(base="black_scholes")).base_value(branch, trunk)
    g, tau, rt = _g(q), q["tau"], q["r"] * q["tau"]
    w = q["theta"] * tau + (q["nu"] - q["theta"]) * g
    u = _black_scholes(q["x"], w, rt)
    if name == "iv":
        return u
    s = torch.sqrt(w)
    d1 = (q["x"] + rt + w / 2) / s
    b_w = torch.exp(q["x"] - d1 * d1 / 2) / (2 * s * np.sqrt(2 * np.pi))
    decay = torch.exp(-q["kappa"] * tau)
    i1 = (q["theta"] * (tau - g) + (q["nu"] - q["theta"]) * (g - tau * decay)) / q["kappa"]
    dw = q["rho"] * q["sigma"] * i1 * (1 - d1 / s)
    return u + dw * b_w if name == "iv1" else _black_scholes(q["x"], w * torch.exp(dw / w), rt)


def _grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(y.sum(), x, create_graph=True)[0]


def greeks(name: str, q: Row) -> dict[str, np.ndarray]:
    """Price, Delta and K*Gamma by autograd. Payoff Delta(0) = 1/2 (Q-A03)."""
    x = q["x"]
    if name == "payoff":
        delta = torch.where(x > 0, 1.0, torch.where(x < 0, 0.0, 0.5))
        return {"u": payoff(x).numpy(), "delta": delta.numpy(), "k_gamma": np.zeros(len(x))}
    q = q | {"x": x.clone().requires_grad_()}
    u = base_price(name, q)
    ux = _grad(u, q["x"])
    uxx = _grad(ux, q["x"])
    return {
        "u": u.detach().numpy(),
        "delta": (torch.exp(-x) * ux).detach().numpy(),
        "k_gamma": (torch.exp(-2 * x) * (uxx - ux)).detach().numpy(),
    }


def residual(name: str, q: Row) -> dict[str, torch.Tensor]:
    """u_tau - N[u] of a smooth base, beside the terms the derivation says should survive."""
    q = q | {n: q[n].clone().requires_grad_() for n in ("x", "nu", "tau")}
    u = base_price(name, q)
    ux, uv, ut = (_grad(u, q[n]) for n in ("x", "nu", "tau"))
    uxx, uxv, uvv = _grad(ux, q["x"]), _grad(ux, q["nu"]), _grad(uv, q["nu"])
    nu, sig = q["nu"], q["sigma"]
    corr = q["rho"] * sig * nu * uxv
    volvol = sig**2 * nu / 2 * uvv
    drift = q["kappa"] * (q["theta"] - nu) * uv
    op = (q["r"] - nu / 2) * ux + corr + volvol + nu / 2 * uxx + drift - q["r"] * u
    return {
        "full": (ut - op).detach(), "corr": -corr.detach(), "volvol": -volvol.detach(),
        "drift": -drift.detach(),
    }  # fmt: skip


def _draw(n: int, seed: int, box: dict[str, tuple[float, float]]) -> Row:
    z = np.random.default_rng(seed).random((n, len(FIELDS)))
    return {
        f: torch.tensor(box[f][0] + (box[f][1] - box[f][0]) * z[:, i]) for i, f in enumerate(FIELDS)
    }


def stage_residual() -> dict[str, Any]:
    from deep_svm.transforms import PAPER_BOUNDS

    box = {f: (float(PAPER_BOUNDS[f][0]), float(PAPER_BOUNDS[f][1])) for f in FIELDS}
    box["tau"] = (0.01, 1.0)
    q = _draw(20_000, 13, box)
    iv, bs = residual("iv", q), residual("bs", q)
    out: dict[str, Any] = {
        "points": 20_000,
        "iv_max_abs_full_minus_corr_volvol": float(
            (iv["full"] - iv["corr"] - iv["volvol"]).abs().max()
        ),
        "bs_max_abs_full_minus_corr_volvol_drift": float(
            (bs["full"] - bs["corr"] - bs["volvol"] - bs["drift"]).abs().max()
        ),
        "mean_abs_residual": {"iv": float(iv["full"].abs().mean())},
    }
    out["mean_abs_residual"]["bs"] = float(bs["full"].abs().mean())
    rows = []
    # One ordinary state; each entry is the largest |term| over |x| <= 6 sqrt(nu tau).
    state = {"kappa": 1.5, "theta": 0.08, "sigma": 0.6, "rho": -0.7, "r": 0.04, "nu": 0.04}
    for tau in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        x = torch.linspace(-6, 6, 4001, dtype=torch.float64) * np.sqrt(state["nu"] * tau)
        line = {k: torch.full_like(x, v) for k, v in state.items()}
        line |= {"x": x, "tau": torch.full_like(x, tau)}
        a, b = residual("iv", line), residual("bs", line)
        rows.append(
            {
                "tau": tau,
                "iv_corr": float(a["corr"].abs().max()),
                "iv_volvol": float(a["volvol"].abs().max()),
                "iv_total": float(a["full"].abs().max()),
                "bs_drift": float(b["drift"].abs().max()),
                "bs_total": float(b["full"].abs().max()),
            }
        )
    out["near_expiry"] = {"state": state, "rows": rows}
    # Is the exact variance correction smooth in raw x near expiry? log(w_implied / w) at fixed x.
    smile = []
    for tau in (0.1, 0.03, 0.01):
        for x0 in (-0.1, -0.05, 0.0, 0.05, 0.1):
            one = {k: torch.tensor([v], dtype=torch.float64) for k, v in state.items()}
            one |= {"x": torch.tensor([x0]).double(), "tau": torch.tensor([tau]).double()}
            target = fourier(_point(one, 0)).u
            w = float(state["theta"] * tau + (state["nu"] - state["theta"]) * _g(one))
            lo, hi = -5.0, 5.0
            for _ in range(80):
                mid = (lo + hi) / 2
                trial = torch.tensor([w * np.exp(mid)]).double()
                low = float(_black_scholes(one["x"], trial, one["r"] * one["tau"])) < target
                lo, hi = (mid, hi) if low else (lo, mid)
            smile.append({"tau": tau, "x": x0, "log_implied_over_w": (lo + hi) / 2})
    out["variance_correction_near_expiry"] = smile
    # First-order f = dw / w has x-slope -rho sigma I1 / w^2, which tends to -rho sigma / (2 nu)
    # as tau -> 0. Its largest size over the paper box:
    out["first_order_f_max_abs_slope_in_x_as_tau_to_0"] = (
        max(abs(v) for v in box["rho"]) * box["sigma"][1] / (2 * box["nu"][0])
    )
    q = _draw(500, 14, box)
    ours, ref = greeks("iv", q), []
    for i in range(500):
        ref.append(deterministic(_point(q, i)))
    out["iv_vs_reference_deterministic_max_abs"] = {
        o: float(np.abs(ours[o] - np.array([getattr(v, o) for v in ref])).max()) for o in OUTPUTS
    }
    return out


def _point(q: Row, i: int) -> Point:
    return Point(point_id=str(i), case_id="b13", strike=1.0, **{f: float(q[f][i]) for f in FIELDS})


def _score(pred: np.ndarray, ref: np.ndarray, ok: np.ndarray) -> dict[str, float | int]:
    e = np.abs(pred[ok] - ref[ok])
    return {
        "rows": int(ok.sum()), "mae": float(e.mean()), "p95": float(np.quantile(e, 0.95)),
        "max": float(e.max()),
    }  # fmt: skip


def stage_grids() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for grid in ("headline", "dense_strike"):
        d = read_grid_labels(STORE, grid)
        d = d.filter(d["tau"] > 0)
        q = {f: torch.tensor(d[f].to_numpy().copy()) for f in FIELDS}
        x, nu, tau, r = (q[f].numpy() for f in ("x", "nu", "tau", "r"))
        atm = np.abs(x) <= 0.05
        masks = {
            "headline" if grid == "headline" else "all": np.ones(len(x), bool),
            "atm": atm, "wings": ~atm, "low_variance": nu <= 0.04, "high_variance": nu >= 0.30,
            "short_tau_le_0p05": tau <= 0.05, "x_le_-1.5": x <= -1.5, "x_ge_1.5": x >= 1.5,
        }  # fmt: skip
        ref = {o: d[o].to_numpy() for o in OUTPUTS}
        ok = {o: d[f"{o}_status"].to_numpy() == "accepted" for o in OUTPUTS}
        res: dict[str, Any] = {"rows": len(x)}
        for name in BASES:
            p = greeks(name, q)
            entry: dict[str, Any] = {
                o: {
                    m: _score(p[o], ref[o], mask & ok[o])
                    for m, mask in masks.items()
                    if (mask & ok[o]).any()
                }
                for o in OUTPUTS
            }
            at0 = (x == 0) & (tau > 0.05) & ok["u"]
            entry["x0_time_value"] = {
                "rows": int(at0.sum()), "label": float(ref["u"][at0].mean()),
                "base": float(p["u"][at0].mean()),
                "median_ratio": float(np.median(p["u"][at0] / ref["u"][at0])),
            }  # fmt: skip
            disc = np.maximum(np.exp(x) - np.exp(-r * tau), 0.0)
            entry["breaches"] = {
                "below_discounted_gt_1e-12": int((disc - p["u"] > 1e-12).sum()),
                "below_discounted_gt_1e-3": int((disc - p["u"] > 1e-3).sum()),
                "above_spot_gt_1e-12": int((p["u"] - np.exp(x) > 1e-12).sum()),
                "k_gamma_lt_-1e-9": int((p["k_gamma"] < -1e-9).sum()),
            }
            if name == "iv1w":
                # Blow-up: price error above 0.05, where the unbounded exponent inflates w.
                e = np.abs(p["u"] - ref["u"])
                bad = ok["u"] & (e > 0.05)
                if bad.any():
                    entry["blow_up_error_gt_0p05"] = {
                        "rows": int(bad.sum()), "x_min": float(x[bad].min()),
                        "nu_median": float(np.median(nu[bad])), "nu_max": float(nu[bad].max()),
                        "median_gap_to_spot": float(np.median((np.exp(x) - p["u"])[bad])),
                        "price_mae_other_rows": float(e[ok["u"] & ~bad].mean()),
                    }  # fmt: skip
            res[name] = entry
        # Vega is about as small as the time value, so f in w exp(f) is hardly identified there.
        disc = np.maximum(np.exp(x) - np.exp(-r * tau), 0.0)
        tv = (ref["u"] - disc)[ok["u"]]
        res["share_of_rows_with_time_value_below"] = {
            t: float((tv < float(t)).mean()) for t in ("1e-7", "1e-5", "1e-3")
        }
        out[grid] = res
    return out


def stage_external(n: int) -> dict[str, Any]:
    panels = []
    for seed in (101, 102):
        q = _draw(n, seed, EXTERNAL_BOX)
        values = [fourier(_point(q, i)) for i in range(n)]
        ref = {o: np.array([getattr(v, o) for v in values]) for o in OUTPUTS}
        fine = FourierSettings(cutoff=4096, nodes=131072)
        gap = dict.fromkeys(OUTPUTS, 0.0)
        for i in [*range(0, n, n // 100), int(q["tau"].argmin())]:
            v = fourier(_point(q, i), fine)
            for o in OUTPUTS:
                gap[o] = max(gap[o], abs(float(getattr(v, o)) - float(ref[o][i])))
        everything = np.ones(n, bool)
        scores = {}
        for name in BASES:
            p = greeks(name, q)
            scores[name] = {o: _score(p[o], ref[o], everything) for o in OUTPUTS}
        panels.append({"seed": seed, "points": n, "reference_max_gap": gap, "bases": scores})
    return {"box": EXTERNAL_BOX, "panels": panels}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--external-points", type=int, default=10_000)
    args = parser.parse_args()
    torch.set_num_threads(3)
    evidence = {
        "label": "UNTRAINED closed forms; no network, no fitted number",
        "residual": stage_residual(),
        "grids": stage_grids(),
        "external": stage_external(args.external_points),
    }

    def rounded(o: Any) -> Any:
        if isinstance(o, float):
            return float(f"{o:.4e}")
        if isinstance(o, dict):
            return {k: rounded(v) for k, v in o.items()}
        return [rounded(v) for v in o] if isinstance(o, list | tuple) else o

    EVIDENCE.write_text(json.dumps(rounded(evidence), indent=1, sort_keys=True) + "\n")
    print(json.dumps(rounded(evidence["residual"]), indent=1))
    for grid, res in evidence["grids"].items():
        for name in BASES:
            for o in OUTPUTS:
                cells = "  ".join(f"{m}={v['mae']:.3e}" for m, v in res[name][o].items())
                print(f"{grid} {name} {o}: {cells}")
            print(grid, name, res[name]["x0_time_value"], res[name]["breaches"])
    for panel in evidence["external"]["panels"]:
        print("external", panel["seed"], "reference gap", panel["reference_max_gap"])
        for name in BASES:
            print(" ", name, {o: f"{panel['bases'][name][o]['mae']:.3e}" for o in OUTPUTS})


if __name__ == "__main__":
    main()
