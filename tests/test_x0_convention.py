"""Q-A03 (Kieran, 2026-12-20): model Delta at x = 0 is the midpoint of its one-sided limits.

What is pinned and why:

* the midpoint is DERIVED (limits from the model's own pieces), equals S(0) + 1/2 for Eq. 10 and
  matches the mean of the model's values at x = +/-1e-9 evaluated through the real forward pass;
* the tie-break in ``model.payoff`` is pinned (pointwise autodiff at x = 0 is the LEFT limit), so
  flipping ``>`` to ``>=`` fails ``test_pointwise_autodiff_at_x0_is_the_left_limit``;
* K*Gamma is continuous across x = 0 and the scorecard leaves price and K*Gamma alone;
* every Delta slice appears with and without the x = 0 rows, under documented names.
"""

from __future__ import annotations

import polars as pl
import pytest
import torch

import deep_svm.model as model_module
from deep_svm.model import DeepONet, DeepONetConfig
from deep_svm.pde import derivatives, greeks
from deep_svm.schema import OUTPUTS
from deep_svm.scorecard import EXCLUDE_X0_SUFFIX, scorecard, slice_masks
from deep_svm.train.evaluate import delta_one_sided_limits, predict

F64 = torch.float64


def _model(seed: int = 3) -> DeepONet:
    torch.manual_seed(seed)
    return DeepONet(DeepONetConfig(width=16, p=16, depth=2), F64)


def _rows(n: int = 12, x: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(5)
    branch = torch.stack(
        [
            1.0 + 2.0 * torch.rand(n, generator=g, dtype=F64),
            0.04 + 0.1 * torch.rand(n, generator=g, dtype=F64),
            0.2 + 0.3 * torch.rand(n, generator=g, dtype=F64),
            -0.8 + 0.6 * torch.rand(n, generator=g, dtype=F64),
            0.01 + 0.04 * torch.rand(n, generator=g, dtype=F64),
        ],
        dim=1,
    )
    trunk = torch.stack(
        [
            torch.full((n,), x, dtype=F64),
            0.02 + 0.3 * torch.rand(n, generator=g, dtype=F64),
            0.1 + 0.9 * torch.rand(n, generator=g, dtype=F64),
        ],
        dim=1,
    )
    return branch, trunk


def _at(trunk: torch.Tensor, x: float) -> torch.Tensor:
    t = trunk.clone()
    t[:, 0] = x
    return t


def test_midpoint_is_derived_from_the_models_one_sided_limits_and_equals_s0_plus_half():
    model = _model()
    branch, trunk = _rows()
    left, right = delta_one_sided_limits(model, branch, trunk)
    # S(0): the smooth part's Delta, differentiated independently of the payoff.
    s = derivatives(model.correction, branch, trunk, create_graph=False).u_x  # exp(-0) = 1
    torch.testing.assert_close(left, s, rtol=0, atol=1e-13)
    torch.testing.assert_close(right - left, torch.ones_like(left), rtol=0, atol=1e-13)
    mid = (left + right) / 2
    torch.testing.assert_close(mid, s + 0.5, rtol=0, atol=1e-13)
    # ... and it is what predict() reports at x = 0, for the same model and rows.
    queries = _queries(branch, trunk)
    delta = predict(model, queries, chunk_size=5)["delta"]
    torch.testing.assert_close(torch.as_tensor(delta.to_numpy()), mid, rtol=0, atol=1e-13)


def test_midpoint_matches_the_forward_pass_at_x_plus_minus_1e9():
    """An independent route: the model's real forward at x = +/-1e-9, no payoff internals."""
    model = _model(seed=11)
    branch, trunk = _rows()
    eps = 1e-9
    d_minus = greeks(model, branch, _at(trunk, -eps))[1]
    d_plus = greeks(model, branch, _at(trunk, eps))[1]
    left, right = delta_one_sided_limits(model, branch, trunk)
    torch.testing.assert_close(left, d_minus, rtol=0, atol=1e-7)
    torch.testing.assert_close(right, d_plus, rtol=0, atol=1e-7)
    torch.testing.assert_close((left + right) / 2, (d_minus + d_plus) / 2, rtol=0, atol=1e-7)


def test_pointwise_autodiff_at_x0_is_the_left_limit():
    """Pins the tie-break. FAILS if ``payoff`` flips from ``x > 0`` to ``x >= 0``: autodiff at
    x = 0 would then return the RIGHT limit, one unit above, and the pre-A06 'S(0)' reading of
    the model at the strike (the premise of the 1/2 correction) would silently be wrong."""
    model = _model()
    branch, trunk = _rows()
    pointwise = greeks(model, branch, trunk)[1]
    left, right = delta_one_sided_limits(model, branch, trunk)
    torch.testing.assert_close(pointwise, left, rtol=0, atol=1e-13)
    assert float((right - pointwise).min()) > 0.99


def test_a_flipped_tie_break_is_caught_and_does_not_move_the_derived_midpoint(monkeypatch):
    """With ``>=`` the pointwise value becomes the right limit (what the pinned test detects),
    while the midpoint, derived from each side's own branch, is unchanged."""
    model = _model()
    branch, trunk = _rows()
    baseline = (sum(delta_one_sided_limits(model, branch, trunk))) / 2

    def flipped(x: torch.Tensor) -> torch.Tensor:
        return torch.where(x >= 0, torch.expm1(x), torch.zeros_like(x))

    monkeypatch.setattr(model_module, "payoff", flipped)
    pointwise = greeks(model, branch, trunk)[1]
    left, right = delta_one_sided_limits(model, branch, trunk)
    torch.testing.assert_close(pointwise, right, rtol=0, atol=1e-13)  # tie now takes the 1-branch
    assert float((pointwise - left).min()) > 0.99  # the pinned test's assertion would fail here
    torch.testing.assert_close((left + right) / 2, baseline, rtol=0, atol=1e-13)


def test_k_gamma_is_continuous_across_x0():
    """Q-A03 correction: only Delta jumps. K*Gamma at x = 0 equals both one-sided limits."""
    model = _model(seed=4)
    branch, trunk = _rows()
    values = {}
    for x in (-1e-9, 0.0, 1e-9):
        values[x] = greeks(model, branch, _at(trunk, x))[2]
    scale = float(values[0.0].abs().max())
    assert scale > 1e-6  # not vacuous
    # Smooth part only: a 1e-9 step moves K*Gamma by ~1e-9 * |d KGamma/dx|, never by O(1).
    torch.testing.assert_close(values[-1e-9], values[0.0], rtol=0, atol=1e-7)
    torch.testing.assert_close(values[1e-9], values[0.0], rtol=0, atol=1e-7)
    # And both payoff branches contribute exactly zero at x = 0: exp(-2x)(u_xx - u_x) = 0.
    for payoff in (torch.zeros_like, torch.expm1):

        def u_fn(b, t, payoff=payoff):
            return payoff(t[..., 0]) + model.correction(b, t)

        d = derivatives(u_fn, branch, trunk, create_graph=False)
        torch.testing.assert_close(d.u_xx - d.u_x, values[0.0], rtol=0, atol=1e-12)


def _queries(branch: torch.Tensor, trunk: torch.Tensor) -> pl.DataFrame:
    rows = []
    for i in range(branch.shape[0]):
        k, th, sg, rho, r = (float(v) for v in branch[i])
        x, nu, tau = (float(v) for v in trunk[i])
        rows.append(
            {
                "suite_hash": "s", "point_id": f"p{i:03d}", "split": "validation",
                "case_id": "headline", "kappa": k, "theta": th, "sigma": sg, "rho": rho,
                "r": r, "nu": nu, "x": x, "tau": tau, "strike": 1.0,
            }
        )  # fmt: skip
    from deep_svm.schema import conform_queries

    return conform_queries(rows)


def test_predict_leaves_price_and_k_gamma_unchanged_and_rejects_unknown_modes():
    model = _model()
    branch, trunk = _rows()
    queries = _queries(branch, trunk)
    mid = predict(model, queries, chunk_size=4)
    point = predict(model, queries, chunk_size=4, x0_delta="pointwise")
    for col in ("u", "k_gamma"):
        assert mid[col].to_list() == point[col].to_list()
    assert (mid["delta"] - point["delta"]).min() == pytest.approx(0.5, abs=1e-12)
    with pytest.raises(ValueError, match="x0_delta"):
        predict(model, queries, chunk_size=4, x0_delta="mean")  # type: ignore[arg-type]


def test_expiry_rows_at_x0_are_not_given_a_midpoint():
    """tau = 0 has no smooth part; the convention is stated for tau > 0 only."""
    model = _model()
    branch, trunk = _rows(4)
    trunk[:, 2] = 0.0
    queries = _queries(branch, trunk)
    mid = predict(model, queries, chunk_size=4)
    point = predict(model, queries, chunk_size=4, x0_delta="pointwise")
    assert mid["delta"].to_list() == point["delta"].to_list()


# ---------------------------------------------------------------------------- scorecard slices


def _card(x0_error: float) -> pl.DataFrame:
    rows, preds = [], []
    for i, x in enumerate((-0.2, -0.01, 0.0, 0.01, 0.2)):
        query = {
            "suite_hash": "s", "point_id": f"q{i}", "split": "validation", "case_id": "headline",
            "kappa": 1.5, "theta": 0.06, "sigma": 0.2, "rho": -0.7, "r": 0.03, "nu": 0.04,
            "x": x, "tau": 0.25, "strike": 1.0,
        }  # fmt: skip
        row = {**query, "engine_hash": "e", "provenance": "t", "reason": None}
        pred = dict(query)
        for output in OUTPUTS:
            row[output] = 1.0
            row[f"{output}_status"] = "accepted"
            row[f"{output}_floor"] = 1e-3
            pred[output] = 1.0 + (x0_error if (x == 0.0 and output == "delta") else 0.01)
        rows.append(row)
        preds.append(pred)
    return scorecard(rows, preds).slices


def test_every_delta_slice_is_reported_with_and_without_x0_rows():
    slices = _card(x0_error=0.5)
    names = set(slice_masks())
    delta = slices.filter(pl.col("output") == "delta")
    assert set(delta["slice"]) == names | {f"{n}{EXCLUDE_X0_SUFFIX}" for n in names}
    # Price and K*Gamma keep exactly the pre-A06 slice names: scoring unchanged.
    for output in ("u", "k_gamma"):
        assert set(slices.filter(pl.col("output") == output)["slice"]) == names
    inc = delta.filter(pl.col("slice") == "atm").row(0, named=True)
    exc = delta.filter(pl.col("slice") == f"atm{EXCLUDE_X0_SUFFIX}").row(0, named=True)
    # ATM (|x| <= 0.05) holds x = -0.01, 0, 0.01: three rows with, two without the x = 0 row.
    assert (inc["requested"], exc["requested"]) == (3, 2)
    assert inc["max"] == pytest.approx(0.5) and exc["max"] == pytest.approx(0.01)
    wings = delta.filter(pl.col("slice") == f"wings{EXCLUDE_X0_SUFFIX}").row(0, named=True)
    assert wings["requested"] == 2  # no x = 0 row in the wings: both copies agree
    assert delta.filter(pl.col("slice") == "wings").row(0, named=True)["max"] == wings["max"]
