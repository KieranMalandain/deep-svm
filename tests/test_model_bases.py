"""B04M: the ``base`` option of the price ansatz (control, V2-A smooth payoff, V2-B Black-Scholes).

Reference checks use independent formulas (scipy / numpy / put-call parity), never the model's
own helpers. Nothing here compares values recorded on another machine.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from scipy.special import ndtr

from deep_svm.config import ModelSettings
from deep_svm.model import (
    BASES,
    BRANCH_HIGH,
    BRANCH_LOW,
    TRUNK_HIGH,
    TRUNK_LOW,
    DeepONet,
    DeepONetConfig,
    payoff,
)
from deep_svm.pde import derivatives, greeks
from deep_svm.train.checkpoint import config_fingerprint
from deep_svm.train.evaluate import delta_one_sided_limits, jump_rows, unit_delta_jump

NEW_BASES = (("payoff_signed", None), ("smooth_payoff", 0.1), ("smooth_payoff", 0.3),
             ("black_scholes", None), ("integrated_variance", None))  # fmt: skip
F64 = torch.float64


def _points(n: int, seed: int, *, tau_min: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniform rows in the paper box (no Feller filter: the model does not need one)."""
    g = torch.Generator().manual_seed(seed)

    def draw(low: tuple[float, ...], high: tuple[float, ...]) -> torch.Tensor:
        lo, hi = torch.tensor(low, dtype=F64), torch.tensor(high, dtype=F64)
        return lo + (hi - lo) * torch.rand(n, len(low), generator=g, dtype=F64)

    trunk = draw(TRUNK_LOW, TRUNK_HIGH)
    trunk[:, 2] = tau_min + (1.0 - tau_min) * torch.rand(n, generator=g, dtype=F64)
    return draw(BRANCH_LOW, BRANCH_HIGH), trunk


def _make(base: str, epsilon: float | None, seed: int = 0) -> DeepONet:
    torch.manual_seed(seed)
    return DeepONet(DeepONetConfig(base=base, epsilon=epsilon))


def _t(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=F64)


@pytest.mark.parametrize(("base", "epsilon"), NEW_BASES)
def test_terminal_condition_is_exact_on_random_weights(base: str, epsilon: float | None):
    for seed in range(3):
        model = _make(base, epsilon, seed)
        branch, trunk = _points(2000, seed)
        trunk[:, 2] = 0.0
        trunk[:100, 0] = 0.0  # the kink itself
        assert torch.equal(model(branch, trunk), payoff(trunk[:, 0]))
        assert torch.equal(model.base_value(branch, trunk), payoff(trunk[:, 0]))


@pytest.mark.parametrize(("base", "epsilon"), NEW_BASES)
def test_every_pde_derivative_is_finite_at_the_awkward_points(base: str, epsilon: float | None):
    """tau = 0, x = 0, x = +/-2, the nu bounds, and tiny sqrt(nu tau): no NaN or inf anywhere."""
    xs, nus, taus = (
        (-2.0, -0.5, 0.0, 0.5, 1.0, 2.0),
        (0.01, 0.4),
        (0.0, 1e-18, 1e-15, 1e-13, 1e-9, 1e-6, 1e-3, 1.0),
    )
    trunk = torch.tensor([[x, n, t] for x in xs for n in nus for t in taus], dtype=F64)
    for seed in range(2):
        model = _make(base, epsilon, seed)
        branch, _ = _points(len(trunk), seed)
        d = derivatives(model, branch, trunk)
        for name in ("u", "u_x", "u_nu", "u_tau", "u_xx", "u_xnu", "u_nux", "u_nunu"):
            assert torch.isfinite(getattr(d, name)).all(), (base, epsilon, name)
        # and the parameter gradients through the second derivatives (what training uses)
        e = d.u_tau - d.u_xx - d.u_xnu - d.u_nunu - d.u_nu - d.u_x
        model.zero_grad()
        (e**2).sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_black_scholes_base_matches_scipy_and_put_call_parity():
    model = _make("black_scholes", None)
    for tau in (1e-6, 1e-3, 1.0):
        for nu in (0.01, 0.4):
            for x in (-2.0, -0.5, 0.0, 0.5, 2.0):
                r = 0.03
                got = float(model.base_value(_t(2, 0.04, 0.3, -0.5, r)[None], _t(x, nu, tau)[None]))
                s = np.sqrt(nu * tau)
                d1 = (x + (r + nu / 2) * tau) / s
                call = np.exp(x) * ndtr(d1) - np.exp(-r * tau) * ndtr(d1 - s)
                put = np.exp(-r * tau) * ndtr(s - d1) - np.exp(x) * ndtr(-d1)
                assert abs(got - call) < 1e-14, (tau, nu, x, got, call)
                assert abs((call - put) - (np.exp(x) - np.exp(-r * tau))) < 1e-14


def test_smooth_payoff_base_matches_the_closed_form_and_limits_to_the_payoff():
    for eps in (0.1, 0.3):
        model = _make("smooth_payoff", eps)
        for tau in (1e-3, 0.3, 1.0):
            for x in (-2.0, -0.5, 0.0, 0.5, 2.0):
                r = 0.03
                got = float(
                    model.base_value(_t(2, 0.04, 0.3, -0.5, r)[None], _t(x, 0.1, tau)[None])
                )
                a = np.exp(x) - np.exp(-r * tau)
                assert abs(got - (a + np.sqrt(a * a + eps**2 * tau)) / 2) < 1e-13
    # as eps -> 0 (and tau fixed) the base tends to (y - F)+ : the discounted-payoff kink
    tiny = _make("smooth_payoff", 1e-6)
    a = np.exp(1.0) - np.exp(-0.03 * 0.5)
    assert (
        abs(float(tiny.base_value(_t(2, 0.04, 0.3, -0.5, 0.03)[None], _t(1.0, 0.1, 0.5)[None])) - a)
        < 1e-6
    )


def test_the_head_is_signed_and_correction_is_u_minus_the_base():
    for base, eps in NEW_BASES:
        model = _make(base, eps)
        branch, trunk = _points(500, 5, tau_min=0.01)
        assert torch.equal(model.correction(branch, trunk), trunk[:, 2] * model.dot(branch, trunk))
        u, base_v, corr = (
            model(branch, trunk),
            model.base_value(branch, trunk),
            model.correction(branch, trunk),
        )
        assert torch.equal(u, base_v + corr)
        assert (corr < 0).any() and (corr > 0).any()  # signed, unlike Softplus


def test_delta_is_continuous_for_smooth_bases_and_jumps_by_one_for_the_kinked_ones():
    branch, trunk = jump_rows(0)
    for base, eps in NEW_BASES:
        model = _make(base, eps)
        coarse, fine = (r["max_err"] for r in unit_delta_jump(model, branch, trunk, (1e-3, 1e-5)))
        if model.kinked:
            assert fine < 1e-3, (base, fine)  # |J - 1| -> 0: a unit jump
        else:
            # |J| = O(eps) -> 0 (u_xx ~ 1/(2 eps sqrt(tau)) is large but finite): continuous
            assert fine < 2e-3 and fine < coarse / 50, (base, coarse, fine)
            lo, hi = delta_one_sided_limits(model, branch, _t_at_zero(trunk))
            assert torch.equal(lo, hi)
    kinked = _make("payoff_signed", None)
    lo, hi = delta_one_sided_limits(kinked, branch, _t_at_zero(trunk))
    assert torch.allclose(hi - lo, torch.ones_like(lo), atol=1e-12)
    # the smooth bases are NOT a unit-jump: raw J is near 0, nowhere near 1
    smooth = _make("smooth_payoff", 0.1)
    d_plus = greeks(smooth, branch, _at(trunk, 1e-6))[1]
    d_minus = greeks(smooth, branch, _at(trunk, -1e-6))[1]
    assert float((d_plus - d_minus).abs().max()) < 1e-3


def _at(trunk: torch.Tensor, x: float) -> torch.Tensor:
    t = trunk.clone()
    t[:, 0] = x
    return t


def _t_at_zero(trunk: torch.Tensor) -> torch.Tensor:
    return _at(trunk, 0.0)


def test_epsilon_validation():
    with pytest.raises(ValueError, match="epsilon > 0"):
        DeepONetConfig(base="smooth_payoff")
    with pytest.raises(ValueError, match="epsilon > 0"):
        DeepONetConfig(base="smooth_payoff", epsilon=0.0)
    for base in ("eq10", "payoff_signed", "black_scholes", "integrated_variance"):
        with pytest.raises(ValueError, match="only for base"):
            DeepONetConfig(base=base, epsilon=0.1)
    with pytest.raises(ValueError, match="unknown base"):
        DeepONetConfig(base="nope")
    shape = {"width": 8, "p": 8, "depth": 2}
    with pytest.raises(ValidationError, match="needs model.epsilon"):
        ModelSettings(**shape, base="smooth_payoff")
    with pytest.raises(ValidationError):
        ModelSettings(**shape, base="smooth_payoff", epsilon=-1.0)
    with pytest.raises(ValidationError, match="only for base"):
        ModelSettings(**shape, base="black_scholes", epsilon=0.1)
    with pytest.raises(ValidationError):
        ModelSettings.model_validate({**shape, "base": "bogus"})
    assert set(BASES) == {
        "eq10", "payoff_signed", "smooth_payoff", "black_scholes", "integrated_variance",
    }  # fmt: skip


def test_eq10_is_unchanged_by_the_option():
    """Same seed: an explicit base='eq10' model is bit-identical to the default one."""
    branch, trunk = _points(300, 1)
    a = _make("eq10", None)
    torch.manual_seed(0)
    b = DeepONet(DeepONetConfig(base="eq10"))
    assert torch.equal(a(branch, trunk), b(branch, trunk))
    assert torch.equal(a(branch, trunk), payoff(trunk[:, 0]) + a.correction(branch, trunk))
    assert (a.correction(branch, trunk) >= 0).all()


def test_defaults_stay_out_of_the_canonical_dump_so_old_fingerprints_survive():
    from deep_svm.config import TrainConfig

    base = {
        "seed": 1, "chunk_size": 8,
        "model": {"width": 8, "p": 8, "depth": 2},
        "data": {"warp": "B", "interior": 64, "atm": 8, "boundary": 4, "validation": 8},
        "adam": {"steps": 2, "lr0": 1e-4, "halving_steps": 2, "batching": "full"},
        "rar": {"every": 1, "candidates": 8, "replace": 4},
        "lbfgs": {"iterations": 1, "history": 2, "extra_boundary": 0, "segment": 1},
        "checkpoint": {"adam_every": 1},
        "validation_every": 1,
    }  # fmt: skip
    plain = TrainConfig.model_validate(base)
    explicit = TrainConfig.model_validate({**base, "model": {**base["model"], "base": "eq10"}})
    dump = plain.model_dump(mode="json")
    assert dump["model"] == {"width": 8, "p": 8, "depth": 2}  # nothing new in an old dump
    assert config_fingerprint(plain) == config_fingerprint(explicit)
    assert TrainConfig.model_validate(dump) == plain  # an old checkpoint's config round-trips
    smooth = TrainConfig.model_validate(
        {**base, "model": {**base["model"], "base": "smooth_payoff", "epsilon": 0.1}}
    )
    dumped = smooth.model_dump(mode="json")["model"]
    assert dumped["base"] == "smooth_payoff" and dumped["epsilon"] == 0.1
    assert config_fingerprint(smooth) != config_fingerprint(plain)
    other = TrainConfig.model_validate(
        {**base, "model": {**base["model"], "base": "smooth_payoff", "epsilon": 0.3}}
    )
    assert config_fingerprint(other) != config_fingerprint(smooth)


def test_black_scholes_base_solves_the_pde_when_there_is_no_variance_dynamics():
    """kappa = sigma = 0 freezes nu, and then C_BS solves the Heston PDE (independent check)."""
    from deep_svm.pde import residual

    model = _make("black_scholes", None)
    xs, nus, taus = (-2.0, -0.5, 0.0, 0.5, 2.0), (0.01, 0.4), (1e-6, 1e-3, 0.3, 1.0)
    trunk = torch.tensor([[x, n, t] for x in xs for n in nus for t in taus], dtype=F64)
    branch = torch.tensor([[0.0, 0.04, 0.0, -0.5, 0.03]], dtype=F64).repeat(len(trunk), 1)
    e = residual(lambda b, t: model.base_value(b, t), branch, trunk, create_graph=False)
    assert float(e.abs().max()) < 1e-8
