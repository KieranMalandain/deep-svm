"""Eq. 10 DeepONet: architecture, in-graph scaling, exact terminal payoff and u >= payoff."""

from __future__ import annotations

import pytest
import torch

from deep_svm.model import (
    BRANCH_HIGH,
    BRANCH_LOW,
    BRANCH_NAMES,
    TRUNK_HIGH,
    TRUNK_LOW,
    TRUNK_NAMES,
    DeepONet,
    DeepONetConfig,
    payoff,
)

SEEDS = (0, 1, 2, 3)


def _model(seed: int, config: DeepONetConfig | None = None) -> DeepONet:
    torch.manual_seed(seed)
    return DeepONet(config)


def _points(n: int, seed: int, *, tau_min: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniform rows in the paper box (no Feller filter: the model does not need one)."""
    g = torch.Generator().manual_seed(seed)

    def draw(low: tuple[float, ...], high: tuple[float, ...]) -> torch.Tensor:
        lo, hi = torch.tensor(low, dtype=torch.float64), torch.tensor(high, dtype=torch.float64)
        return lo + (hi - lo) * torch.rand(n, len(low), generator=g, dtype=torch.float64)

    trunk = draw(TRUNK_LOW, TRUNK_HIGH)
    trunk[:, 2] = tau_min + (1.0 - tau_min) * torch.rand(n, generator=g, dtype=torch.float64)
    return draw(BRANCH_LOW, BRANCH_HIGH), trunk


def test_architecture_matches_the_plan():
    """5 branch / 3 trunk inputs, 4 hidden GELU layers each, width 128, p = 128, no extra bias."""
    model = _model(0)
    assert model.branch_net.layers[0].in_features == 5
    assert model.trunk_net.layers[0].in_features == 3
    for net in (model.branch_net, model.trunk_net):
        assert len(net.layers) == 4
        assert all(layer.out_features == 128 for layer in net.layers)
        assert net.out.out_features == 128
    names = {n for n, _ in model.named_parameters()}
    assert not any(n.startswith("dot") or n == "bias" for n in names)


def test_initialisation_is_xavier_with_zero_bias_and_seed_deterministic():
    a, b = _model(7), _model(7)
    for (_, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        assert torch.equal(pa, pb)
    for name, p in a.named_parameters():
        if name.endswith("bias"):
            assert torch.count_nonzero(p) == 0
        else:
            bound = (6.0 / sum(p.shape)) ** 0.5  # Xavier-uniform limit
            assert p.abs().max() <= bound + 1e-15


def test_runs_in_float64():
    model = _model(0)
    assert all(p.dtype == torch.float64 for p in model.parameters())
    branch, trunk = _points(8, 0)
    assert model(branch, trunk).dtype == torch.float64


def test_inputs_are_scaled_to_unit_box_inside_the_graph():
    """Box corners reach the nets as -1 / +1, and gradients are taken in physical units."""
    model = _model(0)
    seen: dict[str, torch.Tensor] = {}
    model.branch_net.register_forward_pre_hook(lambda _m, args: seen.update(b=args[0].detach()))
    model.trunk_net.register_forward_pre_hook(lambda _m, args: seen.update(t=args[0].detach()))
    lo_b, hi_b = torch.tensor([BRANCH_LOW, BRANCH_HIGH], dtype=torch.float64)
    lo_t, hi_t = torch.tensor([TRUNK_LOW, TRUNK_HIGH], dtype=torch.float64)
    model(torch.stack([lo_b, hi_b]), torch.stack([lo_t, hi_t]))
    assert torch.allclose(seen["b"], torch.tensor([[-1.0] * 5, [1.0] * 5], dtype=torch.float64))
    assert torch.allclose(seen["t"], torch.tensor([[-1.0] * 3, [1.0] * 3], dtype=torch.float64))

    branch, trunk = _points(4, 1, tau_min=0.1)
    trunk.requires_grad_(True)
    (g,) = torch.autograd.grad(model(branch, trunk).sum(), trunk)
    assert g.abs().sum() > 0  # the scaling is part of the graph, so physical d/dx exists


@pytest.mark.parametrize("seed", SEEDS)
def test_terminal_payoff_is_exact_at_tau_zero(seed: int):
    """u(x, nu, 0) equals max(exp(x)-1, 0) bit-for-bit, including x = 0, for any weights."""
    model = _model(seed)
    branch, trunk = _points(256, seed)
    trunk[:, 2] = 0.0
    trunk[:8, 0] = 0.0  # force the kink itself into the sample
    with torch.no_grad():
        u = model(branch, trunk)
    assert torch.equal(u, torch.clamp(torch.expm1(trunk[:, 0]), min=0.0))
    assert torch.equal(u, payoff(trunk[:, 0]))
    assert (u[:8] == 0).all()


@pytest.mark.parametrize("seed", SEEDS)
def test_price_never_below_payoff_and_strictly_above_at_positive_time(seed: int):
    model = _model(seed)
    branch, trunk = _points(512, seed)
    with torch.no_grad():
        u = model(branch, trunk)
        phi = payoff(trunk[:, 0])
    assert (u >= phi).all()
    assert (u[trunk[:, 2] > 0] > phi[trunk[:, 2] > 0]).all()  # Softplus > 0


def test_out_of_box_inputs_are_not_clipped():
    """Extrapolation runs through unchanged (SPEC section 2) and keeps the ansatz bounds."""
    model = _model(0)
    branch, trunk = _points(16, 2, tau_min=0.1)
    trunk[:, 0] = torch.linspace(-3.0, 3.0, 16, dtype=torch.float64)
    branch[:, 0] = 4.0  # kappa outside [0.5, 3]
    clipped = branch.clone()
    clipped[:, 0] = 3.0
    with torch.no_grad():
        u = model(branch, trunk)
        u_at_edge = model(clipped, trunk)
    assert torch.isfinite(u).all() and (u >= payoff(trunk[:, 0])).all()
    assert not torch.equal(u, u_at_edge)  # kappa = 4 is seen as 4, not clipped to 3


def test_input_order_and_bounds_are_pinned_to_spec_section_2():
    """Literals from SPEC section 2, so reordering the constants cannot pass silently."""
    assert BRANCH_NAMES == ("kappa", "theta", "sigma", "rho", "r")
    assert TRUNK_NAMES == ("x", "nu", "tau")
    assert BRANCH_LOW == (0.5, 0.01, 0.1, -0.95, 0.0)
    assert BRANCH_HIGH == (3.0, 0.20, 1.0, -0.05, 0.08)
    assert TRUNK_LOW == (-2.0, 0.01, 0.0)
    assert TRUNK_HIGH == (2.0, 0.40, 1.0)
