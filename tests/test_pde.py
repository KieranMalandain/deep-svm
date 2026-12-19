"""Physical-coordinate operator, boundary targets, loss, chunking and the A1 jump gate.

Everything runs in float64. Analytic identities are tested with closed-form u through the
SAME ``derivatives``/``operator_value`` code that trains the network, so a sign or index
error in the operator cannot hide behind a network that merely "looks smooth".
"""

from __future__ import annotations

import math

import pytest
import torch

from deep_svm.model import BRANCH_HIGH, BRANCH_LOW, TRUNK_HIGH, TRUNK_LOW, DeepONet, DeepONetConfig
from deep_svm.pde import (
    Points,
    apply_operator,
    boundary_target,
    derivatives,
    evaluate_loss,
    greeks,
    residual,
)

F64 = torch.float64
SEEDS = (0, 1, 2, 3, 4)


def _points(n: int, seed: int, *, tau_min: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniform rows in the paper box (no Feller filter: the operator is defined without one)."""
    g = torch.Generator().manual_seed(seed)

    def draw(low: tuple[float, ...], high: tuple[float, ...]) -> torch.Tensor:
        lo, hi = torch.tensor(low, dtype=F64), torch.tensor(high, dtype=F64)
        return lo + (hi - lo) * torch.rand(n, len(low), generator=g, dtype=F64)

    trunk = draw(TRUNK_LOW, TRUNK_HIGH)
    trunk[:, 2] = tau_min + (1.0 - tau_min) * torch.rand(n, generator=g, dtype=F64)
    return draw(BRANCH_LOW, BRANCH_HIGH), trunk


def _model(seed: int, width: int = 128) -> DeepONet:
    torch.manual_seed(seed)
    return DeepONet(DeepONetConfig(width=width, p=width))


# --------------------------------------------------------------------------- analytic operator


def test_operator_annihilates_constants_up_to_minus_r():
    branch, trunk = _points(64, 0)
    n = apply_operator(lambda b, t: torch.ones(t.shape[0], dtype=F64), branch, trunk)
    assert torch.allclose(n, -branch[:, 4], rtol=0, atol=1e-15)


def test_operator_annihilates_exp_x():
    """exp(x) is the zero-strike call: N[exp(x)] = 0 for every parameter (no dividends)."""
    branch, trunk = _points(64, 1)
    n = apply_operator(lambda b, t: torch.exp(t[:, 0]), branch, trunk)
    assert n.abs().max() < 1e-14


def test_operator_on_x_times_nu_matches_closed_form():
    branch, trunk = _points(64, 2)
    kappa, theta, sigma, rho, r = branch.unbind(-1)
    x, nu, _ = trunk.unbind(-1)
    expected = (r - nu / 2) * nu + rho * sigma * nu + kappa * (theta - nu) * x - r * x * nu
    n = apply_operator(lambda b, t: t[:, 0] * t[:, 1], branch, trunk)
    assert torch.allclose(n, expected, rtol=0, atol=1e-14)


def test_operator_second_order_terms_on_x2_nu2():
    """x^2 nu^2 exercises u_xx, u_xnu and u_nunu, which the other identities leave at zero."""
    branch, trunk = _points(64, 3)
    kappa, theta, sigma, rho, r = branch.unbind(-1)
    x, nu, _ = trunk.unbind(-1)
    expected = (
        (r - nu / 2) * 2 * x * nu**2
        + rho * sigma * nu * 4 * x * nu
        + (sigma**2 * nu / 2) * 2 * x**2
        + (nu / 2) * 2 * nu**2
        + kappa * (theta - nu) * 2 * x**2 * nu
        - r * x**2 * nu**2
    )
    n = apply_operator(lambda b, t: t[:, 0] ** 2 * t[:, 1] ** 2, branch, trunk)
    assert torch.allclose(n, expected, rtol=1e-13, atol=1e-13)


def test_payoff_alone_has_operator_value_r_for_positive_x_and_zero_for_negative_x():
    """Plan A1: N[exp(x)-1] = r on x > 0, and the zero branch satisfies N = 0 on x < 0."""
    from deep_svm.model import payoff

    branch, trunk = _points(64, 4)
    trunk[:, 0] = torch.where(trunk[:, 0] >= 0, trunk[:, 0] + 0.1, trunk[:, 0] - 0.1)
    n = apply_operator(lambda b, t: payoff(t[:, 0]), branch, trunk)
    expected = torch.where(trunk[:, 0] > 0, branch[:, 4], torch.zeros_like(branch[:, 4]))
    assert torch.allclose(n, expected, rtol=0, atol=1e-14)


# ------------------------------------------------------------------------- network derivatives


@pytest.mark.parametrize("seed", SEEDS)
def test_mixed_partials_commute_on_the_network(seed: int):
    model = _model(seed)
    branch, trunk = _points(64, seed, tau_min=0.05)
    d = derivatives(model, branch, trunk, create_graph=False)
    assert torch.allclose(d.u_xnu, d.u_nux, rtol=1e-12, atol=1e-12)
    assert d.u_xnu.abs().max() > 1e-6  # the comparison is not vacuous


def _away_from_kink(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    branch, trunk = _points(48, seed, tau_min=0.1)
    trunk[:, 0] = torch.sign(trunk[:, 0]) * (0.2 + 0.8 * trunk[:, 0].abs() / 2.0)
    trunk[:, 1] = trunk[:, 1].clamp(min=0.05)
    return branch, trunk


@pytest.mark.parametrize("seed", (0, 1))
def test_autodiff_agrees_with_central_differences_away_from_the_kink(seed: int):
    """|x| >= 0.2 keeps every stencil off the payoff kink, where finite differences are valid."""
    model = _model(seed)
    branch, trunk = _away_from_kink(seed)
    d = derivatives(model, branch, trunk, create_graph=False)

    def u(dx: float = 0.0, dnu: float = 0.0, dtau: float = 0.0) -> torch.Tensor:
        shifted = trunk + torch.tensor([dx, dnu, dtau], dtype=F64)
        with torch.no_grad():
            return model(branch, shifted)

    h1, h2 = 1e-5, 1e-3
    fd = {
        "u_x": (u(dx=h1) - u(dx=-h1)) / (2 * h1),
        "u_nu": (u(dnu=h1) - u(dnu=-h1)) / (2 * h1),
        "u_tau": (u(dtau=h1) - u(dtau=-h1)) / (2 * h1),
        "u_xx": (u(dx=h2) - 2 * u() + u(dx=-h2)) / h2**2,
        "u_nunu": (u(dnu=h2) - 2 * u() + u(dnu=-h2)) / h2**2,
        "u_xnu": (u(h2, h2) - u(h2, -h2) - u(-h2, h2) + u(-h2, -h2)) / (4 * h2**2),
    }
    for name, value in fd.items():
        ad = getattr(d, name)
        assert torch.all((ad - value).abs() <= 1e-5 * (1.0 + ad.abs())), (
            name,
            (ad - value).abs().max().item(),
        )


# ----------------------------------------------------------------------------- targets & loss


def test_boundary_targets():
    branch, trunk = _points(32, 5)
    trunk[:16, 0], trunk[16:, 0] = -2.0, 2.0
    target = boundary_target(branch, trunk)
    r, tau = branch[:, 4], trunk[:, 2]
    assert torch.equal(target[:16], torch.zeros(16, dtype=F64))
    assert torch.allclose(target[16:], math.e**2 - torch.exp(-r[16:] * tau[16:]), atol=1e-15)


def _sets(n_int: int = 40, n_atm: int = 12, n_bnd: int = 10) -> tuple[Points, Points, Points]:
    bi, ti = _points(n_int, 10, tau_min=0.02)
    ba, ta = _points(n_atm, 11, tau_min=0.02)
    ta[:, 0] = ta[:, 0] * 0.05 / 2.0  # |x| <= 0.05
    bb, tb = _points(n_bnd, 12, tau_min=0.02)
    tb[:, 0] = torch.where(torch.arange(n_bnd) % 2 == 0, -2.0, 2.0).to(F64)
    return Points(bi, ti), Points(ba, ta), Points(bb, tb)


def test_loss_matches_the_plan_definition_and_never_pools_sets():
    model = _model(0, width=32)
    interior, atm, boundary = _sets()
    parts = evaluate_loss(model, interior, atm, boundary)

    def penalty(p: Points) -> torch.Tensor:
        e = residual(model, p.branch, p.trunk, create_graph=False)
        return (e**2).mean() + 0.1 * (e**4).mean()

    with torch.no_grad():
        u_b = model(boundary.branch, boundary.trunk)
    expected_b = ((u_b - boundary_target(boundary.branch, boundary.trunk)) ** 2).mean()
    assert torch.allclose(parts.interior, penalty(interior), rtol=1e-12)
    assert torch.allclose(parts.atm, penalty(atm), rtol=1e-12)
    assert torch.allclose(parts.boundary, expected_b, rtol=1e-12)
    assert torch.allclose(parts.total, parts.interior + parts.boundary + parts.atm, rtol=1e-14)


def _flat_grad(model: DeepONet) -> torch.Tensor:
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


@pytest.mark.parametrize("backward", (True, False))
@pytest.mark.parametrize("chunk_size", (1, 7, 13, 40, 1000))
def test_gradients_do_not_depend_on_chunk_size(chunk_size: int, backward: bool):
    """Chunked accumulation equals one full-batch calculation (plan A5/A6).

    ``backward=True`` back-propagates per chunk; ``backward=False`` builds the chunked graph
    and the test back-propagates the returned total. Both must match the unchunked pass.
    """
    model = _model(1, width=32)
    interior, atm, boundary = _sets()

    model.zero_grad()
    full = evaluate_loss(model, interior, atm, boundary)
    full.total.backward()
    g_full = _flat_grad(model)

    model.zero_grad()
    chunked = evaluate_loss(
        model, interior, atm, boundary, chunk_size=chunk_size, backward=backward
    )
    if not backward:
        assert chunked.total.requires_grad
        chunked.total.backward()
    else:
        assert not chunked.total.requires_grad
    g_chunk = _flat_grad(model)

    assert torch.allclose(chunked.total, full.total, rtol=1e-12, atol=0)
    assert torch.allclose(g_chunk, g_full, rtol=1e-10, atol=1e-13 * g_full.abs().max().item())
    assert g_full.abs().max() > 0


def test_create_graph_false_is_bit_identical_and_graph_free():
    model = _model(3, width=32)
    branch, trunk = _points(32, 9, tau_min=0.05)
    kept = derivatives(model, branch, trunk, create_graph=True)
    free = derivatives(model, branch, trunk, create_graph=False)
    for name in ("u", "u_x", "u_nu", "u_tau", "u_xx", "u_xnu", "u_nux", "u_nunu"):
        a, b = getattr(kept, name), getattr(free, name)
        assert torch.equal(a.detach(), b), name
        assert a.grad_fn is not None and b.grad_fn is None and not b.requires_grad, name


def test_backward_accumulates_so_the_caller_owns_zeroing():
    model = _model(2, width=16)
    sets = _sets(8, 4, 4)
    model.zero_grad()
    evaluate_loss(model, *sets, chunk_size=3, backward=True)
    once = _flat_grad(model).clone()
    evaluate_loss(model, *sets, chunk_size=3, backward=True)
    assert torch.allclose(_flat_grad(model), 2 * once, rtol=1e-12)


def test_empty_set_and_bad_chunk_are_rejected():
    model = _model(0, width=16)
    interior, atm, boundary = _sets(8, 4, 4)
    empty = Points(interior.branch[:0], interior.trunk[:0])
    with pytest.raises(ValueError, match="empty"):
        evaluate_loss(model, empty, atm, boundary)
    with pytest.raises(ValueError, match="chunk_size"):
        evaluate_loss(model, interior, atm, boundary, chunk_size=0)


# ------------------------------------------------------------------------------------ Greeks


def test_delta_and_k_gamma_in_normalised_units():
    """Delta = exp(-x) u_x, K*Gamma = exp(-2x)(u_xx - u_x).

    exp(x) gives (1, 0) and exp(2x) gives (2 exp(x), 2).
    """
    branch, trunk = _points(32, 6)
    _, delta, kg = greeks(lambda b, t: torch.exp(t[:, 0]), branch, trunk)
    assert torch.allclose(delta, torch.ones_like(delta), atol=1e-14)
    assert kg.abs().max() < 1e-14
    x = trunk[:, 0]
    _, delta, kg = greeks(lambda b, t: torch.exp(2 * t[:, 0]), branch, trunk)
    assert torch.allclose(delta, 2 * torch.exp(x), rtol=1e-13)
    assert torch.allclose(kg, torch.full_like(kg, 2.0), rtol=1e-13)


# --------------------------------------------------------------------- A1 unit-Delta-jump gate

EPSILONS = tuple(10.0**-k for k in range(2, 8))


def _smooth_delta_slope(model: DeepONet, branch: torch.Tensor, trunk: torch.Tensor) -> torch.Tensor:
    """|d/dx| of the smooth part of Delta, exp(-x) c_x, where c = tau Softplus(b.t).

    d/dx [exp(-x) c_x] = exp(-x)(c_xx - c_x). This is the only thing that can make the jump
    differ from 1, so it sets the tolerance (see test below).
    """
    d = derivatives(model.correction, branch, trunk, create_graph=False)
    return (torch.exp(-trunk[:, 0]) * (d.u_xx - d.u_x)).abs()


@pytest.mark.parametrize("seed", SEEDS)
def test_a1_delta_jump_is_one_at_every_scale(seed: int):
    """Delta(+eps) - Delta(-eps) -> 1 for eps = 1e-2 ... 1e-7 on random weights (plan A1).

    Delta = [payoff' term] + S(x) with payoff' term = exp(-x) exp(x) = 1 for x > 0 and 0 for
    x < 0, and S smooth (exp(-x) times the network correction's x-derivative). Hence
    J(eps) - 1 = S(eps) - S(-eps) = integral of S' over [-eps, eps], so by the mean value
    theorem |J - 1| <= 2 eps max|S'|. The smooth part therefore contributes O(eps) and the
    error must SHRINK with eps; it is not expected to be machine-zero at eps = 1e-2.
    Tolerance used: 2 eps (1.05 max over 9 points in [-eps, eps] of |S'|) + 1e-12, the 1e-12
    covering float64 rounding of two autodiff Deltas. The 5 % slack covers sampling S' at 9
    points. A violation means the payoff kink is not a unit Delta jump, not noise.
    """
    model = _model(seed)
    branch, trunk = _points(16, 100 + seed, tau_min=0.05)
    errors = []
    for eps in EPSILONS:

        def delta_at(x: float | torch.Tensor) -> torch.Tensor:
            t = trunk.clone()
            t[:, 0] = x
            return greeks(model, branch, t)[1]

        jump = delta_at(eps) - delta_at(-eps)
        grid = torch.linspace(-eps, eps, 9, dtype=F64)
        slope = torch.stack([_smooth_delta_slope(model, branch, _at(trunk, g)) for g in grid])
        tolerance = 2 * eps * 1.05 * slope.max(dim=0).values + 1e-12
        err = (jump - 1.0).abs()
        assert torch.all(err <= tolerance), (eps, err.max().item(), tolerance.max().item())
        errors.append(err.max().item())
    # Measured max|S'| is ~0.03 for these Xavier seeds, so errors[-1] ~ 6e-9..1e-8, far below
    # this loose absolute guard. The per-epsilon mean-value tolerance above is the binding check.
    assert errors[-1] < 1e-5
    assert errors[-1] < errors[0]  # converges toward the unit jump


def _at(trunk: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    t = trunk.clone()
    t[:, 0] = x
    return t
