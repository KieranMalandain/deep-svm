"""Physical-coordinate Heston operator, boundary targets, loss and Greeks (SPEC section 2).

Everything here differentiates with respect to PHYSICAL x, nu, tau. The model scales its
inputs inside the graph (``model.py``), so autograd already includes the chain rule and
no caller ever converts units. For u = V/K and x = log(S/K):

    N[u] = (r - nu/2) u_x + rho sigma nu u_xnu + (sigma^2 nu / 2) u_nunu
           + (nu/2) u_xx + kappa (theta - nu) u_nu - r u          residual e = u_tau - N[u]

The operator is written once against a generic ``u_fn(branch, trunk) -> (N,)`` so the
analytic tests (N[1] = -r, N[exp(x)] = 0, N[x nu]) exercise the SAME code that trains
the network. Rows never interact, so differentiating the sum gives per-row derivatives.

Loss (plan A5): P(A) = mean_A(e^2) + 0.1 mean_A(e^4); B = pooled boundary mean of
(u - target)^2; L = P(interior) + B + P(ATM). The three sets are never pooled together.
The 0.1 mean(e^4) form is the plan's first reading of an ambiguous Eq. 12/13.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from deep_svm.model import DeepONet

UFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
X_BOUNDARY = 2.0
QUARTIC_WEIGHT = 0.1


@dataclass(frozen=True)
class Derivatives:
    """u and every derivative the operator needs, each of shape (N,).

    ``u_nux`` is the mixed partial taken in the other order. It costs nothing extra (it
    comes from the nu-row of the same Hessian rows) and lets tests assert u_xnu = u_nux
    on the network rather than trusting that autograd is symmetric by construction.
    """

    u: torch.Tensor
    u_x: torch.Tensor
    u_nu: torch.Tensor
    u_tau: torch.Tensor
    u_xx: torch.Tensor
    u_xnu: torch.Tensor
    u_nux: torch.Tensor
    u_nunu: torch.Tensor


def _grad(y: torch.Tensor, wrt: torch.Tensor, create_graph: bool) -> torch.Tensor:
    """Gradient of y.sum() wrt ``wrt``; zeros if y does not depend on it.

    A constant test function (u = 1) has no graph back to the trunk, which autograd
    reports as an error or None. Its derivatives are exactly zero, so return that.
    """
    if not y.requires_grad:
        return torch.zeros_like(wrt)
    (g,) = torch.autograd.grad(
        y.sum(), wrt, create_graph=create_graph, allow_unused=True, retain_graph=True
    )
    return torch.zeros_like(wrt) if g is None else g


def derivatives(
    u_fn: UFn, branch: torch.Tensor, trunk: torch.Tensor, *, create_graph: bool = True
) -> Derivatives:
    """Autodiff u, its first derivatives and the three second derivatives in the operator.

    ``create_graph=True`` keeps the graph so parameter gradients flow through the second
    derivatives (training). ``False`` detaches the results for diagnostics and Greeks.
    Must run with autograd enabled (not under ``torch.no_grad``).
    """
    with torch.enable_grad():
        t = trunk.detach().requires_grad_(True)
        u = u_fn(branch, t)
        # First derivatives always keep their graph: the second derivatives differentiate
        # them. Only the LAST backward pass decides whether a parameter graph survives.
        u_x, u_nu, u_tau = _grad(u, t, True).unbind(-1)
        u_xx, u_xnu, _ = _grad(u_x, t, create_graph).unbind(-1)
        u_nux, u_nunu, _ = _grad(u_nu, t, create_graph).unbind(-1)
    d = Derivatives(u, u_x, u_nu, u_tau, u_xx, u_xnu, u_nux, u_nunu)
    if create_graph:
        return d
    # Second derivatives are already graph-free; drop the graph from u and first derivatives.
    return Derivatives(
        u.detach(), u_x.detach(), u_nu.detach(), u_tau.detach(), u_xx, u_xnu, u_nux, u_nunu
    )


def operator_value(d: Derivatives, branch: torch.Tensor, trunk: torch.Tensor) -> torch.Tensor:
    """N[u] in physical coordinates (SPEC section 2), shape (N,)."""
    kappa, theta, sigma, rho, r = branch.unbind(-1)
    nu = trunk[..., 1]
    return (
        (r - nu / 2) * d.u_x
        + rho * sigma * nu * d.u_xnu
        + (sigma**2 * nu / 2) * d.u_nunu
        + (nu / 2) * d.u_xx
        + kappa * (theta - nu) * d.u_nu
        - r * d.u
    )


def apply_operator(u_fn: UFn, branch: torch.Tensor, trunk: torch.Tensor) -> torch.Tensor:
    """N[u_fn], detached. The analytic tests call this on closed-form u."""
    return operator_value(derivatives(u_fn, branch, trunk, create_graph=False), branch, trunk)


def residual(
    u_fn: UFn, branch: torch.Tensor, trunk: torch.Tensor, *, create_graph: bool = True
) -> torch.Tensor:
    """e = u_tau - N[u], shape (N,)."""
    d = derivatives(u_fn, branch, trunk, create_graph=create_graph)
    return d.u_tau - operator_value(d, branch, trunk)


def boundary_target(branch: torch.Tensor, trunk: torch.Tensor) -> torch.Tensor:
    """Finite-boundary targets: 0 at x = -2 and exp(2) - exp(-r tau) at x = +2.

    The side is chosen by the sign of x, so the caller must pass x = +/-2 rows. These are
    training-boundary approximations of the asymptotes. They are never substituted for
    reference prices at x = +/-2 (SPEC section 2).
    """
    r, x, tau = branch[..., 4], trunk[..., 0], trunk[..., 2]
    upper = torch.exp(torch.full_like(x, X_BOUNDARY)) - torch.exp(-r * tau)
    return torch.where(x > 0, upper, torch.zeros_like(x))


def greeks(
    u_fn: UFn, branch: torch.Tensor, trunk: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(u, Delta, K*Gamma) with Delta = exp(-x) u_x and K*Gamma = exp(-2x)(u_xx - u_x).

    Derived from V = K u, S = K exp(x): dV/dS = exp(-x) u_x and
    K d2V/dS2 = exp(-2x)(u_xx - u_x). Differentiated before any rescaling (SPEC section 5).
    At exactly x = 0 these are the pointwise autodiff values and the singular part of Gamma
    is invisible; metrics must exclude the kink (plan A1).
    """
    d = derivatives(u_fn, branch, trunk, create_graph=False)
    x = trunk[..., 0]
    return d.u, torch.exp(-x) * d.u_x, torch.exp(-2 * x) * (d.u_xx - d.u_x)


@dataclass(frozen=True)
class Points:
    """A set of (branch, trunk) rows in physical units."""

    branch: torch.Tensor
    trunk: torch.Tensor

    def __len__(self) -> int:
        return self.trunk.shape[0]

    def chunk(self, start: int, stop: int) -> Points:
        return Points(self.branch[start:stop], self.trunk[start:stop])


@dataclass(frozen=True)
class LossParts:
    """The three terms and their sum. Differentiable unless produced with ``backward=True``."""

    total: torch.Tensor
    interior: torch.Tensor
    boundary: torch.Tensor
    atm: torch.Tensor


def _residual_sum(model: DeepONet, pts: Points) -> torch.Tensor:
    e = residual(model, pts.branch, pts.trunk)
    return (e**2).sum() + QUARTIC_WEIGHT * (e**4).sum()


def _boundary_sum(model: DeepONet, pts: Points) -> torch.Tensor:
    return ((model(pts.branch, pts.trunk) - boundary_target(pts.branch, pts.trunk)) ** 2).sum()


def _term(
    fn: Callable[[DeepONet, Points], torch.Tensor],
    model: DeepONet,
    pts: Points,
    chunk_size: int | None,
    backward: bool,
) -> torch.Tensor:
    """mean over ``pts`` of the per-row term, built from per-chunk sums divided by N.

    Dividing each chunk's SUM by the full set size N makes every chunk its exact share of
    the set mean, so the accumulated gradient does not depend on ``chunk_size`` (plan A6).
    With ``backward`` each chunk is back-propagated immediately and its graph freed, so peak
    memory is one chunk; the returned value is then detached.
    """
    n = len(pts)
    if n == 0:
        raise ValueError("empty point set")
    size = n if chunk_size is None else chunk_size
    if size < 1:
        raise ValueError("chunk_size must be positive")
    total = torch.zeros((), dtype=pts.trunk.dtype, device=pts.trunk.device)
    for start in range(0, n, size):
        part = fn(model, pts.chunk(start, start + size)) / n
        if backward:
            part.backward()
            part = part.detach()
        total = total + part
    return total


def evaluate_loss(
    model: DeepONet,
    interior: Points,
    atm: Points,
    boundary: Points,
    *,
    chunk_size: int | None = None,
    backward: bool = False,
) -> LossParts:
    """L = P(interior) + B + P(ATM), optionally accumulating parameter gradients in chunks.

    ``backward=True`` ADDS to ``.grad`` (the caller zeroes gradients once per closure, as
    plan A6 requires) and returns detached values. ``backward=False`` returns a
    differentiable total. Both modes give the same value and gradient at any chunk size.
    """
    interior_term = _term(_residual_sum, model, interior, chunk_size, backward)
    boundary_term = _term(_boundary_sum, model, boundary, chunk_size, backward)
    atm_term = _term(_residual_sum, model, atm, chunk_size, backward)
    return LossParts(
        interior_term + boundary_term + atm_term, interior_term, boundary_term, atm_term
    )
