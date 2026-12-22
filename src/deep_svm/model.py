"""The report's DeepONet with the Eq. 10 price ansatz (plan A3).

    u(x, nu, tau; kappa, theta, sigma, rho, r)
        = max(exp(x) - 1, 0) + tau * Softplus(b(branch) . t(trunk))

Why this shape, and what it implies:

* The payoff term makes the terminal condition exact at every parameter and
  weight setting, and ``tau * Softplus(.) >= 0`` makes ``u >= payoff`` exact too.
  Neither is learned, so neither is a loss term.
* The payoff is the ONLY non-smooth piece. Its x-derivative jumps by exp(x)
  across x = 0, so Delta = exp(-x) u_x has an exact unit jump at the strike for
  every tau > 0, on any weights (plan A1; ``tests/test_pde.py`` measures it).
  That is a property of the ansatz, not of training.
* Inputs are scaled to [-1, 1] INSIDE the forward pass. The PDE operator
  differentiates with respect to PHYSICAL x, nu, tau (SPEC section 2), so the
  chain rule through the scaling must be part of the autograd graph. Scaling
  outside the graph would silently return derivatives in scaled units.
* The dot product is unscaled and has no extra bias (plan A3).

B04M adds a ``base`` option (``DeepONetConfig.base``). ``eq10`` (the default) is the ansatz above,
unchanged bit for bit. The other bases replace the kinked payoff by a function that is smooth for
tau > 0 and make the head signed, u = base + tau * (b . t), so the strike source (nu/2) delta(x)
shows up in the pointwise residual instead of hiding in a kink
(docs/findings/mac_pilot_2026-12-20.md section 8). Every base returns the exact payoff at tau = 0.
C02 adds ``integrated_variance``, the exact Heston price at zero vol-of-vol. ``black_scholes`` holds
the variance at nu, which leaves a mean-reversion term in the residual; this base leaves only the
two sigma terms. It is published prior art (PIRanNN, arXiv:2611.19792), not ours.

The default dtype is float64 because the derivative gates compare second
derivatives against analytic identities to ~1e-12. Training precision is a
separate Phase A04/B decision and is a constructor argument, not a code change.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from deep_svm.transforms import PAPER_BOUNDS

BRANCH_NAMES = ("kappa", "theta", "sigma", "rho", "r")
TRUNK_NAMES = ("x", "nu", "tau")
BRANCH_LOW = tuple(PAPER_BOUNDS[n][0] for n in BRANCH_NAMES)
BRANCH_HIGH = tuple(PAPER_BOUNDS[n][1] for n in BRANCH_NAMES)
TRUNK_LOW = tuple(PAPER_BOUNDS[n][0] for n in TRUNK_NAMES)
TRUNK_HIGH = tuple(PAPER_BOUNDS[n][1] for n in TRUNK_NAMES)


BASES = ("eq10", "payoff_signed", "smooth_payoff", "black_scholes", "integrated_variance")
# Bases whose u has the payoff's kink at x = 0 for every tau > 0 (Delta has a unit jump there).
KINKED_BASES = ("eq10", "payoff_signed")


@dataclass(frozen=True)
class DeepONetConfig:
    """Architecture knobs. Defaults are the plan's A3 proposal; the report gives none.

    ``width`` is the hidden width of both nets and ``p`` the shared embedding size.
    The plan says to pilot width 64 and 256 (p = width) only if 128 is unstable.
    ``depth`` counts hidden GELU layers: one input layer plus ``depth - 1`` residual
    layers, followed by a linear (non-GELU) output layer.
    """

    width: int = 128
    p: int = 128
    depth: int = 4
    base: str = "eq10"
    epsilon: float | None = None

    def __post_init__(self) -> None:
        if self.base not in BASES:
            raise ValueError(f"unknown base {self.base!r}; choose from {BASES}")
        if self.base == "smooth_payoff" and (self.epsilon is None or not self.epsilon > 0):
            raise ValueError(f"base 'smooth_payoff' needs epsilon > 0, got {self.epsilon!r}")
        if self.base != "smooth_payoff" and self.epsilon is not None:
            raise ValueError(f"epsilon is only for base 'smooth_payoff', not {self.base!r}")


def payoff(x: torch.Tensor) -> torch.Tensor:
    """Terminal payoff u = max(exp(x) - 1, 0), exact at x = 0.

    ``expm1`` keeps it accurate near x = 0. ``torch.where`` fixes the autodiff tie
    convention: at exactly x = 0 the derivative is taken from the zero branch
    (d/dx = 0, d2/dx2 = 0). The kink is excluded from smooth-derivative metrics
    (plan A1, SPEC section 5); the jump is measured at x = +/-eps instead.
    """
    return torch.where(x > 0, torch.expm1(x), torch.zeros_like(x))


class ResidualNet(nn.Module):
    """One branch or trunk net: GELU(Wz+b), then h <- h + GELU(Wh+b), then linear to p.

    Xavier-uniform weights and zero biases, per plan A3. The output layer is linear so
    the dot product of the two nets is not squashed before Softplus.
    """

    def __init__(self, in_dim: int, config: DeepONetConfig, dtype: torch.dtype) -> None:
        super().__init__()
        if config.depth < 1:
            raise ValueError("depth must be at least 1")
        dims = [in_dim] + [config.width] * config.depth
        layers = [nn.Linear(dims[i], dims[i + 1], dtype=dtype) for i in range(config.depth)]
        out = nn.Linear(config.width, config.p, dtype=dtype)
        for layer in (*layers, out):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.layers = nn.ModuleList(layers)
        self.out = out

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = nn.functional.gelu(self.layers[0](z))
        for layer in self.layers[1:]:
            h = h + nn.functional.gelu(layer(h))
        return self.out(h)


def _scale(z: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Linear map of the paper box to [-1, 1]: 2 (z - low) / (high - low) - 1."""
    return 2.0 * (z - low) / (high - low) - 1.0


class DeepONet(nn.Module):
    """Eq. 10 DeepONet. ``forward(branch, trunk)`` pairs row i of each, returns shape (N,).

    ``branch`` is (N, 5) in the order kappa, theta, sigma, rho, r and ``trunk`` is
    (N, 3) in the order x, nu, tau, both in PHYSICAL units. Rows never interact, so
    differentiating ``u.sum()`` gives per-row derivatives (plan A5).

    Inputs outside the paper box are not clipped (SPEC section 2): the scaling
    extrapolates linearly and the network sees values beyond [-1, 1].
    """

    branch_low: torch.Tensor
    branch_high: torch.Tensor
    trunk_low: torch.Tensor
    trunk_high: torch.Tensor

    def __init__(
        self, config: DeepONetConfig | None = None, dtype: torch.dtype = torch.float64
    ) -> None:
        super().__init__()
        self.config = config or DeepONetConfig()
        self.branch_net = ResidualNet(len(BRANCH_NAMES), self.config, dtype)
        self.trunk_net = ResidualNet(len(TRUNK_NAMES), self.config, dtype)
        # Buffers so .to(device/dtype) moves them with the weights; not trained.
        for name, values in (
            ("branch_low", BRANCH_LOW),
            ("branch_high", BRANCH_HIGH),
            ("trunk_low", TRUNK_LOW),
            ("trunk_high", TRUNK_HIGH),
        ):
            self.register_buffer(name, torch.tensor(values, dtype=dtype))

    def dot(self, branch: torch.Tensor, trunk: torch.Tensor) -> torch.Tensor:
        """Unscaled b . t with no extra bias, shape (N,)."""
        b = self.branch_net(_scale(branch, self.branch_low, self.branch_high))
        t = self.trunk_net(_scale(trunk, self.trunk_low, self.trunk_high))
        return (b * t).sum(dim=-1)

    @property
    def kinked(self) -> bool:
        """True when u keeps the payoff's kink at x = 0 (Delta jumps by one there)."""
        return self.config.base in KINKED_BASES

    def base_value(self, branch: torch.Tensor, trunk: torch.Tensor) -> torch.Tensor:
        """The fixed (untrained) part of u. At tau = 0 it is the exact payoff for every base."""
        x = trunk[..., 0]
        if self.config.base in KINKED_BASES:
            return payoff(x)
        tau = trunk[..., 2]
        # Double-where: ``torch.where`` evaluates both branches, so the tau = 0 rows get a safe
        # tau = 1 inside the smooth formula. Without it sqrt(0) / 0-division would put NaN or inf
        # into the gradients (0 * inf = NaN) even though the selected value is the payoff.
        positive = tau > 0
        safe_tau = torch.where(positive, tau, torch.ones_like(tau))
        r = branch[..., 4]
        if self.config.base == "smooth_payoff":
            smooth = _smooth_payoff(x, safe_tau, r, self.config.epsilon or 0.0)
        elif self.config.base == "black_scholes":
            smooth = _black_scholes(x, trunk[..., 1], safe_tau, r)
        else:
            w = _integrated_variance(trunk[..., 1], safe_tau, branch[..., 0], branch[..., 1])
            smooth = _black_scholes_total_variance(x, w, r * safe_tau)
        return torch.where(positive, smooth, payoff(x))

    def correction(self, branch: torch.Tensor, trunk: torch.Tensor) -> torch.Tensor:
        """u minus the base. eq10: tau * Softplus(b . t) >= 0. Other bases: signed tau * (b . t)."""
        if self.config.base == "eq10":
            return trunk[..., 2] * nn.functional.softplus(self.dot(branch, trunk))
        return trunk[..., 2] * self.dot(branch, trunk)

    def forward(self, branch: torch.Tensor, trunk: torch.Tensor) -> torch.Tensor:
        if self.config.base == "eq10":
            return payoff(trunk[..., 0]) + self.correction(branch, trunk)
        return self.base_value(branch, trunk) + self.correction(branch, trunk)


def _smooth_payoff(
    x: torch.Tensor, tau: torch.Tensor, r: torch.Tensor, epsilon: float
) -> torch.Tensor:
    """V2-A: h = ((y - F) + sqrt((y - F)^2 + eps^2 tau)) / 2 with y = exp(x), F = exp(-r tau).

    ``y - F`` is built as expm1(x) - expm1(-r tau) so it stays accurate at small tau. For
    y - F < 0 the textbook form cancels, so the algebraically equal eps^2 tau / (2 (s - a)) is
    used there. Each branch of the ``where`` gets inputs that are safe for ITS formula
    (``ap`` >= 0, ``an`` <= 0): with the raw ``a`` the unselected branch can have s == a for
    tiny tau, i.e. 0 / 0 in backward, and NaN reaches u_x, u_tau, u_xx and the parameter
    gradients. Needs tau > 0 (the caller passes the safe tau).
    """
    a = torch.expm1(x) - torch.expm1(-r * tau)
    e2 = epsilon**2 * tau
    ap, an = a.clamp(min=0), a.clamp(max=0)
    return torch.where(
        a > 0, (ap + torch.sqrt(ap * ap + e2)) / 2, e2 / (2 * (torch.sqrt(an * an + e2) - an))
    )


def _black_scholes(
    x: torch.Tensor, nu: torch.Tensor, tau: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    """V2-B: C_BS(S = exp(x), K = 1, r, vol = sqrt(nu), tau) = y N(d1) - F N(d2). Needs tau > 0.

    Requires nu > 0 (sqrt(nu tau) divides d1); the paper box has nu >= 0.01.

    ``ndtr`` is erfc-based, so the tails keep absolute accuracy; the two terms cancel only
    where both are O(y) (deep ITM), leaving an absolute error ~1e-16.
    """
    s = torch.sqrt(nu * tau)
    d1 = (x + (r + nu / 2) * tau) / s
    d2 = d1 - s
    return torch.exp(x) * torch.special.ndtr(d1) - torch.exp(-r * tau) * torch.special.ndtr(d2)


def _integrated_variance(
    nu: torch.Tensor, tau: torch.Tensor, kappa: torch.Tensor, theta: torch.Tensor
) -> torch.Tensor:
    """w = int_0^tau E[nu_s] ds = theta tau + (nu - theta) (1 - exp(-kappa tau)) / kappa.

    Needs kappa > 0 (the paper box has kappa >= 0.5). ``expm1`` because 1 - exp(-kappa tau) loses
    every digit as kappa tau -> 0. w is an average of nu and theta times tau, so
    w >= min(nu, theta) tau > 0 and its square root and reciprocal are safe wherever tau > 0.
    """
    return theta * tau - (nu - theta) * torch.expm1(-kappa * tau) / kappa


def _black_scholes_total_variance(
    x: torch.Tensor, w: torch.Tensor, rate_time: torch.Tensor
) -> torch.Tensor:
    """C_BS(S = exp(x), K = 1) at total variance w > 0 and discount exp(-rate_time).

    The same formula as ``_black_scholes`` with w for nu tau. That function is NOT rewritten to
    call this one: grouping d1 as x + r tau + w / 2 instead of x + (r + nu / 2) tau changes the last
    bits, and V2-B checkpoints must keep evaluating and resuming bit for bit.
    """
    s = torch.sqrt(w)
    d1 = (x + rate_time + w / 2) / s
    d2 = d1 - s
    return torch.exp(x) * torch.special.ndtr(d1) - torch.exp(-rate_time) * torch.special.ndtr(d2)
