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

    def correction(self, branch: torch.Tensor, trunk: torch.Tensor) -> torch.Tensor:
        """The smooth part tau * Softplus(b . t). Everything except the payoff."""
        return trunk[..., 2] * nn.functional.softplus(self.dot(branch, trunk))

    def forward(self, branch: torch.Tensor, trunk: torch.Tensor) -> torch.Tensor:
        return payoff(trunk[..., 0]) + self.correction(branch, trunk)
