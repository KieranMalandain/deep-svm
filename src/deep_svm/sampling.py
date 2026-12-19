"""Training-point samplers: Table I draws, strict Feller rejection and the x warps (plan A4).

One scrambled 8-D Sobol stream feeds every point. Columns map to
(kappa, theta, sigma, rho, r | u_x | nu, tau); everything except x is linear in the paper
box (``transforms.PAPER_BOUNDS``) and x is a function of the u_x column:

* ``R``  (report Eq. 14, kept verbatim): x = 2 tanh(2 (2 u_x - 1)). dx/du_x =
  8 sech^2(2 (2 u_x - 1)) is LARGEST at x = 0, so the density is LOWEST at the strike and
  highest at the outer ends. It spans only +/-2 tanh 2 = +/-1.928. The report's prose says
  "centre clustering"; the formula does the opposite, and the plan keeps the formula to
  reconstruct what was actually run.
* ``B``  (v1.1 baseline): x = atanh((2 u_x - 1) tanh 2). dx/du_x is smallest at x = 0, so
  the density is HIGHEST at the strike, and it spans the full [-2, 2].
* ``uniform``: x = 4 u_x - 2, the plan's separate control.
* ``atm``: x uniform on [-0.05, 0.05]; ``boundary``: x = -2, +2 alternating (even split).

Feller (SPEC section 2): rows are rejected JOINTLY unless 2 kappa theta > sigma^2, strictly,
and the stream continues until the count is exact. That is not resampling sigma alone: it
shifts the accepted (kappa, theta, sigma) joint law. Acceptance is ~0.518 for the box
(measured here; P03 saw 0.505-0.525 on 256-vector sets).

Determinism: a fixed seed gives a fixed stream, and the first n accepted rows of a larger
request equal an n-row request. ``proposed`` is the stream position after the last accepted
row, so ``offset=draw.proposed`` continues the same stream for a disjoint refinement draw.
Separate sets (interior, ATM, boundary, validation) must use different seeds.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import qmc

from deep_svm.model import BRANCH_NAMES
from deep_svm.transforms import PAPER_BOUNDS

Kind = Literal["R", "B", "uniform", "atm", "boundary"]
X_MAX = 2.0
ATM_HALF_WIDTH = 0.05
_BLOCK = 4096  # proposals per block; the stream is identical for any block size

Array = NDArray[np.float64]


def feller_ok(kappa: Array, theta: Array, sigma: Array) -> NDArray[np.bool_]:
    """Strict Feller: 2 kappa theta > sigma^2. Equality is rejected (SPEC section 2)."""
    return 2.0 * kappa * theta > sigma**2


def warp_r(u: Array) -> Array:
    """Report Eq. 14. Spans +/-2 tanh 2, lowest density at x = 0."""
    return 2.0 * np.tanh(2.0 * (2.0 * u - 1.0))


def warp_b(u: Array) -> Array:
    """Inverse-tanh warp. Spans [-2, 2], highest density at x = 0.

    Clipped to +/-2 because atanh(tanh 2) can land one ulp outside the box.
    """
    z = 2.0 * u - 1.0
    return np.clip(np.arctanh(z * np.tanh(X_MAX)), -X_MAX, X_MAX)


def analytic_density(kind: Literal["R", "B"], x: Array) -> Array:
    """Density of x implied by a uniform u_x: du/dx, valid on the warp's support.

    R: 1 / (8 - 2 x^2), because sech^2(2z) = 1 - (x/2)^2.  B: sech^2(x) / (2 tanh 2).
    """
    if kind == "R":
        return 1.0 / (8.0 - 2.0 * x**2)
    return 1.0 / (np.cosh(x) ** 2 * 2.0 * np.tanh(X_MAX))


@dataclass(frozen=True)
class Draw:
    """Accepted rows in PHYSICAL units, in the model's input order.

    ``branch`` is (n, 5) kappa, theta, sigma, rho, r and ``trunk`` is (n, 3) x, nu, tau.
    ``u_x`` is the raw Sobol coordinate behind x, kept so a warp can be audited.
    ``offset`` and ``proposed`` are the stream positions before the first and after the last
    accepted row.
    """

    branch: Array
    trunk: Array
    u_x: Array
    offset: int
    proposed: int

    @property
    def acceptance(self) -> float:
        """Accepted / proposed over this draw's stream span."""
        return len(self.branch) / (self.proposed - self.offset)


def _linear(u: Array, name: str) -> Array:
    low, high = PAPER_BOUNDS[name]
    return low + (high - low) * u


def sample_points(n: int, seed: int, kind: Kind, *, offset: int = 0) -> Draw:
    """Draw ``n`` Feller-passing rows with x built as ``kind`` from a seeded Sobol stream."""
    if n < 1:
        raise ValueError("n must be positive")
    engine = qmc.Sobol(d=8, scramble=True, seed=seed)
    if offset:
        engine.fast_forward(offset)
    kept: list[Array] = []
    kept_rows = 0
    position = offset
    end = offset
    while kept_rows < n:
        # Block sizes that are not stream-aligned powers of two (after an offset, or after a
        # partial block) only trigger scipy's balance-property warning. The sequence itself
        # is the same Sobol stream, and prefix consistency is what we rely on and test.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*balance properties.*")
            block = engine.random(_BLOCK)
        kappa, theta, sigma = (_linear(block[:, i], BRANCH_NAMES[i]) for i in range(3))
        ok = feller_ok(kappa, theta, sigma)
        take = np.flatnonzero(ok)[: n - kept_rows]
        if take.size:
            kept.append(block[take])
            kept_rows += take.size
            end = position + int(take[-1]) + 1
        position += block.shape[0]
    u = np.concatenate(kept)
    branch = np.column_stack([_linear(u[:, i], BRANCH_NAMES[i]) for i in range(5)])
    u_x = u[:, 5]
    if kind == "R":
        x = warp_r(u_x)
    elif kind == "B":
        x = warp_b(u_x)
    elif kind == "uniform":
        x = _linear(u_x, "x")
    elif kind == "atm":
        x = ATM_HALF_WIDTH * (2.0 * u_x - 1.0)
    else:
        x = np.where(np.arange(n) % 2 == 0, -X_MAX, X_MAX)
    trunk = np.column_stack([x, _linear(u[:, 6], "nu"), _linear(u[:, 7], "tau")])
    return Draw(branch, trunk, u_x, offset, end)
