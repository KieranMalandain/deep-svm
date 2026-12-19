"""Synthetic public-box queries shared by the A02 tests. No data/ files are read."""

from __future__ import annotations

import numpy as np

from deep_svm.frozen import FrozenGrid

# kappa, theta, sigma, rho, r, x, nu, tau, strike
ORDINARY = (1.82, 0.058, 0.21, -0.74, 0.039, -0.027, 0.049, 0.34, 1.0)
WING = (2.19, 0.095, 0.28, -0.38, 0.016, -0.211, 0.086, 0.62, 1.0)
HIGH_VARIANCE = (2.52, 0.143, 0.31, -0.28, 0.028, 0.038, 0.319, 0.73, 1.0)
SHORT = (1.48, 0.052, 0.36, -0.67, 0.036, 0.012, 0.019, 0.03, 1.0)
FELLER_FAIL = (0.81, 0.035, 0.74, -0.57, 0.042, -0.091, 0.033, 0.53, 1.0)
SCALED = (1.82, 0.058, 0.21, -0.74, 0.039, -0.027, 0.049, 0.34, 7.0)
EXPIRY_KINK = (1.5, 0.06, 0.2, -0.7, 0.03, 0.0, 0.04, 0.0, 1.0)
EXPIRY_ITM = (1.5, 0.06, 0.2, -0.7, 0.03, 0.25, 0.04, 0.0, 1.0)
SIGMA_ZERO = (1.5, 0.06, 0.0, -0.7, 0.03, 0.1, 0.04, 0.25, 1.0)
ALL = (ORDINARY, WING, HIGH_VARIANCE, SHORT, FELLER_FAIL, SCALED, EXPIRY_KINK, EXPIRY_ITM)


def grid(rows: tuple[tuple[float, ...], ...], name: str = "synthetic") -> FrozenGrid:
    """One vector, one state, one strike axis, so IDs are -v000-s00-xNNN."""
    points = np.array([[list(rows)]], dtype=np.float64)
    return FrozenGrid("a" * 64, "validation", name, points, (name,))
