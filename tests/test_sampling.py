"""Samplers: strict Feller rejection, determinism and the two x warps (plan A4)."""

from __future__ import annotations

import numpy as np
import pytest

from deep_svm.model import BRANCH_HIGH, BRANCH_LOW, BRANCH_NAMES
from deep_svm.sampling import (
    analytic_density,
    feller_ok,
    sample_points,
    warp_b,
    warp_r,
)
from deep_svm.transforms import PAPER_BOUNDS

N = 20_000


def test_feller_is_strict_and_equality_is_rejected():
    # 2 * 1 * 0.125 == 0.5**2 == 0.25 exactly in binary64.
    kappa, theta = np.array([1.0, 1.0, 1.0]), np.array([0.125] * 3)
    sigma = np.array([0.5, np.nextafter(0.5, 1.0), np.nextafter(0.5, 0.0)])
    assert feller_ok(kappa, theta, sigma).tolist() == [False, False, True]


@pytest.mark.parametrize("kind", ("R", "B", "uniform", "atm", "boundary"))
def test_every_row_is_in_box_and_passes_strict_feller(kind: str):
    d = sample_points(5_000, 3, kind)  # type: ignore[arg-type]
    assert d.branch.shape == (5_000, 5) and d.trunk.shape == (5_000, 3)
    assert feller_ok(d.branch[:, 0], d.branch[:, 1], d.branch[:, 2]).all()
    for j, name in enumerate(("kappa", "theta", "sigma", "rho", "r")):
        lo, hi = PAPER_BOUNDS[name]
        assert d.branch[:, j].min() >= lo and d.branch[:, j].max() <= hi
    for j, name in enumerate(("x", "nu", "tau")):
        lo, hi = PAPER_BOUNDS[name]
        assert d.trunk[:, j].min() >= lo and d.trunk[:, j].max() <= hi


def test_feller_acceptance_is_about_half():
    """Measured 0.518 for the box; P03 saw 0.5049-0.5246 on 256-vector sets."""
    for seed in (0, 1, 2):
        assert 0.505 <= sample_points(N, seed, "B").acceptance <= 0.53


def test_draws_are_deterministic_prefix_consistent_and_continuable():
    a, b = sample_points(300, 5, "R"), sample_points(300, 5, "R")
    assert np.array_equal(a.branch, b.branch) and np.array_equal(a.trunk, b.trunk)
    assert not np.array_equal(a.trunk, sample_points(300, 6, "R").trunk)
    big = sample_points(5_000, 5, "R")
    assert np.array_equal(big.branch[:300], a.branch)
    # Continuing at ``proposed`` gives rows disjoint from, and following, the first draw.
    follow = sample_points(300, 5, "R", offset=a.proposed)
    both = sample_points(600, 5, "R")
    assert np.array_equal(both.trunk[300:], follow.trunk)
    assert follow.offset == a.proposed and follow.proposed > a.proposed


def test_warp_ranges_and_monotonicity():
    u = np.linspace(0.0, 1.0, 100_001)
    r, b = warp_r(u), warp_b(u)
    assert np.all(np.diff(r) > 0) and np.all(np.diff(b) > 0)
    assert np.isclose(r.max(), 2 * np.tanh(2.0), atol=1e-15) and np.isclose(
        r.max(), 1.928, atol=1e-3
    )
    assert b.min() == -2.0 and b.max() == 2.0 and np.abs(b).max() <= 2.0
    assert warp_r(np.array([0.5]))[0] == 0.0 and abs(warp_b(np.array([0.5]))[0]) < 1e-15


def _density(x: np.ndarray, lo: float, hi: float) -> float:
    return float(np.mean((x >= lo) & (x < hi)) / (hi - lo))


def test_r_has_lowest_density_at_the_strike_and_b_has_highest():
    r = sample_points(100_000, 1, "R").trunk[:, 0]
    b = sample_points(100_000, 1, "B").trunk[:, 0]
    # R: |x| < 0.1 versus the outermost populated band 1.7 <= |x| < 1.9.
    r_centre, r_edge = _density(r, -0.1, 0.1), _density(np.abs(r), 1.7, 1.9) / 2
    b_centre, b_edge = _density(b, -0.1, 0.1), _density(np.abs(b), 1.7, 1.9) / 2
    assert r_centre < r_edge
    assert b_centre > b_edge
    # Sampled densities match du/dx from the formula (3 % covers ~1.4 % Monte Carlo noise).
    assert r_centre == pytest.approx(float(analytic_density("R", np.array(0.0))), rel=0.03)
    assert b_centre == pytest.approx(float(analytic_density("B", np.array(0.0))), rel=0.03)
    assert r_centre == pytest.approx(0.125, rel=0.03)  # 1 / 8


def test_analytic_densities_integrate_to_one_on_their_support():
    for kind, half in (("R", 2 * np.tanh(2.0)), ("B", 2.0)):
        x = np.linspace(-half, half, 200_001)
        f = analytic_density(kind, x)  # type: ignore[arg-type]
        assert np.trapezoid(f, x) == pytest.approx(1.0, abs=1e-6)


def test_atm_and_boundary_sets():
    atm = sample_points(1_000, 2, "atm").trunk[:, 0]
    assert atm.min() >= -0.05 and atm.max() <= 0.05 and atm.min() < -0.045 and atm.max() > 0.045
    bnd = sample_points(1_001, 2, "boundary").trunk[:, 0]
    assert set(np.unique(bnd)) == {-2.0, 2.0} and abs((bnd > 0).sum() - (bnd < 0).sum()) <= 1


def test_rejects_non_positive_count():
    with pytest.raises(ValueError, match="positive"):
        sample_points(0, 0, "B")


def test_branch_column_order_matches_the_model():
    """Each sampled column lies in the model's bounds for that column, and spans most of them."""
    d = sample_points(5_000, 4, "B")
    for j, name in enumerate(BRANCH_NAMES):
        lo, hi = BRANCH_LOW[j], BRANCH_HIGH[j]
        col = d.branch[:, j]
        assert col.min() >= lo and col.max() <= hi, name
        assert col.max() - col.min() > 0.8 * (hi - lo), name
