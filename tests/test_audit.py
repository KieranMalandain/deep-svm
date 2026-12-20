"""Audit selection is deterministic, input-only and stratified."""

from __future__ import annotations

import importlib
import inspect

import numpy as np

from deep_svm.audit import STRATA, select_targets
from deep_svm.config import AuditSettings
from deep_svm.frozen import FrozenGrid

support = importlib.import_module("support")  # tests/ is on sys.path; no package needed


def _settings(**counts: int) -> AuditSettings:
    return AuditSettings(
        seed=7,
        counts={name: counts.get(name, 3) for name in STRATA},
        space=((0.025, 0.01), (0.0125, 0.005)),
        steps=(64, 128),
        domain=((1.6, 0.8), (3.2, 1.6)),
        chunk_points=4,
        max_abs_x=1.2,
    )


def _grids() -> dict[str, FrozenGrid]:
    rng = np.random.default_rng(0)
    base = np.array(support.ORDINARY)
    n = 400
    points = np.tile(base, (n, 1))
    points[:, 5] = rng.uniform(-2, 2, n)  # x, including out-of-range wings
    points[:, 6] = rng.uniform(0.01, 0.4, n)  # nu
    points[:, 7] = rng.uniform(0.001, 1, n)  # tau
    points[:, 2] = rng.uniform(0.1, 0.9, n)  # sigma; some rows fail Feller
    cube = points.reshape(1, 1, n, 9)
    dense = cube.copy()
    dense[..., 5] = rng.uniform(-0.05, 0.05, n)
    return {
        "headline": FrozenGrid("h" * 64, "validation", "headline", cube, ("headline",)),
        "dense_strike": FrozenGrid("d" * 64, "validation", "dense_strike", dense, ("dense",)),
        "slide8": FrozenGrid("s" * 64, "diagnostics", "slide8", cube, ("slide8-1",)),
    }


def test_selection_is_deterministic_and_covers_every_stratum() -> None:
    first = select_targets(_grids(), _settings())
    assert first == select_targets(_grids(), _settings())
    covered = {stratum for target in first for stratum in target.strata}
    assert covered == set(STRATA)
    assert len({t.point_id for t in first}) == len(first)


def test_selected_points_satisfy_their_stratum_and_the_pde_domain() -> None:
    grids = _grids()
    for target in select_targets(grids, _settings(wings=20)):
        row = grids[target.grid].points.reshape(-1, 9)[target.index]
        x, nu, tau = row[5], row[6], row[7]
        assert tau > 0 and abs(x) < 1.2
        for stratum in target.strata:
            assert {
                "atm": abs(x) <= 0.05,
                "dense_atm": abs(x) <= 0.05 and target.grid == "dense_strike",
                "wings": abs(x) > 0.05,
                "short_maturity": tau <= 0.05,
                "low_variance": nu <= 0.04,
                "high_variance": nu >= 0.30,
                "ordinary": 0.05 <= nu <= 0.14 and 0.2 <= tau <= 0.65 and abs(x) <= 0.20,
                "feller_failing": 2 * row[0] * row[1] <= row[2] ** 2,
            }[stratum]


def test_selection_depends_only_on_the_input_points_and_the_seed() -> None:
    """No label output can enter: only the point arrays and settings are consulted."""
    grids = _grids()
    relabeled = {
        name: FrozenGrid("z" * 64, "other", name, grid.points.copy(), ("renamed",))
        for name, grid in grids.items()
    }
    base = [(t.grid, t.index, t.strata) for t in select_targets(grids, _settings())]
    assert base == [(t.grid, t.index, t.strata) for t in select_targets(relabeled, _settings())]
    assert list(inspect.signature(select_targets).parameters) == ["grids", "settings"]
    other = AuditSettings.model_validate({**_settings().model_dump(), "seed": 8})
    assert base != [(t.grid, t.index, t.strata) for t in select_targets(grids, other)]
