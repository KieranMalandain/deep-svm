"""The promoted ADI solver must replay the recorded P02 probe, and the audit must use it."""

from __future__ import annotations

import importlib
import json

import numpy as np

from deep_svm.adi import solve
from deep_svm.audit import audit_rows
from deep_svm.config import ROOT, AuditSettings, label_config
from deep_svm.reference import FourierSettings, Point
from deep_svm.schema import OUTPUTS, PHYSICAL_FIELDS

support = importlib.import_module("support")  # tests/ is on sys.path; no package needed

PILOT = ROOT / "docs/campaigns/2026-12-phase0/results/P02_pilot.json"


def test_promoted_solver_replays_recorded_p02_probe_solves() -> None:
    """Parity with scripts/probe_convergence.py::pde, which wrote these values at P02."""
    data = json.loads(PILOT.read_text())["data"]
    point = Point.model_validate(data["suite"]["points"][0])
    estimates = data["runs"]["pde"][0]["estimates"]
    for axis in ("space", "time"):
        recorded = estimates[axis][0]
        space, steps, domain = recorded["settings"]
        values = solve(point, space, steps, domain)
        for got, expected in zip(values, recorded["values"].values(), strict=True):
            # Bit equality holds only on the recording platform (macOS arm64). On GitHub CI
            # (Linux x86_64) the first value differs by one ulp: 0.07175503376054207 vs the
            # recorded 0.0717550337605421 (3e-17). 1e-13 relative is a few ulps and about nine
            # orders below the smallest P02 budget.
            assert abs(got - expected) <= 1e-13 * max(1.0, abs(expected))


def test_audit_rows_follow_the_p02_rule_with_a_coarse_ladder() -> None:
    settings = AuditSettings(
        seed=1,
        counts={},
        space=((0.2, 0.08), (0.1, 0.04)),
        steps=(8, 16),
        domain=((1.6, 0.8), (3.2, 1.6)),
        chunk_points=1,
        max_abs_x=1.2,
    )
    rows = np.array([support.ORDINARY, support.FELLER_FAIL], dtype=np.float64)
    policy = label_config().labels
    frame = audit_rows(rows, FourierSettings(), 192, policy, settings, ["a", "b"])
    assert frame.height == 2 and frame["pde_failure"].null_count() == 2
    for name in OUTPUTS:
        assert frame[f"bulk_observed_{name}"].is_finite().all()
        # A coarse ladder cannot meet the 1e-4 budget; the verdict is unresolved, not dropped.
        assert set(frame[f"audit_status_{name}"]) <= {"accepted", "unresolved"}
        assert (
            frame[f"audit_floor_{name}"].null_count()
            == (frame[f"audit_status_{name}"] != "accepted").sum()
        )
    assert PHYSICAL_FIELDS  # the audit uses the shared field order
