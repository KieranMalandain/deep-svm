"""The status rule: cheap P02 checks, regime gates, typed nulls and deterministic files."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import polars as pl
import pytest
import yaml

from deep_svm.config import ROOT, LabelPolicy, label_config
from deep_svm.labels import AuditEvidence, label_frame, write_atomic
from deep_svm.reference import FourierSettings, Point, fourier
from deep_svm.schema import OUTPUTS, PHYSICAL_FIELDS, STATUSES, conform_results

support = importlib.import_module("support")  # tests/ is on sys.path; no package needed

# The production settings: a coarser grid correctly fails the P02 Fourier convergence checks.
FOURIER = FourierSettings()
POLICY_FULL = label_config().labels
POLICY = POLICY_FULL


@pytest.fixture(scope="module")
def frame() -> pl.DataFrame:
    rows = (*support.ALL, support.SIGMA_ZERO)
    return label_frame(support.grid(rows).queries(), FOURIER, 192, POLICY)


def _row(frame: pl.DataFrame, index: int) -> dict[str, object]:
    return frame.row(index, named=True)


def test_budgets_and_floors_repeat_frozen_p02_evidence() -> None:
    p02 = yaml.safe_load((ROOT / "config/convergence.yaml").read_text())["tolerances"]
    assert POLICY.price_tolerance == p02["price"]
    assert POLICY.controls_tolerance == p02["controls"]
    assert list(POLICY.greek_tolerances) == p02["bumps"][1:]
    assert list(POLICY.pde_tolerances) == p02["pde"]
    confirmation = json.loads(
        (ROOT / "docs/campaigns/2026-12-phase0/results/P02_confirmation.json").read_text()
    )["data"]["comparisons"]
    ordinary = [c for c in confirmation if c["case_id"] == "ordinary"]
    for o, name in enumerate(OUTPUTS):
        assert POLICY.floors[o] == max(c["outputs"][name]["floor"] for c in ordinary)


def test_every_row_is_retained_with_valid_statuses(frame: pl.DataFrame) -> None:
    assert frame.height == 9
    for name in OUTPUTS:
        assert set(frame[f"{name}_status"]) <= set(STATUSES)
    # The result adapter already enforced the null, floor and reason rules; run it again.
    conform_results(frame.select(*conform_results(frame).columns))


def test_ordinary_row_is_accepted_with_the_p02_floors(frame: pl.DataFrame) -> None:
    row = _row(frame, 0)
    for o, name in enumerate(OUTPUTS):
        assert row[f"{name}_status"] == "accepted"
        assert row[f"{name}_floor"] == POLICY.floors[o]
    assert row["reason"] is None
    expected = fourier(
        Point(
            point_id="p", case_id="c", **dict(zip(PHYSICAL_FIELDS, support.ORDINARY, strict=True))
        ),
        FOURIER,
    )
    # Batch and scalar arithmetic agree bitwise on macOS arm64 but may differ by an ulp elsewhere.
    assert row["u"] == pytest.approx(expected.u, abs=1e-14)
    assert row["delta"] == pytest.approx(expected.delta, abs=1e-14)


def test_short_maturity_greeks_stay_unresolved_with_raw_values(frame: pl.DataFrame) -> None:
    row = _row(frame, 3)
    assert row["u_status"] == "accepted"
    for name in ("delta", "k_gamma"):
        assert row[f"{name}_status"] == "unresolved"
        assert row[name] is not None and row[f"{name}_floor"] is None
    assert "tau <= 0.05" in str(row["reason"])


def test_feller_failing_row_is_unresolved_for_all_outputs(frame: pl.DataFrame) -> None:
    row = _row(frame, 4)
    assert not row["passes_feller"]
    for name in OUTPUTS:
        assert row[f"{name}_status"] == "unresolved" and row[f"{name}_floor"] is None
        assert row[name] is not None


def test_scaled_strike_leaves_normalized_labels_unchanged(frame: pl.DataFrame) -> None:
    base, scaled = _row(frame, 0), _row(frame, 5)
    for name in OUTPUTS:
        assert scaled[name] == pytest.approx(base[name], abs=1e-12)  # type: ignore[arg-type]
        assert scaled[f"{name}_status"] == "accepted"


def test_expiry_rows_are_exact_and_the_kink_is_undefined(frame: pl.DataFrame) -> None:
    kink, itm = _row(frame, 6), _row(frame, 7)
    assert (kink["u"], kink["delta_status"], kink["k_gamma_status"]) == (
        0.0,
        "undefined",
        "undefined",
    )
    assert kink["delta"] is None and kink["k_gamma"] is None and kink["delta_floor"] is None
    assert kink["u_status"] == "accepted" and kink["provenance"] == "payoff"
    assert (itm["delta"], itm["k_gamma"], itm["delta_status"]) == (1.0, 0.0, "accepted")


def test_sigma_zero_is_retained_as_a_typed_failure(frame: pl.DataFrame) -> None:
    row = _row(frame, 8)
    for name in OUTPUTS:
        assert row[f"{name}_status"] == "failed"
        assert row[name] is None and row[f"{name}_floor"] is None
    assert "sigma=0" in str(row["reason"])


AUDIT_COLUMNS = [f"audit_{k}_{n}" for n in OUTPUTS for k in ("status", "floor")]


def _audit_frame(point_id: str) -> pl.DataFrame:
    values: dict[str, object] = {"point_id": [point_id], "strata": ["ordinary"]}
    for name in OUTPUTS:
        values[f"audit_status_{name}"] = ["unresolved"]
        values[f"audit_floor_{name}"] = [None]
    return pl.DataFrame(values, schema_overrides={f"audit_floor_{n}": pl.Float64 for n in OUTPUTS})


def test_audit_verdicts_are_published_beside_never_inside_status_and_floor() -> None:
    queries = support.grid(support.ALL[:3]).queries()
    plain = label_frame(queries, FOURIER, 192, POLICY)
    assert plain.select(AUDIT_COLUMNS).null_count().row(0) == (3,) * len(AUDIT_COLUMNS)
    meta = {"settings": {"seed": 1}, "outputs": "x"}
    evidence = AuditEvidence(_audit_frame(queries["point_id"][0]), meta)
    audited = label_frame(queries, FOURIER, 192, POLICY, evidence)
    # A failed audit changes no bulk column, so being sampled never changes a label.
    bulk = [c for c in plain.columns if c not in AUDIT_COLUMNS + ["audit_strata", "engine_hash"]]
    assert audited.select(bulk).equals(plain.select(bulk))
    assert audited["audit_status_u"].to_list() == ["unresolved", None, None]
    assert audited["audit_strata"].to_list() == ["ordinary", None, None]
    assert audited["u_status"][0] == "accepted"


def test_engine_hash_covers_the_audit_that_publishes_columns() -> None:
    queries = support.grid(support.ALL[:1]).queries()
    frames = [
        label_frame(queries, FOURIER, 192, POLICY, AuditEvidence(_audit_frame("a"), meta))
        for meta in (
            {"settings": {"seed": 1}, "outputs": "x"},
            {"settings": {"seed": 2}, "outputs": "x"},
            {"settings": {"seed": 1}, "outputs": "y"},
        )
    ] + [label_frame(queries, FOURIER, 192, POLICY)]
    assert len({f["engine_hash"][0] for f in frames}) == 4


def test_short_maturity_u_carries_the_p02_confirm_short_floor(frame: pl.DataFrame) -> None:
    confirmation = json.loads(
        (ROOT / "docs/campaigns/2026-12-phase0/results/P02_confirmation.json").read_text()
    )["data"]["comparisons"]
    short = next(c for c in confirmation if c["point_id"] == "confirm-short")
    assert POLICY.short_u_floor == short["outputs"]["u"]["floor"] > POLICY.floors[0]
    assert _row(frame, 3)["u_floor"] == POLICY.short_u_floor
    assert _row(frame, 0)["u_floor"] == POLICY.floors[0]


def test_shipped_ladders_are_the_last_two_levels_of_the_p02_schedule() -> None:
    p02 = yaml.safe_load((ROOT / "config/convergence.yaml").read_text())
    assert POLICY.coarse_cutoff == p02["cutoffs"][-2]
    assert POLICY.coarse_nodes == p02["nodes"][-2]
    assert POLICY.coarse_order == p02["orders"][-2]
    assert list(POLICY.bump_fractions) == p02["bumps"][-2:]
    audit = POLICY_FULL.audit
    assert [list(x) for x in audit.space] == p02["space"][-2:]
    assert list(audit.steps) == p02["time"][-2:]
    assert [list(x) for x in audit.domain] == p02["domain"][-2:]
    assert audit.max_abs_x < audit.domain[0][0]


def test_value_shape_violation_demotes_all_three_outputs() -> None:
    """A real validation key (x=-2, tau=5.2e-5): u passes every price check but KΓ is negative."""
    row = (
        1.8244934007525444,
        0.05610243358649314,
        0.16927929632365704,
        -0.7638139532878995,
        0.03624891355633736,
        -2.0,
        0.12505027746781708,
        5.1830895245075226e-05,
        1.0,
    )
    result = label_frame(support.grid((row,)).queries(), FOURIER, 192, POLICY)
    assert result["check_ratio_u"][0] <= 1.0 and result["k_gamma"][0] < -1e-8
    for name in OUTPUTS:
        assert result[f"{name}_status"][0] == "unresolved" and result[f"{name}_floor"][0] is None
    assert "value shape" in result["reason"][0]


def test_failed_regime_budget_is_reported_with_the_failing_check() -> None:
    tight = LabelPolicy.model_validate(
        {
            **POLICY.model_dump(include=set(LabelPolicy.model_fields)),
            "greek_tolerances": (1e-14, 1e-14),
        }
    )
    result = label_frame(support.grid((support.ORDINARY,)).queries(), FOURIER, 192, tight)
    assert result["delta_status"][0] == "unresolved"
    assert "bump" in result["reason"][0] and result["delta"][0] is not None


def test_rerun_writes_identical_bytes(tmp_path: Path) -> None:
    queries = support.grid(support.ALL[:3]).queries()
    first = write_atomic(label_frame(queries, FOURIER, 192, POLICY), tmp_path / "a.parquet")
    second = write_atomic(label_frame(queries, FOURIER, 192, POLICY), tmp_path / "b.parquet")
    assert first == second
    assert (tmp_path / "a.parquet").read_bytes() == (tmp_path / "b.parquet").read_bytes()
    assert not list(tmp_path.glob("*.partial*"))
