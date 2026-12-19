"""The status rule: cheap P02 checks, regime gates, typed nulls and deterministic files."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import polars as pl
import pytest
import yaml

from deep_svm.config import ROOT, label_config
from deep_svm.labels import LabelPolicy, label_frame, write_atomic
from deep_svm.reference import FourierSettings, Point, fourier
from deep_svm.schema import OUTPUTS, PHYSICAL_FIELDS, STATUSES, conform_results

support = importlib.import_module("support")  # tests/ is on sys.path; no package needed

# The production settings: a coarser grid correctly fails the P02 Fourier convergence checks.
FOURIER = FourierSettings()
POLICY = label_config().labels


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
    assert row["u"] == expected.u and row["delta"] == expected.delta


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


def test_audit_override_only_demotes(frame: pl.DataFrame) -> None:
    queries = support.grid(support.ALL[:5]).queries()
    ids = queries["point_id"].to_list()
    overrides = {ids[0]: {"delta": "PDE audit unresolved: test"}, ids[4]: {"u": "ignored"}}
    result = label_frame(queries, FOURIER, 192, POLICY, overrides)
    assert result["delta_status"][0] == "unresolved" and result["delta_floor"][0] is None
    assert "PDE audit unresolved" in result["reason"][0]
    assert result["u_status"][0] == "accepted"  # other outputs of that row are untouched
    # A bulk-unresolved output is never promoted, and its original reason is kept.
    assert result["u_status"][4] == "unresolved" and "Feller" in result["reason"][4]
    assert result["u"].to_list()[4] == frame["u"][4]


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
