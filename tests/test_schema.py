"""Check the actual P01 observations and preserve all attempted keys."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from deep_svm.schema import KEY, OUTPUTS, RESULT_KEY, RESULT_SCHEMA, conform_results, read_rows


def test_real_fixture_counts_and_keys(fixtures_dir: Path) -> None:
    path = fixtures_dir / "reference.json"
    rows = json.loads(path.read_text())["rows"]
    assert len(rows) == 9 and all(len(row) == 30 for row in rows)
    frame = conform_results(read_rows(path))
    assert frame.schema == RESULT_SCHEMA
    assert (
        frame.height == frame.select(*KEY).n_unique() == frame.select(*RESULT_KEY).n_unique() == 9
    )
    assert int(frame["in_box"].sum()) == 7
    assert int(frame["passes_feller"].sum()) == 8
    assert frame.filter(pl.col("in_box") & pl.col("passes_feller")).height == 6
    assert frame.filter(pl.col("tau") == 0).height == 2
    for output in OUTPUTS:
        expected = {"unresolved": 9} if output == "u" else {"unresolved": 8, "undefined": 1}
        assert Counter(frame[f"{output}_status"].to_list()) == expected
        assert frame[f"{output}_floor"].null_count() == 9
    assert_frame_equal(conform_results(frame), frame)


def test_format_equivalence(fixtures_dir: Path, tmp_path: Path) -> None:
    original = read_rows(fixtures_dir / "reference.json")
    canonical = conform_results(original)
    encoded = canonical.select(
        pl.col(name).cast(pl.String).alias(f"  {name.upper().replace('_', ' ')}  ")
        if dtype == pl.Float64
        else pl.col(name).alias(f"  {name.upper().replace('_', ' ')}  ")
        for name, dtype in reversed(list(canonical.schema.items()))
    ).to_dicts()
    path = tmp_path / "numeric-as-text.json"
    path.write_text(json.dumps([*encoded, {key: None for key in encoded[0]}]), encoding="utf-8-sig")
    assert_frame_equal(conform_results(read_rows(path)), canonical)


def test_bad_number_and_coordinates_fail(fixtures_dir: Path) -> None:
    frame = conform_results(read_rows(fixtures_dir / "reference.json")).head(1)
    invalid = frame.with_columns(pl.lit("not a strike").alias("strike"))
    with pytest.raises(pl.exceptions.InvalidOperationError, match="not a strike"):
        conform_results(invalid)
    with pytest.raises(ValueError, match="inconsistent derived spot"):
        conform_results(frame.with_columns(pl.lit(42.0).alias("spot")))
    with pytest.raises(ValueError, match="invalid physical coordinates"):
        conform_results(frame.with_columns(pl.lit(float("nan")).alias("nu")))


def test_failed_rows_and_floors(fixtures_dir: Path) -> None:
    frame = conform_results(read_rows(fixtures_dir / "reference.json")).head(1)
    failed = frame.with_columns(
        pl.lit(None).alias("u"),
        pl.lit("failed").alias("u_status"),
        pl.lit("integration did not converge").alias("reason"),
    )
    kept = conform_results(failed)
    assert kept.select(*RESULT_KEY).rows() == frame.select(*RESULT_KEY).rows()
    assert kept["u"].dtype == kept["u_floor"].dtype == pl.Float64
    assert kept["u"].item() is kept["u_floor"].item() is None
    assert kept["delta"].item() == frame["delta"].item()
    with pytest.raises(ValueError, match="invalid u value"):
        conform_results(failed.with_columns(pl.lit(1.0).alias("u")))
    with pytest.raises(ValueError, match="invalid u value, status, floor or reason"):
        conform_results(failed.with_columns(pl.lit(None).alias("reason")))
    with pytest.raises(ValueError, match="invalid u value, status, floor or reason"):
        conform_results(frame.with_columns(pl.lit("accepted").alias("u_status")))
    with pytest.raises(ValueError, match="duplicate key"):
        conform_results(pl.concat([frame, frame]))
    other_engine = frame.with_columns(pl.lit("other").alias("engine_hash"))
    assert conform_results(pl.concat([frame, other_engine])).height == 2
    with pytest.raises(ValueError, match="conflicting physical query across engines"):
        conform_results(pl.concat([frame, other_engine.with_columns(pl.lit(0.2).alias("nu"))]))
    with pytest.raises(ValueError, match="missing or blank identity"):
        conform_results(frame.with_columns(pl.lit(" ").alias("point_id")))
    with pytest.raises(ValueError, match="sealed inputs are unavailable"):
        conform_results(frame.with_columns(pl.lit("sealed_inputs").alias("split")))


def test_paper_box_and_strict_feller_are_independent(fixtures_dir: Path) -> None:
    row = conform_results(read_rows(fixtures_dir / "reference.json")).head(1)
    proposed = row.with_columns(
        pl.lit(0.5).alias("kappa"),
        pl.lit(0.0625).alias("theta"),
        pl.lit(0.25).alias("sigma"),
        pl.lit(2.01).alias("x"),
        pl.lit(0.4).alias("nu"),
    ).drop("spot", "feller_margin", "in_box", "passes_feller")
    verified = conform_results(proposed)
    assert verified["x"].item() == 2.01
    assert verified["nu"].item() == 0.4
    assert verified["feller_margin"].item() == 0
    assert not verified["passes_feller"].item()
    assert not verified["in_box"].item()
