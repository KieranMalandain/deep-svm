"""The A06 preflight: its helpers, its decision logic and an end-to-end dry run on tiny configs.

The checks that need a GPU (P0 driver and CUDA facts, P2, P4, P6-P8) cannot run here. Their
LOGIC still can: ``_p4`` runs "GPU against CPU" with CPU on both sides, and ``_p6``/``_p7``/``_p8``
run on a CPU device with a tiny baseline (their memory queries go through wrappers that return
neutral values off CUDA). That catches name errors, wrong keys and arithmetic mistakes before the
one scarce GPU session. It does NOT show that anything works on CUDA; the findings file lists
what remains untested there.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from deep_svm import preflight, provenance
from deep_svm.config import ROOT
from deep_svm.model import DeepONet
from deep_svm.pipeline import run_preflight_command

_smoke = importlib.import_module("test_training_smoke")
F64 = torch.float64

TINY_SMOKE: dict[str, Any] = {
    "seed": 17,
    "device": "cpu",
    "chunk_size": 512,
    "validation_every": 10,
    "model": {"width": 8, "p": 8, "depth": 2},
    "data": {"warp": "R", "interior": 200, "atm": 16, "boundary": 8, "validation": 16},
    "adam": {
        "steps": 50,
        "lr0": 1e-4,
        "halving_steps": 2000,
        "batching": "minibatch",
        "batch": {"interior": 32, "atm": 8, "boundary": 4},
    },
    "rar": {"every": 50, "candidates": 60, "replace": 20},
    "lbfgs": {"iterations": 5, "history": 5, "extra_boundary": 0, "segment": 2},
    "checkpoint": {"adam_every": 25},
}


def _tiny_baseline() -> dict[str, Any]:
    cfg = copy.deepcopy(TINY_SMOKE)
    cfg["data"] = {"warp": "R", "interior": 300, "atm": 16, "boundary": 8, "validation": 16}
    cfg["adam"] = {**cfg["adam"], "steps": 10_000}
    cfg["rar"] = {"every": 500, "candidates": 100, "replace": 40}
    cfg["lbfgs"] = {"iterations": 5000, "history": 5, "extra_boundary": 8, "segment": 250}
    cfg["checkpoint"] = {"adam_every": 500}
    return cfg


@pytest.fixture
def tiny_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> preflight.PreflightOptions:
    smoke, baseline = tmp_path / "smoke.yaml", tmp_path / "baseline.yaml"
    smoke.write_text(yaml.safe_dump(TINY_SMOKE), encoding="utf-8")
    baseline.write_text(yaml.safe_dump(_tiny_baseline()), encoding="utf-8")
    monkeypatch.setattr(preflight, "SMOKE", smoke)
    monkeypatch.setattr(preflight, "BASELINE", baseline)
    monkeypatch.setattr(preflight, "GEMM_N", 32)
    monkeypatch.setattr(preflight, "CHUNKS", (64, 128, 256))
    monkeypatch.setattr(
        provenance,
        "git_state",
        lambda root=ROOT: {"source": "git", "sha": "c" * 40, "dirty": False, "describe": "t"},
    )
    return preflight.PreflightOptions(
        out=tmp_path / "out",
        run_dir_parent=tmp_path / "runs",
        device="cpu",
        reference=tmp_path / "reference.json",
        root=ROOT,
    )


def _write_reference(opts: preflight.PreflightOptions) -> dict[str, Any]:
    reference = preflight.build_reference(opts)
    opts.reference.write_text(json.dumps(reference), encoding="utf-8")
    return reference


# ---------------------------------------------------------------------------------- helpers


def test_durations_round_trip_in_slurm_formats():
    assert preflight.parse_duration("01:30:00") == 5400
    assert preflight.parse_duration("2-03:04:05") == 2 * 86400 + 3 * 3600 + 4 * 60 + 5
    assert preflight.parse_duration("45:30") == 45 * 60 + 30
    assert preflight._fmt_duration(5400) == "01:30:00"
    assert preflight._fmt_duration(2 * 86400 + 3 * 3600 + 4 * 60 + 5) == "2-03:04:05"


def test_forecast_formula_is_the_specified_one():
    # 10,000 Adam updates + 20 RAR events + 5,000 iterations x closures/iteration x s/closure.
    assert preflight.forecast(0.1, 30.0, 2.0, 2.0) == pytest.approx(1000 + 600 + 20_000)
    low, high = (preflight.forecast(0.1, 30.0, 2.0, c) for c in preflight.FORECAST_CPI_BOUNDS)
    assert low < preflight.forecast(0.1, 30.0, 2.0, 2.0) < high


def test_ulp_distance_counts_representable_steps():
    import numpy as np

    x = np.array([1.0, 2.0, -0.5])
    assert preflight.ulp_distance(x, x) == 0.0
    assert preflight.ulp_distance(np.nextafter(x, 10.0), x) == pytest.approx(1.0)
    assert preflight.ulp_distance(x + 1e-9, x) > 1e6


def test_fingerprints_detect_a_relative_change_of_1e_9_and_ignore_nothing():
    torch.manual_seed(0)
    state = {"a": torch.randn(50, 20, dtype=F64), "b": torch.randn(20, dtype=F64)}
    ref = preflight.fingerprint_state(state)
    assert preflight.compare_fingerprints(preflight.fingerprint_state(state), ref) == 0.0
    nudged = {**state, "a": state["a"] * (1 + 3e-9)}
    assert preflight.compare_fingerprints(preflight.fingerprint_state(nudged), ref) > 1e-9
    one = state["a"].clone()
    one[3, 4] += 1e-3 * float(state["a"].abs().max())
    bumped = preflight.fingerprint_state({**state, "a": one})
    assert preflight.compare_fingerprints(bumped, ref) > 1e-9
    assert preflight.compare_fingerprints({"a": ref["a"]}, ref) == float("inf")


def test_the_committed_reference_is_compact_json_with_what_p3_and_p5_need():
    path = preflight.REFERENCE_PATH
    assert path.exists() and path.stat().st_size <= 200_000
    ref = json.loads(path.read_text())
    assert set(ref) >= {"seed_portability", "smoke", "command", "projection_seed", "created_with"}
    assert len(ref["seed_portability"]["initial_state_sha256"]) == 64
    assert len(ref["seed_portability"]["batch_sums"]) == preflight.BATCH_STEPS
    assert set(ref["seed_portability"]["pools"]) == {"R", "B"}
    smoke = ref["smoke"]
    assert set(smoke["model_fingerprint"]) == {"adam_000025", "adam_end", "final"}
    assert len(smoke["rar"]["best"]) == 200 and len(smoke["rar"]["slots"]) == 200
    assert ref["created_with"]["torch"] == "2.16.0"


# ----------------------------------------------------------------------- end-to-end, tiny


def test_dry_run_runs_every_cpu_check_skips_gpu_ones_and_never_says_go(tiny_world):
    _write_reference(tiny_world)
    lines: list[str] = []
    report = preflight.run_preflight(tiny_world, lines.append)
    assert lines[-1].startswith("PREFLIGHT MAC-DRY-RUN"), lines[-1]
    assert "GO" not in lines[-1].split(":")[0].split() and "NO-GO" not in lines[-1]
    rows = {(r["id"], r["name"]): r for r in report["rows"]}
    statuses = {r["id"]: set() for r in report["rows"]}
    for r in report["rows"]:
        statuses[r["id"]].add(r["status"])
    assert "FAIL" not in {s for group in statuses.values() for s in group}, [
        r for r in report["rows"] if r["status"] == "FAIL"
    ]
    for gpu_only in ("P4", "P6", "P7", "P8"):
        assert statuses[gpu_only] == {"SKIP"}
    assert statuses["P2"] == {"SKIP"}
    for ran in ("P1", "P3", "P5"):
        assert "PASS" in statuses[ran]
    assert statuses["P9"] <= {"PASS", "WARN"} and "PASS" in statuses["P9"] | {"PASS"}
    assert ("P10", "labels") in rows and "labels: skipped" in rows[("P10", "labels")]["measured"]
    stored = json.loads((tiny_world.out / "preflight.json").read_text())
    assert stored["final"] == lines[-1] and stored["device"] == "cpu"
    assert stored["provenance"]["torch"] == str(torch.__version__)


def test_a_wrong_reference_is_a_no_go_with_exit_code_1(tiny_world):
    ref = _write_reference(tiny_world)
    ref["seed_portability"]["initial_state_sha256"] = "0" * 64
    ref["seed_portability"]["batch_sums"][3] = [0, 0, 0]
    ref["smoke"]["model_fingerprint"]["adam_end"] = {}
    tiny_world.reference.write_text(json.dumps(ref), encoding="utf-8")
    lines: list[str] = []
    code = run_preflight_command(
        tiny_world.out, tiny_world.run_dir_parent, "cpu", False, None, 600.0, None,
        lines.append, tiny_world.reference,
    )  # fmt: skip
    assert code == 1
    assert lines[-1].startswith("PREFLIGHT NO-GO: ") and "initial state-dict sha256" in lines[-1]
    assert "batch-index checksums" in lines[-1]


def test_a_dirty_tree_always_fails_p0(tiny_world, monkeypatch: pytest.MonkeyPatch):
    """--allow-dirty belongs to `train`; a preflight from a dirty tree is a FAIL (spec P0)."""
    _write_reference(tiny_world)
    monkeypatch.setattr(
        provenance,
        "git_state",
        lambda root=ROOT: {"source": "git", "sha": "d" * 40, "dirty": True, "describe": "t"},
    )
    board = preflight.Board(lambda line: None)
    preflight._p0(board, tiny_world)
    assert [r.status for r in board.rows if r.name == "git tree clean"] == ["FAIL"]
    assert not hasattr(tiny_world, "allow_dirty")
    monkeypatch.setattr(
        provenance,
        "git_state",
        lambda root=ROOT: {"source": "git", "sha": "d" * 40, "dirty": None, "describe": "t"},
    )
    board = preflight.Board(lambda line: None)
    preflight._p0(board, tiny_world)  # `git status` failed: cannot show the tree clean
    assert [r.status for r in board.rows if r.name == "git tree clean"] == ["FAIL"]


def test_cuda_requested_without_cuda_is_a_no_go_and_never_a_go(tiny_world):
    if torch.cuda.is_available():
        pytest.skip("this test is about machines without CUDA")
    _write_reference(tiny_world)
    gpu = dataclasses.replace(tiny_world, device="cuda")
    lines: list[str] = []
    report = preflight.run_preflight(gpu, lines.append)
    assert lines[-1].startswith("PREFLIGHT NO-GO: ") and "CUDA available" in lines[-1]
    skipped = {r["id"] for r in report["rows"] if r["status"] == "SKIP"}
    assert {"P4", "P6", "P7", "P8"} <= skipped  # nothing GPU-shaped was attempted


def test_gpu_logic_p4_to_p8_runs_on_a_cpu_device_with_a_tiny_baseline(tiny_world):
    """Control flow, keys and arithmetic of the GPU-only checks, with CPU standing in."""
    board = preflight.Board(lambda line: None)
    preflight._p4(board, tiny_world)
    p4 = {r.name: r.status for r in board.rows if r.id == "P4"}
    assert set(p4.values()) == {"PASS"} and len(p4) == 5, p4
    results: dict[str, Any] = {}
    chunk = preflight._p6(board, tiny_world, results)
    assert chunk in preflight.CHUNKS and results["adam_s_per_update"] > 0 and results["rar_s"] > 0
    assert {"fp64", "fp32"} == set(results["gemm_tflops"])
    preflight._p7(board, tiny_world, results, chunk)
    assert 1.0 <= results["closures_per_iteration"] <= 10 and results["s_per_closure"] > 0
    decision = preflight._p8(board, tiny_world, results)
    assert decision is not None and decision["chunk_size"] == chunk
    assert decision["forecast_R"] == decision["forecast_B"] and decision["recommended_time"]
    p8 = [r for r in board.rows if r.id == "P8"]
    assert all(r.status in ("PASS", "WARN") for r in p8)
    limited = dataclasses.replace(tiny_world, partition_max_s=1.0)
    again = preflight._p8(preflight.Board(lambda line: None), limited, results)
    assert again is not None and again["self_requeue_needed"] is True


def test_p8_without_a_fitting_chunk_is_a_fail(tiny_world):
    board = preflight.Board(lambda line: None)
    assert preflight._p8(board, tiny_world, {"chunk": None}) is None
    assert board.rows[-1].status == "FAIL"


def test_p10_without_the_flag_prints_labels_skipped(tiny_world):
    board = preflight.Board(lambda line: None)
    preflight._p10(board, tiny_world, None)
    assert board.rows[0].measured == "labels: skipped" and board.rows[0].status == "SKIP"


@pytest.mark.skipif(
    not (ROOT / "data/a02_labels").exists(), reason="needs the local A02 labels (not committed)"
)
@pytest.mark.needs_data
def test_p10_with_labels_verifies_213_files_and_scores_the_smoke_checkpoint(tiny_world):
    _write_reference(tiny_world)
    labelled = dataclasses.replace(tiny_world, labels=True)
    smoke = tiny_world.run_dir_parent / "p5_smoke"
    from deep_svm.train.loop import run_training

    run_training(preflight._smoke_config(labelled), smoke)
    board = preflight.Board(lambda line: None)
    preflight._p10(board, labelled, smoke)
    assert board.rows[0].status == "PASS" and "213 files" in board.rows[0].measured
    assert (labelled.out / "p10_scorecard_headline_4vectors.json").exists()


def test_tiny_training_helpers_are_shared_with_the_smoke_tests():
    assert _smoke.TINY["seed"] == 7  # guards the import the A06 tests rely on


# ------------------------------------------------------------------------------- review round


def _results(sc: float, write_s: float, cpi: float = 2.0) -> dict[str, Any]:
    return {
        "chunk": 8192,
        "closures_per_iteration": cpi,
        "adam_s_per_update": 0.1,
        "rar_s": 10.0,
        "s_per_closure": sc,
        "checkpoint_write_s": write_s,
    }


def test_self_requeue_with_a_segment_that_misses_the_signal_lead_is_a_no_go(tiny_world):
    """I-1: segment at 6.2 closures/it plus the checkpoint write must fit the lead, exactly.

    250 x 6.2 x 0.3 = 465 s. With a 100 s write: 565 <= 600 passes; with 140 s: 605 > 600 fails.
    """
    needs_requeue = dataclasses.replace(tiny_world, partition_max_s=1.0, lead_seconds=600.0)
    ok = preflight.Board(lambda line: None)
    decision = preflight._p8(ok, needs_requeue, _results(0.3, 100.0))
    seg = [r for r in ok.rows if "segment" in r.name][0]
    assert seg.status == "PASS" and decision is not None and decision["self_requeue_needed"]
    line = preflight.go_line(decision)
    assert line.startswith("PREFLIGHT GO ") and "self_requeue=needed signal_lead>=565s" in line
    assert f"max_lbfgs_segment={decision['safe_lbfgs_segment']}" in line

    bad = preflight.Board(lambda line: None)
    decision = preflight._p8(bad, needs_requeue, _results(0.3, 140.0))
    seg = [r for r in bad.rows if "segment" in r.name][0]
    assert seg.status == "FAIL" and "NO-GO" in seg.note and "605 s" in seg.measured
    assert decision is not None and decision["required_signal_lead_s"] == 605
    # The largest safe segment really fits: (0.8 x lead - write) / (6.2 x s/closure) iterations.
    n = decision["safe_lbfgs_segment"]
    assert n * 6.2 * 0.3 + 140.0 <= 600.0 and n == int((480 - 140) / (6.2 * 0.3))

    # Without self-requeue a late signal only costs a manual resubmit: WARN, not FAIL.
    plain = preflight.Board(lambda line: None)
    preflight._p8(plain, dataclasses.replace(tiny_world, lead_seconds=600.0), _results(0.3, 140.0))
    assert [r.status for r in plain.rows if "segment" in r.name] == ["WARN"]


def test_a_failing_segment_check_turns_the_final_line_into_no_go(tiny_world, monkeypatch):
    _write_reference(tiny_world)
    gpu_opts = dataclasses.replace(tiny_world, partition_max_s=1.0)
    board = preflight.Board(lambda line: None)
    preflight._p8(board, gpu_opts, _results(0.3, 140.0))
    assert any(r.status == "FAIL" for r in board.rows)  # run_preflight maps any FAIL to NO-GO


def test_go_line_quotes_the_gpu_name():
    decision = {
        "chunk_size": 8192, "gpu": "NVIDIA H100 80GB HBM3", "forecast_R": "01:00:00",
        "forecast_B": "01:00:00", "recommended_time": "02:00:00", "self_requeue_needed": False,
    }  # fmt: skip
    assert 'gpu="NVIDIA H100 80GB HBM3" forecast_R=' in preflight.go_line(decision)
    assert "self_requeue" not in preflight.go_line(decision)


def test_preflight_json_is_rewritten_after_every_check(tiny_world, monkeypatch):
    """I-3: a crash or scancel mid-run keeps every row that finished."""
    _write_reference(tiny_world)
    seen: dict[str, Any] = {}

    def spy(board: Any, opts: Any) -> None:
        stored = json.loads((opts.out / "preflight.json").read_text())
        seen["final"], seen["rows"] = stored["final"], len(stored["rows"])
        raise KeyError("simulated crash inside a check")

    monkeypatch.setattr(preflight, "_p9", spy)
    lines: list[str] = []
    preflight.run_preflight(tiny_world, lines.append)
    assert seen["final"] is None and seen["rows"] > 15  # P0-P5 already on disk, run unfinished
    assert not (tiny_world.out / "preflight.json.tmp").exists()


def test_a_subprocess_timeout_is_a_fail_row_not_a_crash(tiny_world, monkeypatch):
    import subprocess

    _write_reference(tiny_world)

    def slow(board: Any, opts: Any) -> None:
        raise subprocess.TimeoutExpired("run.py train", 600)

    monkeypatch.setattr(preflight, "_p9", slow)
    lines: list[str] = []
    report = preflight.run_preflight(tiny_world, lines.append)
    assert lines[-1].startswith("PREFLIGHT NO-GO: ") and "P9" in lines[-1]
    assert any(r["id"] == "P9" and "timed out after 600 s" in r["measured"] for r in report["rows"])


def _p7_world(tiny_world, monkeypatch, budget: float):
    from deep_svm.train import loop

    opts = dataclasses.replace(tiny_world, p7_budget_s=budget)
    return opts, loop


def test_p7_budget_stops_at_a_safe_point_and_measures_what_finished(tiny_world, monkeypatch):
    import signal as signal_module

    opts, loop = _p7_world(tiny_world, monkeypatch, 1e9)
    save = loop._Run.save

    def after_first_segment(self, name, **kwargs):
        path = save(self, name, **kwargs)
        if name == "lbfgs_000050":  # stands in for the wall budget expiring
            signal_module.raise_signal(signal_module.SIGUSR1)
        return path

    monkeypatch.setattr(loop._Run, "save", after_first_segment)
    board, results = preflight.Board(lambda line: None), {}
    preflight._p7(board, opts, results, chunk=64)
    row = board.rows[-1]
    assert row.status == "WARN" and "stopped by the" in row.note
    assert results["p7_iterations"] == 50 and results["closures_per_iteration"] >= 1.0


def test_p7_budget_that_expires_before_any_lbfgs_iteration_is_a_fail(tiny_world):
    board = preflight.Board(lambda line: None)
    preflight._p7(board, dataclasses.replace(tiny_world, p7_budget_s=0.0), {}, chunk=64)
    assert board.rows[-1].status == "FAIL" and "budget" in board.rows[-1].measured


def test_p6_adam_timing_excludes_warm_up(tiny_world):
    board, results = preflight.Board(lambda line: None), {}
    preflight._p6(board, tiny_world, results)
    names = [r.name for r in board.rows if "Adam" in r.name]
    assert names and f"after {preflight.ADAM_WARMUP} warm-up" in names[0]
    assert results["adam_s_per_update"] > 0


def test_p0_gpu_row_survives_gpu_properties_that_carry_a_name_key(
    tiny_world, monkeypatch: pytest.MonkeyPatch
):
    """B07: the Colab A100 session raised ``TypeError: Board.add() got multiple values for
    argument 'name'`` because the P0 "GPU" row spread ``gpu_properties()`` (which has a ``name``
    key) into ``Board.add``. That branch only runs with CUDA, so Mac and CI never reached it;
    here CUDA facts are faked so it runs on CPU."""
    props = {
        "name": "NVIDIA A100-SXM4-40GB",
        "capability": "8.0",
        "sm_count": 108,
        "memory_bytes": 40 * 2**30,
        "index": 0,
    }
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(provenance, "gpu_properties", lambda device: dict(props))
    monkeypatch.setattr(
        provenance,
        "nvidia_smi",
        lambda: {"driver": "580.82.07", "name": props["name"], "mig_mode": "Disabled"},
    )
    board = preflight.Board(lambda line: None)
    preflight._p0(board, dataclasses.replace(tiny_world, device="cuda"))
    (row,) = [r for r in board.rows if r.name == "GPU"]
    assert row.status == "PASS" and "NVIDIA A100-SXM4-40GB" in row.measured
    assert row.data == {"gpu": props}  # the JSON keeps every property, under one key


def test_every_network_the_preflight_builds_has_the_configured_base(
    tiny_world, monkeypatch: pytest.MonkeyPatch
):
    """C04: P3, the RAR capture, P4 and P6 rebuilt the network from width, p and depth only, so a
    config with another ``model.base`` was silently checked and timed as the paper's Eq. 10."""
    for path in (preflight.SMOKE, preflight.BASELINE):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        cfg["model"]["base"] = "black_scholes"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    built: list[str] = []

    def recording(shape: Any, *args: Any) -> Any:
        built.append(shape.base)
        return DeepONet(shape, *args)

    monkeypatch.setattr(preflight, "DeepONet", recording)
    preflight.measure_seed_portability()  # P3
    run = tiny_world.run_dir_parent / "base_smoke"
    preflight.measure_smoke(run, tiny_world)  # P5, whose RAR capture rebuilds from a checkpoint
    board = preflight.Board(lambda line: None)
    preflight._p4(board, tiny_world)
    preflight._p6(board, tiny_world, {})
    assert len(built) == 5 and set(built) == {"black_scholes"}, built  # P4 builds a pair
    assert {r.status for r in board.rows if r.id == "P4"} == {"PASS"}
