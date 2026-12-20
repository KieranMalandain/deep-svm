"""CI as a Linux x86 proxy for Bouchet's CPU: the preflight's P3 and P5 against the Mac reference.

The committed reference (``A06_preflight_reference.json``) was produced on macOS arm64. These
tests run the same measurements on whatever machine runs the suite and apply the PREFLIGHT's own
thresholds (P3: initial weights sha exact, pool branch/nu/tau exact, warped x within 4 ulp,
batch checksums exact; P5: step-1 losses rel 1e-12, Adam-stage models rel 1e-9, final model and
losses rel 1e-6, RAR selection hash identical). Every measured difference is printed even when
the test passes, so the CI log is the record of Linux-vs-Mac behaviour. Nothing is loosened here:
if a threshold fails on Linux the failure is the finding.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pytest

from deep_svm import preflight
from deep_svm.config import ROOT


@pytest.fixture(scope="module")
def reference() -> dict:
    return json.loads(preflight.REFERENCE_PATH.read_text(encoding="utf-8"))


def _where() -> str:
    return f"{sys.platform}/{platform.machine()}"


def test_p3_seed_portability_against_the_committed_reference(
    reference: dict, capsys: pytest.CaptureFixture[str]
):
    expected = reference["seed_portability"]
    got = preflight.measure_seed_portability()
    report = {
        "init_sha_equal": got["initial_state_sha256"] == expected["initial_state_sha256"],
        "batch_sums_equal": got["batch_sums"] == expected["batch_sums"],
    }
    exact_bad, worst_ulp, x_hash_differs = [], 0.0, []
    for warp, pools in got["pools"].items():
        for name, rec in pools.items():
            want = expected["pools"][warp][name]
            for column in ("branch_sha256", "nu_sha256", "tau_sha256"):
                if rec[column] != want[column]:
                    exact_bad.append(f"{warp}/{name}/{column}")
            ulp = preflight.ulp_distance(np.array(rec["x_head"]), np.array(want["x_head"]))
            worst_ulp = max(worst_ulp, ulp)
            if rec["x_sha256"] != want["x_sha256"]:
                x_hash_differs.append(f"{warp}/{name}")
    report |= {
        "branch_nu_tau_exact": not exact_bad,
        "exact_mismatches": exact_bad,
        "x_head_max_ulp": worst_ulp,
        "x_whole_column_hash_differs_in": x_hash_differs,
    }
    with capsys.disabled():
        print(f"\n[p3-portability] {_where()} {json.dumps(report, sort_keys=True)}")
    assert report["init_sha_equal"], "initial state-dict sha256 differs from the Mac reference"
    assert not exact_bad, exact_bad
    assert worst_ulp <= preflight.ULP_LIMIT, worst_ulp
    assert report["batch_sums_equal"]


def test_p5_cpu_smoke_against_the_committed_reference(
    reference: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    opts = preflight.PreflightOptions(
        out=tmp_path / "out", run_dir_parent=tmp_path / "runs", device="cpu", root=ROOT
    )
    got = preflight.measure_smoke(tmp_path / "smoke", opts)
    want = reference["smoke"]
    rel = preflight._rel
    step1 = max(rel(got["step1_losses"][k], want["step1_losses"][k]) for k in want["step1_losses"])
    models = {
        name: preflight.compare_fingerprints(
            got["model_fingerprint"][name], want["model_fingerprint"][name]
        )
        for name in ("adam_000025", "adam_end", "final")
    }
    losses = max(
        rel(got["final_losses"][k], want["final_losses"][k])
        for k in ("total", "interior", "boundary", "atm", "val_residual")
    )
    rar_same = (
        got["rar"]["best_sha256"] == want["rar"]["best_sha256"]
        and got["rar"]["slots_sha256"] == want["rar"]["slots_sha256"]
    )
    swapped = 0
    if not rar_same:
        mine = set(zip(got["rar"]["slots"], got["rar"]["best"], strict=True))
        theirs = set(zip(want["rar"]["slots"], want["rar"]["best"], strict=True))
        swapped = len(mine - theirs)
    report = {
        "step1_loss_rel": step1,
        "model_rel": models,
        "final_loss_rel": losses,
        "rar_hash_identical": rar_same,
        "rar_pairs_swapped": swapped,
        "lbfgs_t": got["lbfgs_internals"]["t"],
        "lbfgs_t_reference": want["lbfgs_internals"]["t"],
        "lbfgs_func_evals": got["lbfgs_internals"]["func_evals"],
        "counters_equal": got["counters"] == want["counters"],
    }
    with capsys.disabled():
        print(f"\n[p5-portability] {_where()} {json.dumps(report, sort_keys=True)}")
    assert step1 <= 1e-12, step1
    assert models["adam_000025"] <= 1e-9 and models["adam_end"] <= 1e-9, models
    assert models["final"] <= 1e-6 and losses <= 1e-6, (models["final"], losses)
    assert rar_same, f"{swapped} (slot, candidate) pairs differ"
