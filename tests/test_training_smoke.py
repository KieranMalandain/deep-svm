"""Fast CPU tests for the A04 training loop (tiny sizes, float64).

What is pinned here, and why each is a separate test: the plan's A5 "one tiny optimizer step
against a full-batch calculation" and A4 "reduced operator at nu = 0" checks; finite gradients;
exact RAR replacement counts and the top-score selection rule; the LR schedule; L-BFGS iteration
versus closure-evaluation counters; deterministic closures; and checkpoint-resume equivalence
from EVERY snapshot the loop writes (before and after RAR, mid-Adam, mid-L-BFGS).

Resume equivalence is asserted as: identical counters, RNG state, pools and stage (exact) and
weights/optimizer/history within a per-leaf RELATIVE 1e-10. The same process on the same machine
gives bit-identical results (the smoke run reports 0.0); the allowance exists because a thread
count or BLAS build on another platform may reorder a reduction (a single-thread resume was
measured at 3.6e-12 ABSOLUTE in L-BFGS curvature history whose entries are ~1e3, i.e. ~1e-15
relative). That is a platform fact, not a restart bug (the A02 lesson). A real restart bug (a
missed RAR event, RNG or optimizer state) changes weights by O(lr), ~1e-3 relative or more.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from deep_svm.config import ROOT, AdamSettings, TrainConfig, train_config
from deep_svm.frozen import FrozenGrid
from deep_svm.model import DeepONet, DeepONetConfig
from deep_svm.pde import (
    LossParts,
    Points,
    apply_operator,
    derivatives,
    evaluate_loss,
    operator_value,
)
from deep_svm.pipeline import run_train
from deep_svm.sampling import sample_points
from deep_svm.schema import OUTPUTS
from deep_svm.scorecard import scorecard
from deep_svm.train.checkpoint import (
    diff_checkpoints,
    load_checkpoint,
    newest_checkpoint,
)
from deep_svm.train.evaluate import _kink_split, jump_rows, predict, unit_delta_jump
from deep_svm.train.loop import NonFiniteLossError, draw_batch_indices, run_training
from deep_svm.train.rar import abs_residual, refine, to_points
from deep_svm.train.schedule import adam_lr
from deep_svm.train.seeds import derive_seed, stream_rng

F64 = torch.float64
CPU = torch.device("cpu")

TINY: dict[str, Any] = {
    "seed": 7,
    "device": "cpu",
    "chunk_size": 16,
    "validation_every": 3,
    "model": {"width": 16, "p": 16, "depth": 2},
    "data": {
        "warp": "R",
        "interior": 64,
        "atm": 8,
        "boundary": 8,
        "validation": 16,
    },
    "adam": {
        "steps": 6,
        "lr0": 1e-3,
        "halving_steps": 4,
        "batching": "minibatch",
        "batch": {"interior": 24, "atm": 4, "boundary": 4},
    },
    "rar": {"every": 3, "candidates": 20, "replace": 7},
    "lbfgs": {"iterations": 4, "history": 5, "extra_boundary": 4, "segment": 2},
    "checkpoint": {"adam_every": 2},
}


def tiny(**overrides: Any) -> TrainConfig:
    payload = copy.deepcopy(TINY)
    for key, value in overrides.items():
        payload[key] = {**payload[key], **value} if isinstance(value, dict) else value
    return TrainConfig.model_validate(payload)


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[TrainConfig, Path, dict[str, Any]]:
    cfg = tiny()
    out = tmp_path_factory.mktemp("tiny_run")
    result = run_training(cfg, out)
    return cfg, out, result.summary


# ------------------------------------------------------------------------------- configuration


def test_baselines_differ_only_in_the_x_warp():
    """Plan section 3: R and B are one controlled comparison, so nothing else may differ."""
    r = yaml.safe_load((ROOT / "config/baseline_r.yaml").read_text())
    b = yaml.safe_load((ROOT / "config/baseline_b.yaml").read_text())
    assert (r["data"]["warp"], b["data"]["warp"]) == ("R", "B")
    r["data"]["warp"] = b["data"]["warp"] = "x"
    assert r == b
    assert train_config(Path("config/baseline_r.yaml")).data.warp == "R"
    assert train_config(Path("config/baseline_b.yaml")).data.warp == "B"


def test_plan_sizes_are_what_the_configs_say():
    smoke = train_config(Path("config/training_smoke.yaml"))
    assert (smoke.data.interior, smoke.data.atm, smoke.data.boundary) == (2000, 128, 64)
    assert (smoke.adam.steps, smoke.lbfgs.iterations, smoke.rar.every) == (50, 5, 50)
    assert (smoke.rar.candidates, smoke.rar.replace) == (500, 200)
    full = train_config(Path("config/baseline_r.yaml"))
    assert (full.data.interior, full.data.atm, full.data.boundary) == (200_000, 4096, 2048)
    assert (full.adam.steps, full.lbfgs.iterations, full.lbfgs.history) == (10_000, 5000, 20)
    assert (full.rar.every, full.rar.candidates, full.rar.replace) == (500, 50_000, 20_000)
    assert full.lbfgs.extra_boundary == 2048 and full.adam.halving_steps == 2000
    # Plan section 3 (v1.1): Adam minibatches 2,048 / 512 / 512, seed 17 first.
    assert full.adam.batching == "minibatch" and full.adam.batch is not None
    assert (full.adam.batch.interior, full.adam.batch.atm, full.adam.batch.boundary) == (
        2048, 512, 512,
    )  # fmt: skip
    assert full.seed == smoke.seed == 17


def test_invalid_configs_fail_at_the_boundary():
    with pytest.raises(ValueError, match="cannot exceed"):
        tiny(rar={"replace": 21})
    with pytest.raises(ValueError, match="needs adam.batch"):
        tiny(adam={"batch": None})
    with pytest.raises(ValueError, match="remove adam.batch"):
        tiny(adam={"batching": "full"})
    with pytest.raises(ValueError, match="cannot exceed the pool"):
        tiny(adam={"batch": {"interior": 65, "atm": 4, "boundary": 4}})
    with pytest.raises(ValueError, match="Extra inputs"):
        TrainConfig.model_validate({**TINY, "learning_rate": 1.0})


# ------------------------------------------------------------------------------- LR schedule


def test_learning_rate_schedule_is_continuous_and_halves_every_2000():
    s = AdamSettings(steps=10_000, lr0=1e-4, halving_steps=2000, batching="full")
    assert adam_lr(s, 0) == 1e-4
    assert adam_lr(s, 2000) == pytest.approx(5e-5, rel=1e-15)
    assert adam_lr(s, 4000) == pytest.approx(2.5e-5, rel=1e-15)
    assert adam_lr(s, 1) == pytest.approx(1e-4 * 2 ** (-1 / 2000), rel=1e-15)
    assert adam_lr(s, 1) < 1e-4
    lrs = [adam_lr(s, k) for k in range(0, 10_000, 250)]
    assert all(a > b for a, b in zip(lrs, lrs[1:], strict=False))
    stair = AdamSettings(
        steps=10_000, lr0=1e-4, halving_steps=2000, schedule="staircase", batching="full"
    )
    assert [adam_lr(stair, k) for k in (0, 1999, 2000, 3999, 4000)] == [
        1e-4, 1e-4, 5e-5, 5e-5, 2.5e-5,
    ]  # fmt: skip
    with pytest.raises(ValueError):
        adam_lr(s, -1)


def test_recorded_lr_follows_the_schedule(tiny_run):
    cfg, out, _ = tiny_run
    history = load_checkpoint(out / "ckpt_final.pt")["history"]
    assert [h["step"] for h in history] == list(range(1, cfg.adam.steps + 1))
    for h in history:
        assert h["lr"] == adam_lr(cfg.adam, h["step"] - 1)


# ------------------------------------------------------------------------------- gradients


def _tiny_model(seed: int = 7) -> DeepONet:
    torch.manual_seed(seed)
    return DeepONet(DeepONetConfig(16, 16, 2))


def _sets() -> tuple[Points, Points, Points]:
    sets = [
        sample_points(n, seed, kind)
        for n, seed, kind in ((40, 1, "R"), (8, 2, "atm"), (8, 3, "boundary"))
    ]
    return tuple(to_points(d.branch, d.trunk, CPU) for d in sets)  # type: ignore[return-value]


def test_gradients_are_finite_and_nonzero_in_every_parameter():
    model = _tiny_model()
    interior, atm, boundary = _sets()
    evaluate_loss(model, interior, atm, boundary, chunk_size=7, backward=True)
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    # Zero biases at init still get nonzero gradients through the PDE loss.
    assert all(p.grad.abs().max() > 0 for p in model.parameters() if p.grad is not None)


def test_closure_is_deterministic():
    """Same weights and frozen sets give bitwise-equal loss and gradient (plan A6)."""
    model = _tiny_model()
    interior, atm, boundary = _sets()

    def closure() -> tuple[torch.Tensor, list[torch.Tensor]]:
        model.zero_grad()
        parts = evaluate_loss(model, interior, atm, boundary, chunk_size=7, backward=True)
        return parts.total, [p.grad.clone() for p in model.parameters() if p.grad is not None]

    (a, ga), (b, gb) = closure(), closure()
    assert torch.equal(a, b) and all(torch.equal(x, y) for x, y in zip(ga, gb, strict=True))


# --------------------------------------------------------------- tiny step vs full batch (A5)


def _step_adam(chunk: int | None, lr: float = 1e-3) -> tuple[DeepONet, list[torch.Tensor]]:
    model = _tiny_model()
    interior, atm, boundary = _sets()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.zero_grad()
    evaluate_loss(model, interior, atm, boundary, chunk_size=chunk, backward=True)
    grads = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    opt.step()
    return model, grads


def test_one_adam_step_chunked_equals_one_full_batch_step():
    """Plan A5: compare one tiny optimizer step to a single full-batch calculation.

    Three views of the same step: chunked accumulation (chunk 7, 3 and 1), full batch, and an
    INDEPENDENT closed form. Adam's first update is lr * g / (|g| + eps) for every weight
    (m_hat = g, v_hat = g^2), so the expected weights follow from the full-batch gradient alone.
    """
    reference = _tiny_model()
    full, full_grads = _step_adam(None)
    expected = []
    for p0, g in zip(reference.parameters(), full_grads, strict=True):
        expected.append(p0.detach() - 1e-3 * g / (g.abs() + 1e-8))
    for a, b in zip(full.parameters(), expected, strict=True):
        assert torch.allclose(a, b, rtol=0, atol=1e-15)
    for chunk in (7, 3, 1):
        chunked, grads = _step_adam(chunk)
        for g, h in zip(grads, full_grads, strict=True):
            assert torch.allclose(g, h, rtol=1e-10, atol=1e-14)
        worst = max(
            float((a - b).detach().abs().max())
            for a, b in zip(chunked.parameters(), full.parameters(), strict=True)
        )
        # Summation order differs between chunkings, so the gradient (and so the step) agrees to
        # rounding, not bitwise (measured 5.6e-17). 1e-12 is 1e-9 of lr: a mis-weighted chunk
        # would move weights by ~lr.
        assert worst < 1e-12, (chunk, worst)


def _step_lbfgs(chunk: int | None) -> DeepONet:
    model = _tiny_model()
    interior, atm, boundary = _sets()
    opt = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=1, max_eval=100, history_size=5,
        line_search_fn="strong_wolfe",
    )  # fmt: skip

    def closure() -> torch.Tensor:
        model.zero_grad()
        return evaluate_loss(model, interior, atm, boundary, chunk_size=chunk, backward=True).total

    opt.step(closure)
    return model


def test_one_lbfgs_step_chunked_equals_one_full_batch_step():
    full = _step_lbfgs(None)
    start = _tiny_model()
    moved = max(
        float((a - b).detach().abs().max())
        for a, b in zip(full.parameters(), start.parameters(), strict=True)
    )
    assert moved > 1e-6  # the step actually moved the weights
    for chunk in (7, 1):
        chunked = _step_lbfgs(chunk)
        worst = max(
            float((a - b).detach().abs().max())
            for a, b in zip(chunked.parameters(), full.parameters(), strict=True)
        )
        assert worst < 1e-10, (chunk, worst, moved)  # measured 5.6e-17 against a 1.2e-2 step


# ---------------------------------------------------------------- reduced operator at nu = 0


def test_operator_at_nu_zero_reduces_to_the_first_order_form():
    """Plan A4: at nu = 0, N[u] = r u_x + kappa theta u_nu - r u (second-order terms vanish).

    Evaluated on a network whose second derivatives are NOT small, through the same
    ``operator_value`` that trains it, against the reduced form written from first derivatives only.
    nu = 0 is outside the training box; the operator is polynomial in nu so it is still defined.
    """
    model = _tiny_model()
    draw = sample_points(32, 9, "R")
    branch, trunk = (torch.as_tensor(a, dtype=F64) for a in (draw.branch, draw.trunk))
    trunk[:, 1] = 0.0
    d = derivatives(model, branch, trunk, create_graph=False)
    assert max(float(d.u_xx.abs().max()), float(d.u_nunu.abs().max())) > 1e-3
    kappa, theta, _, _, r = branch.unbind(-1)
    reduced = r * d.u_x + kappa * theta * d.u_nu - r * d.u
    full = operator_value(d, branch, trunk)
    assert torch.allclose(full, reduced, rtol=0, atol=1e-15)


def test_reduced_operator_on_analytic_functions():
    draw = sample_points(32, 10, "B")
    branch, trunk = (torch.as_tensor(a, dtype=F64) for a in (draw.branch, draw.trunk))
    trunk[:, 1] = 0.0
    kappa, theta, _, _, r = branch.unbind(-1)
    x = trunk[:, 0]
    cases = {
        "1": (lambda b, t: torch.ones_like(t[:, 0]), -r),
        "exp(x)": (lambda b, t: torch.exp(t[:, 0]), torch.zeros_like(x)),
        "nu": (lambda b, t: t[:, 1], kappa * theta),
        "x nu": (lambda b, t: t[:, 0] * t[:, 1], kappa * theta * x),
        "x^2 nu^2": (lambda b, t: t[:, 0] ** 2 * t[:, 1] ** 2, torch.zeros_like(x)),
    }
    for name, (fn, expected) in cases.items():
        got = apply_operator(fn, branch, trunk)
        assert torch.allclose(got, expected, rtol=0, atol=1e-14), name


# ------------------------------------------------------------------------------- RAR


def test_rar_replaces_exactly_the_requested_rows_with_the_best_candidates():
    cfg = tiny()
    model = _tiny_model()
    interior, _, _ = _sets()
    rng = np.random.default_rng(3)
    refined, offset, event = refine(
        model, interior, cfg.rar, warp="R", seed=1, offset=1000, rng=rng, chunk_size=16, step=3
    )
    assert len(refined) == len(interior)
    assert event["replaced"] == event["changed_rows"] == event["unique_slots"] == 7
    assert event["candidates"] == 20 and offset > 1000 == event["offset_before"]
    old = {tuple(r) for r in torch.cat([interior.branch, interior.trunk], 1).tolist()}
    new_rows = torch.cat([refined.branch, refined.trunk], 1).tolist()
    added = [r for r in new_rows if tuple(r) not in old]
    assert len(added) == 7
    draw = sample_points(20, 1, "R", offset=1000)
    cand = to_points(draw.branch, draw.trunk, CPU)
    score = abs_residual(model, cand, 16)
    best = {
        tuple(r)
        for r in torch.cat([cand.branch, cand.trunk], 1)[
            score.argsort(descending=True)[:7]
        ].tolist()
    }
    assert {tuple(r) for r in added} == best
    assert event["selected_abs_e_min"] >= float(score.sort().values[-8]) - 1e-15
    assert event["selected_abs_e_mean"] >= event["candidate_abs_e_mean"]


def test_rar_is_a_pure_function_of_state():
    cfg = tiny()
    model = _tiny_model()
    interior, _, _ = _sets()

    def go() -> Any:
        rng = np.random.default_rng(3)
        return refine(model, interior, cfg.rar, warp="R", seed=1, offset=500, rng=rng,
                      chunk_size=16, step=3)  # fmt: skip

    a, b = go(), go()
    assert torch.equal(a[0].trunk, b[0].trunk) and a[1] == b[1] and a[2] == b[2]


def test_rar_counts_in_a_full_run(tiny_run):
    cfg, _, summary = tiny_run
    events = summary["rar"]["events"]
    assert [e["step"] for e in events] == [3, 6]
    assert all(e["replaced"] == e["changed_rows"] == 7 for e in events)
    # The second event continues the first one's Sobol stream: disjoint candidates.
    assert events[1]["offset_before"] == events[0]["offset_after"]
    c = summary["counters"]
    assert (c["rar_events"], c["rar_candidates_scored"], c["rar_replaced"]) == (2, 40, 14)
    assert summary["pool_sizes"]["interior"] == cfg.data.interior  # active size never changes


# ------------------------------------------------------------------------------- L-BFGS


def test_lbfgs_iterations_and_closure_evaluations_are_counted_separately(tiny_run):
    cfg, _, summary = tiny_run
    lb = summary["lbfgs"]
    assert lb["iterations"] == lb["torch_n_iter"] == cfg.lbfgs.iterations == 4
    assert lb["segments"] == 2 and lb["stopped_early"] is None
    # Our own count of closure calls equals torch's, and exceeds iterations: every iteration
    # needs >= 1 line-search evaluation and every segment head re-evaluates once.
    assert lb["closure_evaluations"] == lb["torch_func_evals"]
    assert lb["closure_evaluations"] >= lb["iterations"] + lb["segments"]
    # Frozen pool: only the pre-declared extra boundary rows were added.
    assert lb["pool_boundary_rows"] == cfg.data.boundary + cfg.lbfgs.extra_boundary
    assert summary["pool_sizes"]["interior"] == cfg.data.interior


def test_lbfgs_runs_every_requested_iteration_in_one_segment(tmp_path: Path):
    """torch's default max_eval (max_iter * 5 // 4) caps closure calls, which a line-searching
    run can exceed, silently ending a '5000 iteration' run early. The loop raises the cap, so a
    single 12-iteration segment must complete all 12 iterations and say so."""
    cfg = tiny(lbfgs={"iterations": 12, "segment": 12})
    summary = run_training(cfg, tmp_path).summary
    assert summary["lbfgs"]["iterations"] == 12 and summary["lbfgs"]["stopped_early"] is None


# ------------------------------------------------------------------------- checkpoint / resume


def test_resume_from_every_snapshot_matches_the_uninterrupted_run(tiny_run, tmp_path: Path):
    cfg, out, _ = tiny_run
    reference = load_checkpoint(out / "ckpt_final.pt")
    snapshots = sorted(
        p for p in out.glob("ckpt_*.pt") if p.stem not in ("ckpt_final", "ckpt_latest")
    )
    names = {p.stem for p in snapshots}
    # Both sides of each refinement, mid-Adam, the Adam/L-BFGS boundary and mid-L-BFGS.
    assert {"ckpt_rar_before_000003", "ckpt_rar_after_000003", "ckpt_adam_000002"} <= names
    assert {"ckpt_rar_before_000006", "ckpt_rar_after_000006", "ckpt_adam_end"} <= names
    assert "ckpt_lbfgs_000002" in names
    for snap in snapshots:
        resumed = run_training(cfg, tmp_path / snap.stem, resume=snap)
        diff = diff_checkpoints(reference, load_checkpoint(resumed.final_checkpoint))
        assert diff["mismatches"] == [], (snap.stem, diff["mismatches"][:3])
        # Relative to each leaf's own scale: L-BFGS curvature history reaches ~1e3, weights ~1e-1.
        assert diff["max_rel"] <= 1e-10, (snap.stem, diff["max_rel_by_section"])


def test_resume_refuses_a_different_config(tiny_run, tmp_path: Path):
    cfg, out, _ = tiny_run
    other = tiny(adam={"lr0": 2e-3})
    with pytest.raises(ValueError, match="different config"):
        run_training(other, tmp_path / "x", resume=out / "ckpt_adam_000002.pt")


def test_fresh_run_refuses_a_directory_with_checkpoints(tiny_run):
    cfg, out, _ = tiny_run
    with pytest.raises(ValueError, match="already holds checkpoints"):
        run_training(cfg, out)


def test_resume_latest_starts_fresh_then_continues(tmp_path: Path):
    cfg = tiny()
    first = run_train(cfg, tmp_path, None, True)  # no checkpoint yet: a fresh start
    assert first["adam_steps"] == 6 and first["stage"] == "done"
    again = run_train(cfg, tmp_path, None, True)  # latest is the finished run: nothing to redo
    assert again["counters"] == first["counters"]
    with pytest.raises(ValueError, match="one of"):
        run_train(cfg, tmp_path, tmp_path / "ckpt_final.pt", True)


def test_checkpoints_are_written_atomically_and_load_without_pickle(tiny_run):
    _, out, _ = tiny_run
    assert not list(out.glob("*.tmp"))
    payload = load_checkpoint(out / "ckpt_latest.pt")
    assert {"model", "adam", "lbfgs", "pools", "rng", "counters", "history", "stage"} <= set(
        payload
    )
    assert set(payload["rng"]) >= {"torch_cpu", "numpy_rar", "interior_sobol_offset"}
    assert payload["lbfgs"] is not None and payload["stage"] == "done"
    (out / "bad.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(Exception):  # noqa: B017 - torch raises its own error types here
        load_checkpoint(out / "bad.pt")


def test_diff_detects_a_single_changed_weight(tiny_run):
    _, out, _ = tiny_run
    a, b = load_checkpoint(out / "ckpt_final.pt"), load_checkpoint(out / "ckpt_final.pt")
    assert diff_checkpoints(a, b)["bit_identical"]
    key = next(iter(b["model"]))
    b["model"][key] = b["model"][key].clone()
    b["model"][key].view(-1)[0] += 1e-9
    d = diff_checkpoints(a, b)
    assert not d["bit_identical"] and 0 < d["max_abs_by_section"]["model"] < 1e-8
    b["counters"]["adam_closures"] += 1
    assert any("adam_closures" in m for m in diff_checkpoints(a, b)["mismatches"])


# ---------------------------------------------------------------- A1 jump on trained weights


def test_jump_measurement_reproduces_the_a03_table_on_its_random_weights():
    """Same rows, same weights, same method as tests/test_pde.py: seed 0 of the A03 table."""
    torch.manual_seed(0)
    model = DeepONet(DeepONetConfig(width=128, p=128))
    rows = unit_delta_jump(model, *jump_rows(0))
    expected = {1e-2: 5.90e-04, 1e-3: 5.90e-05, 1e-4: 5.90e-06, 1e-5: 5.90e-07}
    for row in rows:
        if row["eps"] in expected:
            assert row["max_err"] == pytest.approx(expected[row["eps"]], rel=1e-2)
        assert row["max_ratio"] <= 1.0


def test_trained_tiny_model_keeps_the_unit_jump(tiny_run):
    from deep_svm.train.evaluate import jump_table, model_from_checkpoint

    _, out, _ = tiny_run
    model, _ = model_from_checkpoint(out / "ckpt_final.pt")
    table = jump_table(model, seeds=(0, 1))
    assert table["all_within_tolerance"]
    assert max(table["max_err"]["0"]) < 1e-2


# ----------------------------------------------------------- prediction and scorecard plumbing


def _synthetic_grid() -> FrozenGrid:
    rng = np.random.default_rng(0)
    vectors, states, strikes = 2, 2, 5
    points = np.zeros((vectors, states, strikes, 9))
    for v in range(vectors):
        kappa, theta, sigma, rho, r = 2.0, 0.1, 0.3, -0.5, 0.03 + 0.01 * v
        for s in range(states):
            nu, tau = 0.05 + 0.1 * s, 0.5 + 0.2 * s
            for k, x in enumerate((-0.2, -0.1, 0.0, 0.1, 0.2)):
                points[v, s, k] = (kappa, theta, sigma, rho, r, x, nu, tau, 1.0)
    del rng
    return FrozenGrid("suite", "validation", "headline", points, ("headline", "headline"))


def test_predictions_feed_the_scorecard_and_the_x0_rows_are_scored_at_the_midpoint():
    """Q-A03 (A06): Delta at x = 0 is the midpoint of the one-sided limits, S(0) + 1/2.

    A reference equal to the PREDICTION everywhere scores zero error at x = 0 under the new
    convention. The pre-A06 pointwise value is the left limit, half a jump below.
    """
    model = _tiny_model()
    grid = _synthetic_grid()
    queries = grid.queries()
    predicted = predict(model, queries, chunk_size=7)
    pointwise = predict(model, queries, chunk_size=7, x0_delta="pointwise")
    assert (
        predicted.height == queries.height
        and predicted.select(OUTPUTS).null_count().row(0) == (0,) * 3
    )
    assert np.isfinite(predicted.select(OUTPUTS).to_numpy()).all()
    at_x0 = (queries["x"] == 0).to_numpy()
    assert at_x0.sum() == 4
    delta, delta_pw = predicted["delta"].to_numpy(), pointwise["delta"].to_numpy()
    np.testing.assert_allclose(delta[at_x0] - delta_pw[at_x0], 0.5, atol=1e-12)
    np.testing.assert_array_equal(delta[~at_x0], delta_pw[~at_x0])
    for output in ("u", "k_gamma"):
        np.testing.assert_array_equal(predicted[output].to_numpy(), pointwise[output].to_numpy())
    status = pl.when(pl.col("tau") > 0.6).then(pl.lit("unresolved")).otherwise(pl.lit("accepted"))
    reference = predicted.with_columns(
        pl.lit("engine").alias("engine_hash"),
        pl.lit("synthetic").alias("provenance"),
        *(status.alias(f"{o}_status") for o in OUTPUTS),
        *(
            pl.when(status == "accepted").then(1e-6).otherwise(None).alias(f"{o}_floor")
            for o in OUTPUTS
        ),
        pl.when(status == "accepted").then(None).otherwise(pl.lit("gate")).alias("reason"),
    )
    card = scorecard(reference, predicted)
    headline = card.slices.filter((pl.col("slice") == "headline") & (pl.col("output") == "delta"))
    row = headline.row(0, named=True)
    assert row["requested"] == 20 and row["eligible"] == 10 and row["unresolved"] == 10
    assert row["max"] == pytest.approx(0.0, abs=1e-12)
    kink = _kink_split(queries, card.signed_errors)
    assert kink["x0_rows"] == 4
    assert kink["delta_x0"]["eligible"] == 2 and kink["delta_x0"]["max_abs"] < 1e-12
    # The same reference scored against the pre-A06 pointwise predictions charges 1/2 at x = 0.
    old = scorecard(reference, pointwise)
    old_row = old.slices.filter((pl.col("slice") == "headline") & (pl.col("output") == "delta"))
    assert old_row["max"][0] == pytest.approx(0.5, abs=1e-12)
    old_kink = _kink_split(queries, old.signed_errors)
    assert old_kink["delta_x0"]["max_abs"] == pytest.approx(0.5)
    assert old_kink["delta_other"]["max_abs"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.needs_data
def test_score_validation_end_to_end_on_the_real_labels():
    from deep_svm.config import label_config
    from deep_svm.train.evaluate import score_validation

    summary, _ = score_validation(
        _tiny_model(), label_config(), "headline", chunk_size=2048, vectors=2
    )
    assert summary["rows"] == 2 * 16 * 101
    assert {r["output"] for r in summary["slices"]} == set(OUTPUTS)


# ============================================================== review fixes (B1, I1-I7)


def test_adam_learning_rate_is_actually_applied_to_the_optimizer(tiny_run):
    """The optimizer's own param_group lr after update k equals adam_lr(k - 1).

    Dropping ``group["lr"] = lr`` leaves every other test green (the recorded history lr is
    computed separately), so this reads the lr back from the saved Adam state.
    """
    cfg, out, _ = tiny_run
    for step in (2, 4):
        payload = load_checkpoint(out / f"ckpt_adam_{step:06d}.pt")
        used = payload["adam"]["param_groups"][0]["lr"]
        assert used == adam_lr(cfg.adam, step - 1) != cfg.adam.lr0
        assert payload["lr_next"] == adam_lr(cfg.adam, step)


def test_adam_minibatch_update_matches_a_closed_form_step(tmp_path: Path):
    """One in-loop update on a minibatch equals p - lr g / (|g| + eps) with g from those rows."""
    cfg = tiny(adam={"steps": 1}, rar={"every": 1000}, lbfgs={"iterations": 0})
    result = run_training(cfg, tmp_path)
    after = load_checkpoint(result.final_checkpoint)["model"]
    # Rebuild the same start, the same batch and the same gradient independently.
    from deep_svm.train.loop import _build_model, _fresh_state

    model = _build_model(cfg, CPU)
    state = _fresh_state(cfg, CPU)
    ii, aa, bb = draw_batch_indices(state.rng_batch, cfg.adam.batch, (64, 8, 8))  # type: ignore[arg-type]
    pick = [torch.as_tensor(x) for x in (ii, aa, bb)]
    sets = [Points(p.branch[i], p.trunk[i]) for p, i in zip(
        (state.interior, state.atm, state.boundary), pick, strict=True)]  # fmt: skip
    model.zero_grad()
    evaluate_loss(model, *sets, chunk_size=cfg.chunk_size, backward=True)
    lr = adam_lr(cfg.adam, 0)
    for name, p0 in model.named_parameters():
        g = p0.grad
        assert g is not None
        expected = p0.detach() - lr * g / (g.abs() + cfg.adam.eps)
        assert torch.allclose(expected, after[name], rtol=0, atol=1e-14), name


def test_r_and_b_draw_identical_batch_indices_and_streams():
    """Plan section 3: paired seeds reuse batch indices, Sobol draws, replacement RNG, init."""
    r, b = (train_config(Path(f"config/baseline_{k}.yaml")) for k in "rb")
    sizes, pools = r.adam.batch, (r.data.interior, r.data.atm, r.data.boundary)
    assert sizes is not None and r.seed == b.seed
    rng_r, rng_b = stream_rng(r.seed, "batch"), stream_rng(b.seed, "batch")
    for _ in range(3):
        for x, y in zip(
            draw_batch_indices(rng_r, sizes, pools),
            draw_batch_indices(rng_b, sizes, pools),
            strict=True,
        ):
            assert np.array_equal(x, y) and len(set(x.tolist())) == len(x)
    assert rng_r.bit_generator.state == rng_b.bit_generator.state
    # Same underlying Sobol rows (u_x differs only through the warp), same RAR slot stream.
    for stream in ("interior", "atm", "boundary", "extra_boundary", "validation"):
        assert derive_seed(r.seed, stream) == derive_seed(b.seed, stream)
    assert (
        len(
            {
                derive_seed(17, k)
                for k in ("interior", "atm", "boundary", "extra_boundary", "validation")
            }
        )
        == 5
    )
    assert derive_seed(17, "interior") != derive_seed(29, "interior")


def test_r_and_b_runs_see_the_same_batches_and_the_same_held_out_set(tmp_path: Path):
    runs = {}
    for warp in ("R", "B"):
        cfg = tiny(data={"warp": warp}, lbfgs={"iterations": 0})
        res = run_training(cfg, tmp_path / warp)
        runs[warp] = load_checkpoint(res.final_checkpoint)
    for h_r, h_b in zip(runs["R"]["history"], runs["B"]["history"], strict=True):
        for key in ("batch_sum_interior", "batch_sum_atm", "batch_sum_boundary"):
            assert h_r[key] == h_b[key]
    assert runs["R"]["rng"]["numpy_batch"] == runs["B"]["rng"]["numpy_batch"]
    # Held-out set is uniform in x and warp-independent, so val_residual is comparable.
    from deep_svm.train.loop import _validation_points

    v_r, v_b = (_validation_points(tiny(data={"warp": w}), CPU) for w in ("R", "B"))
    assert torch.equal(v_r.trunk, v_b.trunk) and torch.equal(v_r.branch, v_b.branch)
    # The training pools themselves DO differ (the warp), the point of the comparison.
    assert not torch.equal(
        runs["R"]["pools"]["interior"]["trunk"], runs["B"]["pools"]["interior"]["trunk"]
    )


def test_full_batching_mode_runs_resumes_and_draws_no_batches(tmp_path: Path):
    cfg = tiny(adam={"batching": "full", "batch": None})
    ref = run_training(cfg, tmp_path / "ref")
    summary_state = load_checkpoint(ref.final_checkpoint)
    assert "batch_sum_interior" not in summary_state["history"][0]
    assert summary_state["rng"]["numpy_batch"] == stream_rng(cfg.seed, "batch").bit_generator.state
    resumed = run_training(cfg, tmp_path / "res", resume=tmp_path / "ref" / "ckpt_adam_000002.pt")
    diff = diff_checkpoints(summary_state, load_checkpoint(resumed.final_checkpoint))
    assert diff["mismatches"] == [] and diff["max_rel"] <= 1e-10


def test_minibatch_uses_fewer_rows_but_gives_the_same_loss_scale(tmp_path: Path):
    """A minibatch step is a different (noisier) gradient from the full-pool step, by design."""
    full = run_training(tiny(adam={"batching": "full", "batch": None}), tmp_path / "f")
    mini = run_training(tiny(), tmp_path / "m")
    f0 = load_checkpoint(full.final_checkpoint)["history"][0]["total"]
    m0 = load_checkpoint(mini.final_checkpoint)["history"][0]["total"]
    assert f0 != m0 and 0.1 < m0 / f0 < 10


def test_diff_reports_nan_against_finite_as_a_mismatch():
    a = {"model": {"w": torch.tensor([1.0, 2.0])}, "x": 1.0}
    b = {"model": {"w": torch.tensor([1.0, float("nan")])}, "x": 1.0}
    d = diff_checkpoints(a, b)
    assert not d["bit_identical"] and d["max_abs"] == float("inf")
    assert any("NaN" in m for m in d["mismatches"])
    both = diff_checkpoints(b, {"model": {"w": torch.tensor([1.0, float("nan")])}, "x": 1.0})
    assert both["bit_identical"]
    c = diff_checkpoints({"loss": 1.0, "model": {}}, {"loss": float("nan"), "model": {}})
    assert c["max_abs"] == float("inf") and c["mismatches"]


def test_nonfinite_loss_fails_loudly_with_a_forensic_checkpoint(tmp_path: Path, monkeypatch):
    import deep_svm.train.loop as loop

    real = loop.evaluate_loss
    calls = {"n": 0}

    def poisoned(*args: Any, **kwargs: Any):
        parts = real(*args, **kwargs)
        calls["n"] += 1
        if calls["n"] == 3:
            return LossParts(parts.total * float("nan"), parts.interior, parts.boundary, parts.atm)
        return parts

    monkeypatch.setattr(loop, "evaluate_loss", poisoned)
    with pytest.raises(NonFiniteLossError, match=r"adam at step 3"):
        run_training(tiny(), tmp_path)
    assert (tmp_path / "ckpt_nonfinite_adam_000003.pt").exists()
    # Forensic files are never restart points.
    assert newest_checkpoint(tmp_path) is not None
    assert "nonfinite" not in newest_checkpoint(tmp_path).name  # type: ignore[union-attr]


def _poison_from(monkeypatch, first: int, last: int | None, value: float) -> dict[str, int]:
    """Make ``evaluate_loss`` return ``total * value`` for calls first..last (1-based)."""
    import deep_svm.train.loop as loop

    real = loop.evaluate_loss
    calls = {"n": 0}

    def poisoned(*args: Any, **kwargs: Any):
        parts = real(*args, **kwargs)
        calls["n"] += 1
        if calls["n"] >= first and (last is None or calls["n"] <= last):
            return LossParts(parts.total * value, parts.interior, parts.boundary, parts.atm)
        return parts

    monkeypatch.setattr(loop, "evaluate_loss", poisoned)
    return calls


def test_a_transient_nonfinite_lbfgs_trial_point_does_not_abort(tmp_path: Path, monkeypatch):
    """A line-search TRIAL point may be inf; strong Wolfe backs off, so the run must go on."""
    # Calls 1-6 Adam, 7 the first segment head (accepted iterate), 8 a trial point.
    _poison_from(monkeypatch, 8, 8, float("nan"))
    summary = run_training(tiny(), tmp_path).summary
    assert summary["lbfgs"]["iterations"] == 4 and summary["stage"] == "done"
    log = load_checkpoint(tmp_path / "ckpt_final.pt")["lbfgs_log"]
    assert any(row[1] is None for row in log)  # the trial is logged as null, not dropped
    assert all(math.isfinite(v) for v in summary["phases"]["final"].values())


def test_a_nonfinite_trial_that_breaks_torchs_line_search_is_a_clear_error(
    tmp_path: Path, monkeypatch
):
    """Measured: a NaN at the 9th call makes torch's strong-Wolfe raise IndexError internally."""
    _poison_from(monkeypatch, 9, 9, float("nan"))
    with pytest.raises(NonFiniteLossError, match="line search failed after a non-finite trial"):
        run_training(tiny(), tmp_path)
    assert list(tmp_path.glob("ckpt_nonfinite_lbfgs_*.pt"))


def test_an_infinite_trial_that_poisons_the_iterate_fails_loudly(tmp_path: Path, monkeypatch):
    """Measured: an inf trial makes torch's interpolation return NaN parameters (accepted)."""
    _poison_from(monkeypatch, 8, 8, float("inf"))
    with pytest.raises(NonFiniteLossError, match="accepted iterate is NaN/inf"):
        run_training(tiny(), tmp_path)


def test_a_nonfinite_accepted_lbfgs_iterate_fails_loudly(tmp_path: Path, monkeypatch):
    # Every closure after the first L-BFGS head is NaN: torch can only "accept" garbage.
    _poison_from(monkeypatch, 8, None, float("nan"))
    with pytest.raises(NonFiniteLossError, match=r"lbfgs|accepted|final"):
        run_training(tiny(), tmp_path)
    assert list(tmp_path.glob("ckpt_nonfinite_*.pt"))
    assert "nonfinite" not in newest_checkpoint(tmp_path).name  # type: ignore[union-attr]


def test_a_nonfinite_head_closure_is_an_accepted_iterate_failure(tmp_path: Path, monkeypatch):
    """The first closure of a segment is at an accepted iterate and is checked immediately."""
    _poison_from(monkeypatch, 7, 7, float("inf"))
    with pytest.raises(NonFiniteLossError, match=r"lbfgs at step 0"):
        run_training(tiny(), tmp_path)


def test_lbfgs_optimizer_is_built_with_the_decided_settings():
    """I6 is a decision, not a default: tolerance stops are off for every run."""
    from deep_svm.train.loop import _lbfgs

    cfg = tiny()
    opt = _lbfgs(_tiny_model(), cfg)
    d = opt.defaults
    assert d["tolerance_grad"] == 0.0 and d["tolerance_change"] == 0.0
    assert d["history_size"] == cfg.lbfgs.history == 5
    assert d["line_search_fn"] == "strong_wolfe" and d["lr"] == 1.0
    assert d["max_iter"] == cfg.lbfgs.segment
    assert d["max_eval"] > 5 * d["max_iter"] // 4  # torch's default cap would truncate


def test_lock_on_a_filesystem_without_flock_is_a_clear_error(tmp_path: Path, monkeypatch):
    import errno
    import fcntl

    def unsupported(*args: Any, **kwargs: Any):
        raise OSError(errno.ENOSYS, "Function not implemented")

    monkeypatch.setattr(fcntl, "flock", unsupported)
    with pytest.raises(ValueError, match="flock is unavailable"):
        run_training(tiny(), tmp_path)


def test_newest_checkpoint_orders_by_name_not_by_file_time(tmp_path: Path):
    import os

    names = [
        "adam_000002", "adam_000004", "rar_before_000003", "rar_after_000003",
        "rar_before_000006", "rar_after_000006", "adam_end", "lbfgs_000002", "lbfgs_000010",
        "final",
    ]  # fmt: skip
    for name in names:
        (tmp_path / f"ckpt_{name}.pt").write_bytes(b"x")
    (tmp_path / "ckpt_nonfinite_adam_000099.pt").write_bytes(b"x")
    (tmp_path / "ckpt_junk.pt").write_bytes(b"x")
    # Times that point the WRONG way (as after a copy that reset them), the forensic file newest.
    for i, name in enumerate(names):
        os.utime(tmp_path / f"ckpt_{name}.pt", (5000 - i, 5000 - i))
    os.utime(tmp_path / "ckpt_nonfinite_adam_000099.pt", (9999, 9999))
    assert newest_checkpoint(tmp_path) == tmp_path / "ckpt_final.pt"
    expected = [
        ("final", "ckpt_lbfgs_000010.pt"), ("lbfgs_000010", "ckpt_lbfgs_000002.pt"),
        ("lbfgs_000002", "ckpt_adam_end.pt"), ("adam_end", "ckpt_rar_after_000006.pt"),
        ("rar_after_000006", "ckpt_rar_before_000006.pt"),
        ("rar_before_000006", "ckpt_adam_000004.pt"),
        ("adam_000004", "ckpt_rar_after_000003.pt"),
        ("rar_after_000003", "ckpt_rar_before_000003.pt"),
        ("rar_before_000003", "ckpt_adam_000002.pt"),
    ]  # fmt: skip
    for gone, nxt in expected:
        (tmp_path / f"ckpt_{gone}.pt").unlink()
        assert newest_checkpoint(tmp_path) == tmp_path / nxt


def test_lbfgs_segmenting_is_trajectory_exact_with_tolerances_disabled(tmp_path: Path):
    """With tolerance stops off, 8 iterations as 1x8, 2x4 or 8x1 give identical weights.

    torch checks ``n_iter == max_iter`` before the progress tests, so with nonzero tolerances the
    last iteration of a segment would skip a stop a long call takes; with them at 0 nothing differs.
    """
    finals = {}
    for seg in (8, 2, 1):
        cfg = tiny(lbfgs={"iterations": 8, "segment": seg})
        res = run_training(cfg, tmp_path / f"s{seg}")
        finals[seg] = load_checkpoint(res.final_checkpoint)["model"]
        assert res.summary["lbfgs"]["iterations"] == 8
        assert res.summary["lbfgs"]["stopped_early"] is None
    for seg in (2, 1):
        assert all(torch.equal(finals[8][k], finals[seg][k]) for k in finals[8])


def test_lbfgs_log_has_components_and_segments_record_validation(tiny_run):
    _, out, summary = tiny_run
    payload = load_checkpoint(out / "ckpt_final.pt")
    assert all(len(row) == 5 for row in payload["lbfgs_log"])
    row = payload["lbfgs_log"][-1]
    assert row[1] == pytest.approx(row[2] + row[3] + row[4], rel=1e-12)
    assert all(seg["val_residual"] > 0 for seg in payload["lbfgs_segments"])
    assert summary["lbfgs"]["segments_without_loss_decrease"] == []


def test_a_second_job_cannot_use_a_locked_run_directory(tmp_path: Path):
    import fcntl

    with (tmp_path / ".run.lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="locked by another running job"):
            run_training(tiny(), tmp_path)
    run_training(tiny(), tmp_path)  # lock released: the same directory works


def test_resume_latest_falls_back_to_the_newest_named_checkpoint(tmp_path: Path):
    import os

    cfg = tiny()
    run_training(cfg, tmp_path)
    (tmp_path / "ckpt_latest.pt").unlink()
    for path in tmp_path.glob("ckpt_*.pt"):
        os.utime(path, (1000, 1000))
    os.utime(tmp_path / "ckpt_final.pt", (2000, 2000))
    (tmp_path / "ckpt_nonfinite_adam_000001.pt").write_bytes(b"x")
    os.utime(tmp_path / "ckpt_nonfinite_adam_000001.pt", (9999, 9999))  # newest, but forensic
    assert newest_checkpoint(tmp_path) == tmp_path / "ckpt_final.pt"
    again = run_train(cfg, tmp_path, None, True)
    assert again["stage"] == "done"
    assert (tmp_path / "ckpt_latest.pt").exists()  # rewritten through the atomic path
    assert newest_checkpoint(tmp_path / "nowhere") is None
