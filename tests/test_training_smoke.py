"""Fast CPU tests for the A04 training loop (tiny sizes, float64).

What is pinned here, and why each is a separate test: the plan's A5 "one tiny optimizer step
against a full-batch calculation" and A4 "reduced operator at nu = 0" checks; finite gradients;
exact RAR replacement counts and the top-score selection rule; the LR schedule; L-BFGS iteration
versus closure-evaluation counters; deterministic closures; and checkpoint-resume equivalence
from EVERY snapshot the loop writes (before and after RAR, mid-Adam, mid-L-BFGS).

Resume equivalence is asserted as: identical counters, RNG state, pools and stage (exact) and
weights/optimizer/history within 1e-12. The same process on the same machine gives bit-identical
results (the smoke run reports max difference 0.0); the 1e-12 allowance exists because a thread
schedule or BLAS build on another platform may reorder a reduction, which is a platform fact and
not a restart bug (the A02 lesson). It is ~4 orders of magnitude below any real divergence, which
changes weights by at least the Adam step size ~1e-4 x lr.
"""

from __future__ import annotations

import copy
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
from deep_svm.pde import Points, apply_operator, derivatives, evaluate_loss, operator_value
from deep_svm.pipeline import run_train
from deep_svm.sampling import sample_points
from deep_svm.schema import OUTPUTS
from deep_svm.scorecard import scorecard
from deep_svm.train.checkpoint import diff_checkpoints, load_checkpoint
from deep_svm.train.evaluate import _kink_split, jump_rows, predict, unit_delta_jump
from deep_svm.train.loop import run_training
from deep_svm.train.rar import abs_residual, refine, to_points
from deep_svm.train.schedule import adam_lr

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
        "seed_interior": 1,
        "seed_atm": 2,
        "seed_boundary": 3,
        "seed_validation": 4,
        "seed_extra_boundary": 5,
    },
    "adam": {"steps": 6, "lr0": 1e-3, "halving_steps": 4},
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


def test_invalid_configs_fail_at_the_boundary():
    with pytest.raises(ValueError, match="cannot exceed"):
        tiny(rar={"replace": 21})
    with pytest.raises(ValueError, match="own Sobol seed"):
        tiny(data={"seed_atm": 1})
    with pytest.raises(ValueError, match="Extra inputs"):
        TrainConfig.model_validate({**TINY, "learning_rate": 1.0})


# ------------------------------------------------------------------------------- LR schedule


def test_learning_rate_schedule_is_continuous_and_halves_every_2000():
    s = AdamSettings(steps=10_000, lr0=1e-4, halving_steps=2000)
    assert adam_lr(s, 0) == 1e-4
    assert adam_lr(s, 2000) == pytest.approx(5e-5, rel=1e-15)
    assert adam_lr(s, 4000) == pytest.approx(2.5e-5, rel=1e-15)
    assert adam_lr(s, 1) == pytest.approx(1e-4 * 2 ** (-1 / 2000), rel=1e-15)
    assert adam_lr(s, 1) < 1e-4
    lrs = [adam_lr(s, k) for k in range(0, 10_000, 250)]
    assert all(a > b for a, b in zip(lrs, lrs[1:], strict=False))
    stair = AdamSettings(steps=10_000, lr0=1e-4, halving_steps=2000, schedule="staircase")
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
        assert diff["max_abs"] <= 1e-12, (snap.stem, diff["max_abs_by_section"])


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


def test_predictions_feed_the_scorecard_and_expose_the_x0_kink():
    model = _tiny_model()
    grid = _synthetic_grid()
    queries = grid.queries()
    predicted = predict(model, queries, chunk_size=7)
    assert (
        predicted.height == queries.height
        and predicted.select(OUTPUTS).null_count().row(0) == (0,) * 3
    )
    assert np.isfinite(predicted.select(OUTPUTS).to_numpy()).all()
    # A reference equal to the prediction except at x = 0 Greeks, where it differs by 0.5.
    status = pl.when(pl.col("tau") > 0.6).then(pl.lit("unresolved")).otherwise(pl.lit("accepted"))
    reference = predicted.with_columns(
        pl.when(pl.col("x") == 0)
        .then(pl.col("delta") + 0.5)
        .otherwise(pl.col("delta"))
        .alias("delta"),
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
    assert row["max"] == pytest.approx(0.5, abs=1e-12)
    kink = _kink_split(queries, card.signed_errors)
    assert kink["x0_rows"] == 4
    assert kink["delta_x0"]["eligible"] == 2 and kink["delta_x0"]["max_abs"] == pytest.approx(0.5)
    assert kink["delta_other"]["max_abs"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.needs_data
def test_score_validation_end_to_end_on_the_real_labels():
    from deep_svm.config import label_config
    from deep_svm.train.evaluate import score_validation

    summary, _ = score_validation(
        _tiny_model(), label_config(), "headline", chunk_size=2048, vectors=2
    )
    assert summary["rows"] == 2 * 16 * 101
    assert {r["output"] for r in summary["slices"]} == set(OUTPUTS)
