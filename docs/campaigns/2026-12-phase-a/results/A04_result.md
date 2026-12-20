STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: Restartable Adam(minibatch)+RAR+L-BFGS smoke run resumes bit-identically; review fixes B1,I1-I7 applied; 166 tests green.

<!--
The four lines above are MACHINE-READ by the next agent. Keep them as the first
four lines of the file, one per line, in this order, with these exact key names.
Everything below is for humans.
-->

# A04 — Restartable training smoke run & Yale Bouchet HPC readiness

| | |
| --- | --- |
| **Branch** | `phase-a/A04-smoke-and-hpc` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-19, revised 2026-12-20 after review |
| **Wall clock** | not timed by the agent (budget: 3 hours) |
| **Commits** | listed in §9 |

---

## 1. What was done

Implemented the restartable trainer as a package `src/deep_svm/train/`: Adam with the continuous 1e-4·2^(−step/2000) rate on
**plan section 3 minibatches (2,048 interior / 512 ATM / 512 boundary, independent mean per loss term)**, chunked accumulation through
`pde.evaluate_loss`, RAR scoring and replacement, whole-pool frozen L-BFGS in checkpointed segments (tolerance stops disabled, 5,000
iterations for every run) with separate iteration and closure counters, atomic full-state checkpoints, a non-finite guard, validation
scorecard and A1 jump tooling; `plotting.py`; a validated `TrainConfig` and three YAMLs (smoke, baseline R, baseline B differing in one line,
seed 17, every stream derived from the run seed); `run.py` commands `train` / `eval` / `jump-check` / `checkpoint-diff`;
`scripts/slurm_train.sh`; `docs/BOUCHET_HPC.md`; 39 fast tests; and `docs/findings/smoke_run_2026-12-19.md`. The Gate A smoke run
completes, a run resumed from the mid-run checkpoint (and five other snapshots, and with 1 thread) is **bit-identical** to the uninterrupted one
with minibatching on, and a validation scorecard and figure were produced for both grids. **Revision:** review requested changes B1 (minibatch Adam),
I1–I7 and four nits; all are done (§5 table). No full training, no sealed data, no change to `model.py`, `pde.py`, `sampling.py`,
`scorecard.py`, `pyproject.toml` or `uv.lock`.

---

## 2. Definition of Done

- [x] Training loop supports chunked gradient accumulation, continuous Adam LR decay ($10^{-4}\cdot 2^{-\text{step}/2000}$), RAR candidate scoring/replacement, frozen-pool L-BFGS (with separate iteration vs closure counters), and full checkpoint save/restore (weights, optimizer, scheduler, active pool, RNG states, step counters). See findings "Root cause (design)" and the counter table; tests `test_learning_rate_schedule_*`, `test_rar_*`, `test_lbfgs_*`, `test_resume_from_every_snapshot_*`.
- [x] Gate A smoke run (2,000 interior, 128 ATM, 64 boundary; 50 Adam steps + 1 RAR refinement + 5 L-BFGS steps) completes end-to-end, generates validation scorecard + smoke plot, and proves checkpoint-resumed run matches uninterrupted run. §4.
- [x] Wall-clock time and peak memory recorded with an explicit runtime forecast for full **R** and **B** runs. §4; the forecast is labelled INFERENCE in the findings (the full-size unit costs are measured, the GPU numbers are not).
- [x] `scripts/slurm_train.sh` and `docs/BOUCHET_HPC.md` provide a clean, reproducible workflow for Yale Bouchet HPC. **Never run on Slurm or Bouchet**: `bash -n` only; every site fact is a placeholder (see §6).
- [x] `uv run python scripts/check.py` green and pasted; `--no-dev` import + `run.py --help` green; findings and `results/A04_result.md` written. **`docs/PROJECT_STATE.md` was deliberately NOT edited** (orchestrator instruction); proposed text is in §7 Handoff.

Orchestrator additions: (1) tiny-step vs full-batch for Adam and L-BFGS: done, §4. (2) nu = 0 reduced operator: done, §4. (3) A1 on smoke-trained weights: done, §4. (4) `tests/test_training_smoke.py`: 26 tests, ~8–10 s. (5) wall clock, peak memory, CPU and GPU forecast: §4. (6) Slurm script and runbook with the `nvidia-smi` driver >= 580 check first: done. (7) findings: done.

---

## 3. The gate

```text
===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.0s
PASS  ruff format     0.0s
PASS  pyrefly         0.4s
PASS  pytest         48.8s
===============================

All gates passed.
```

pytest: 166 passed, 1 deselected (the `needs_data` test, run separately and passing). pyrefly: 0 errors, 17 warnings (missing type stubs for
`yaml`/`scipy` and unnecessary-conversion notes in pre-existing files). Baseline at the cut was 128 tests; this adds 38 default tests.

Runtime-only check at the final tip (`uv sync --locked --no-dev` in a separate environment):

```text
23 modules imported OK (runtime-only env, no dev group)     # pkgutil.walk_packages over deep_svm
run.py --help (no-dev) exit=0
```

---

## 4. Measurements

Measured on macOS arm64, 10 cores (load average 6–10 for the smoke and benchmark), torch 2.16.0, float64 CPU. Full tables in the findings.

**Smoke run (pools 2,000/128/64; Adam minibatches 256/64/32; Adam losses are minibatch losses):** update 1 total 1.2846 (interior 0.5426, boundary 0.1536, ATM 0.5884);
update 50 minibatch 0.5259; L-BFGS start (whole pools, after RAR) 0.5679; final after 5 L-BFGS iterations **0.002138** (0.000870 / 0.000285 / 0.000984).
Held-out residual (uniform x, same for R and B) 0.3737 (update 10) → 0.2378 (update 50) → 0.000999 (final).
**RAR:** 1 event at update 50, 500 candidates, 200 replaced, 200 rows changed, 200 distinct slots; mean |e| 0.398 → 0.661 for the selected.
**L-BFGS:** 5 iterations (segments 2, 2, 1), **34 closure evaluations** (= torch's `func_evals`; 3 segment-head re-evaluations; the first iterations
search a lot because torch's first step is min(1, 1/‖g‖₁)), no early stop, no segment without decrease.

**Resume vs uninterrupted (minibatch mode, batch RNG exercised), final checkpoints, every leaf:** resumed from `adam_000025` (mid-run), `rar_before_000050`,
`rar_after_000050`, `adam_end`, `lbfgs_000002`, `lbfgs_000004`: all **bit-identical** (max abs 0.0, max relative 0.0 in weights, optimizer state, pools, loss history;
counters, RNG states, Sobol offset, RAR record equal); also with `OMP_NUM_THREADS=1` for `adam_000025` and `lbfgs_000002` (original 8 threads): 0.0.
Negative control (final vs `adam_end`): not identical, weights differ by 0.136, 267 mismatches. Tests assert exact counters/RNG/pools and per-leaf relative 1e-10.

**Tiny step vs full batch:** Adam step, chunk 7/3/1: 5.6e-17 in weights; vs independent closed form 2.8e-17. L-BFGS step chunk 7/1: 5.6e-17. In-loop minibatch Adam update vs
closed form from the same rows: ≤1e-14. **nu = 0:** reduced and full operator agree exactly (0.0).

**A1 unit Delta jump on smoke-trained weights** (max over 16 rows of |J−1|; seeds 0–4; all pass at ratio 0.95 of the A03 tolerance, linear in eps):

| eps | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1e-2 | 9.77e-05 | 1.65e-04 | 2.37e-04 | 5.75e-04 | 9.96e-05 |
| 1e-4 | 9.77e-07 | 1.65e-06 | 2.37e-06 | 5.75e-06 | 9.96e-07 |
| 1e-7 | 9.77e-10 | 1.65e-09 | 2.37e-09 | 5.75e-09 | 9.96e-10 |

(1e-3, 1e-5, 1e-6 rows are in the findings.)

**Scorecard of the untrained smoke model against A02 labels** (accepted reference outputs only; eligible/requested):

| Grid | u | Delta | KΓ | u MAE / max | Delta MAE / max | KΓ MAE / max |
| --- | ---: | ---: | ---: | --- | --- | --- |
| headline | 413,611 / 413,696 | 392,988 / 413,696 | 392,991 / 413,696 | 0.0194 / 0.226 | 0.0570 / 0.788 | 0.278 / 11.27 |
| dense_strike | 446,304 / 446,464 | 424,025 / 446,464 | 424,117 / 446,464 | 0.1024 / 0.226 | 0.462 / 0.788 | 1.674 / 11.84 |

Plumbing only (untrained model). Short-maturity Delta/KΓ: 0 eligible of 20,705 / 22,345 (Q-A01).

**Time and memory:** smoke train 19.0 s process wall (12.5 s internal), 0.052 s per Adam update (352 rows), peak RSS 628 MB; `eval` of one grid 13.8 / 13.6 s, peak RSS 2.0 GB.
Full plan size on CPU (20 Adam, 1 RAR, 10 L-BFGS, section-3 batching, load ≈8): **0.191 s per Adam update (3,072 rows), 0.97 s per RAR event, 11.23 s per L-BFGS closure
(208,192 rows)**, 12 closures for the first 10 iterations, 158 s total, peak RSS 945 MB.
**Forecast per full run (INFERENCE):** CPU **17.8–36.5 h** (Adam 0.5 h; L-BFGS 17–36 h at an assumed 1.1–2.3 closures per iteration; ~95 h if it averaged 6, as the smoke's first 5 iterations did);
GPU **0.5–2.0 h** (A100/H100-class) at chunk 32,768 but **3–12 h at the plan's chunk 2,048** (whole-pool L-BFGS closures are launch-bound), 3–7 h on an fp64-throttled consumer GPU. This supersedes
the first version's 59–79 h CPU forecast, which assumed full-pool Adam. Assumptions in the findings.

---

## 5. What was ruled out, and by what evidence

Full table in the findings. Review items and where each is closed:

| Item | Resolution |
| --- | --- |
| B1 minibatch Adam | `adam.batching: minibatch` (2,048/512/512 in baselines; smoke 256/64/32 < pools) and `full` (A6 reconstruction, labelled, tested). Indices from a dedicated "batch" generator seeded from the run seed, checkpointed, warp-independent: test shows R and B configs draw identical indices, tiny R/B runs record identical batch checksums. Independent mean per loss term; chunking valid within a batch. L-BFGS stays whole-pool. Benchmark and forecast redone. |
| I1 lr dropped silently | `test_adam_learning_rate_is_actually_applied_to_the_optimizer` reads `param_groups` lr from saved Adam state; verified it fails when `group["lr"] = lr` is replaced by `pass`. Plus an in-loop minibatch update vs closed form with lr(k). |
| I2 NaN-vs-finite | `diff_checkpoints` counts a one-sided NaN as a mismatch with infinite difference (tensors and scalars); test. |
| I3 non-finite guard | Loss and gradients checked every Adam update and every L-BFGS closure; `NonFiniteLossError` (ValueError, exit 2) naming phase and step, forensic `ckpt_nonfinite_*.pt` never used by resume; tests for both phases. |
| I4 seeds | Baselines seed 17; every stream derived from it (`train/seeds.py`, documented); seed fields removed from the config; test that R and B share derived seeds. |
| I5 held-out set | One uniform-x warp-independent held-out set for both; test. |
| I6 L-BFGS stopping | Tolerances 0 in code, 5,000 iterations for every run; stops still detected and recorded (`stopped_early`, `segments_without_loss_decrease`); findings claim corrected with the torch line ordering; test that segments of 1, 2, 8 are bit-identical. |
| I7 Slurm robustness | (a) `.run.lock` flock in `run_training` (tested) plus `flock` on `.slurm.lock` in the script; (b) `--open-mode=append`; (c) `--resume-latest` falls back to the newest named checkpoint, excluding forensic ones (tested); (d) `ckpt_latest.pt` written by the same fsync + `os.replace` path. |
| Nit: tolerances | `diff_checkpoints` reports per-leaf relative differences per section; tests use relative 1e-10; runbook rule rewritten. A 1-thread resume was bit-identical here; the reviewer's 3.6e-12 absolute (~1e-15 relative) was not reproduced on the smoke and is explained, not assumed. |
| Nit: L-BFGS logging | Closure log has [n_iter, total, interior, boundary, atm]; each segment records the held-out residual. |
| Nit: runbook | `ckpt_adam_end.pt` pulled; `uv run --locked` in the Slurm script. |
| Nit: first step | Documented in the loop docstring and findings: torch's first L-BFGS step is min(1, 1/‖g‖₁)·lr, not the plan's step 1. |

Rejected design options: a `dtype` knob (no float32 evidence), auto-detected device, a scheduler object (the rate is a pure function of the step counter), resetting Adam moments at RAR (the plan does not ask for it).

---

## 6. Caveats

Status is GREEN because every DoD item is met as written; these are the things that are unknown.

1. **Bouchet and Slurm are untested.** `scripts/slurm_train.sh` passed `bash -n` only (including the new `flock`, which macOS lacks); every site fact in the runbook is a `<PLACEHOLDER>`. Resolves: BOUCHET_HPC.md §2 (`nvidia-smi`, driver >= 580; if older stop and ask) and the GPU smoke.
2. **GPU forecast is inference** (profiler FLOPs, 25 % fp64 efficiency, 10 µs launches, assumed GPU classes). Resolves: time the smoke at chunk 2,048 / 8,192 / 32,768 on the real GPU; pick one chunk size for both baselines.
3. **CPU forecast's widest term is L-BFGS closures per iteration** (measured 1.1, 2.2 and 6.2 in three different 5–10-iteration windows). Resolves: time a longer L-BFGS segment.
4. **Bit-identical resume is shown on this machine on CPU** (8 threads and 1 thread). Another platform or a GPU may differ in the last bits; tests use a per-leaf relative 1e-10 for that.
5. **Q-A03 (x = 0 Greeks)** is with Kieran; no scorecard code was changed.
6. The plan's plateau check (+500 L-BFGS iterations from a copy) is not executed (now possible: no tolerance stops).

---

## 7. Observations

* `uv run` re-created the editable install once and the hidden-`.pth` problem from `docs/SETUP.md` came back; `chflags nohidden` fixed it in the isolated env.
* The scorecard names its all-positive-tau slice "headline", which collides with the grid name; on the dense-strike grid "headline" and "atm" are identical and "wings" is empty. Readability only.
* The smoke's RAR is `rar.candidates: 500, rar.replace: 200`, one event at update 50 (mirrors the plan's event at the last update).
* "Add 2,048 boundary points" for L-BFGS is implemented as `lbfgs.extra_boundary` from a derived seed (smoke 0, baselines 2,048). That reading is mine.
* torch's `LBFGS` defaults (`max_eval`, tolerances, first-step scaling) are traps for any plan that says "N iterations"; all three are handled and documented.

### Handoff: proposed `docs/PROJECT_STATE.md` text (not applied)

> **Next action:** Gate A is cleared once the orchestrator merges A04. Before the first Phase B launch run the Bouchet checks in `docs/BOUCHET_HPC.md` (§2 `nvidia-smi` driver >= 580, GPU model, then a GPU smoke at three chunk sizes); Q-A03 (scoring Delta/KΓ at x = 0) is with Kieran.
>
> | Training and compute | A04: restartable Adam (plan section 3 minibatches 2,048/512/512) + RAR + whole-pool frozen L-BFGS (5,000 iterations, tolerance stops off) (`src/deep_svm/train/`, `run.py train/eval/jump-check/checkpoint-diff`); baselines R and B differ only in the x warp, seed 17, all streams derived from the run seed. The Gate A smoke run resumes bit-identically from every snapshot kind (CPU, one machine), the A1 unit Delta jump holds on smoke-trained weights, and a validation scorecard of the untrained smoke model ran on both grids against A02 labels (plumbing only). Full plan size on CPU: 0.19 s per Adam update, 11.2 s per L-BFGS closure (forecast 18–37 h per run). GPU forecast (inference) 0.5–2 h at chunk 32,768 but 3–12 h at chunk 2,048. Slurm template and runbook are untested on Bouchet. | [Smoke run](findings/smoke_run_2026-12-19.md), [Bouchet runbook](BOUCHET_HPC.md) |
>
> Open: confirm Bouchet driver/GPU; choose one `chunk_size` for R and B; time a long L-BFGS segment; run the plan's plateau check in Phase B.

---

## 8. Questions raised

* `Q-A03` — how to score Delta and KΓ at exactly x = 0 (with Kieran; blocks nothing for Gate A).

---

## 9. Commits

```text
c4ebdef Regenerate the A04 findings for minibatch Adam and the review fixes
631984b Adam minibatches per plan section 3, derived seeds, and training-loop hardening
812ab5c Finalize the A04 result with the final gate table and drop a redundant int()
907d973 Add the A04 result: Gate A smoke run, resume equivalence and Bouchet readiness
5bbef91 Record the Gate A smoke run, resume equivalence, A1 on trained weights and the cost forecast
9d0cee1 Record elapsed time per update and tighten the tiny-step tolerances
fce5444 Raise Q-A03: pointwise Greeks at x = 0 omit the payoff kink
f535ff2 Add the Bouchet runbook and Slurm template, and document the train/eval commands
bb1dd0b Add the restartable Adam + RAR + frozen-pool L-BFGS training loop
(+ the final commit adding this list)
```

## 10. Files changed

```text
config/baseline_b.yaml                             |  37 +
 config/baseline_r.yaml                             |  37 +
 config/training_smoke.yaml                         |  34 +
 docs/ARCHITECTURE.md                               |  15 +
 docs/BOUCHET_HPC.md                                | 158 ++++
 docs/CLI.md                                        |  18 +
 docs/campaigns/2026-12-phase-a/QUESTIONS.md        |  24 +
 .../2026-12-phase-a/results/A04_result.md          | 227 ++++++
 docs/findings/smoke_run_2026-12-19.md              | 344 +++++++++
 run.py                                             |  53 +-
 scripts/slurm_train.sh                             |  55 ++
 src/deep_svm/config.py                             | 123 +++-
 src/deep_svm/pipeline.py                           |  68 +-
 src/deep_svm/plotting.py                           |  69 ++
 src/deep_svm/train/__init__.py                     |   1 +
 src/deep_svm/train/checkpoint.py                   | 157 ++++
 src/deep_svm/train/evaluate.py                     | 242 +++++++
 src/deep_svm/train/loop.py                         | 732 +++++++++++++++++++
 src/deep_svm/train/rar.py                          |  92 +++
 src/deep_svm/train/schedule.py                     |  21 +
 src/deep_svm/train/seeds.py                        |  38 +
 tests/test_training_smoke.py                       | 793 +++++++++++++++++++++
 22 files changed, 3335 insertions(+), 3 deletions(-)
(plus this result file in the final commit)
```
