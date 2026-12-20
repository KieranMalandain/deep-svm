STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: Restartable Adam+RAR+L-BFGS smoke run resumes bit-identically; Bouchet runbook and forecast done; 153 tests green.

<!--
The four lines above are MACHINE-READ by the next agent. Keep them as the first
four lines of the file, one per line, in this order, with these exact key names.
Everything below is for humans.
-->

# A04 — Restartable training smoke run & Yale Bouchet HPC readiness

| | |
| --- | --- |
| **Branch** | `phase-a/A04-smoke-and-hpc` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-19 |
| **Wall clock** | not timed by the agent (budget: 3 hours) |
| **Commits** | 7 including the final one, listed below |

---

## 1. What was done

Implemented the restartable trainer as a package `src/deep_svm/train/` (Adam with the continuous
1e-4·2^(−step/2000) rate, chunked gradient accumulation through the existing `pde.evaluate_loss`, RAR scoring and
replacement, frozen-pool L-BFGS in checkpointed segments with separate iteration and closure counters,
atomic full-state checkpoints, validation scorecard and A1 jump tooling), `plotting.py`, a validated `TrainConfig`
and three YAMLs (smoke, baseline R, baseline B differing in one line), `run.py` commands `train` / `eval` /
`jump-check` / `checkpoint-diff`, `scripts/slurm_train.sh`, `docs/BOUCHET_HPC.md`, 26 fast tests, and the findings
`docs/findings/smoke_run_2026-12-19.md`. The Gate A smoke run completes, a run resumed from the mid-run checkpoint (and from
five other snapshots) is **bit-identical** to the uninterrupted run, and a validation scorecard and figure were
produced for both grids. No full training, no sealed data, no change to `model.py`, `pde.py`, `sampling.py`,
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
PASS  ruff format     0.1s
PASS  pyrefly         0.4s
PASS  pytest         48.6s
===============================

All gates passed.
```

pytest: 153 passed, 1 deselected (the `needs_data` test, which was run separately and passes). pyrefly: 0 errors, 17 warnings after the last fix
(missing type stubs for `yaml`/`scipy`, unnecessary-conversion notes in pre-existing files; the 2 in new files are `yaml` stubs in `config.py` and the new test).
Baseline at the cut was 128 tests; this adds 25 default tests. pytest wall time varies with machine load
(machine load average was 56–134 during this task).

Runtime-only check at the same tip (`uv sync --locked --no-dev` in a separate environment):

```text
22 modules imported OK (runtime-only env, no dev group)     # pkgutil.walk_packages over deep_svm
run.py --help (no-dev) exit=0
```

Modules imported: adi, audit, batch, config, frozen, labeling, labels, model, pde, pipeline, plotting, reference,
sampling, schema, scorecard, train, train.checkpoint, train.evaluate, train.loop, train.rar, train.schedule, transforms.

---

## 4. Measurements

Measured on macOS arm64, 10 cores (load average 56–134, shared with other agents), torch 2.16.0, float64 CPU.

**Smoke run losses** (total / interior / boundary / ATM): initial 1.0644 / 0.4680 / 0.1447 / 0.4517; after 50 Adam updates 0.4362 /
0.1831 / 0.0596 / 0.1936; after RAR 0.4516 (start of L-BFGS); final after 5 L-BFGS iterations **0.002376** / 0.001015 / 0.000210 / 0.001152.
Held-out interior residual 0.3112 (update 10) → 0.1828 (update 50) → 0.001064 (final).

**RAR:** 1 event at update 50, 500 candidates scored, 200 replaced, 200 rows changed, 200 distinct slots; mean |residual| of
selected 0.603 vs 0.353 over all candidates.

**L-BFGS:** 5 iterations (segments 2, 2, 1), **9 closure evaluations** (= torch's `func_evals`; includes 3 segment-head re-evaluations), no early stop.

**Resume vs uninterrupted (bit-identical)**, final checkpoints, 701 leaves, from each snapshot:

| Resumed from | Max \|diff\| weights / optimizer / pools / loss history | Counters, RNG, Sobol offset, RAR record |
| --- | ---: | --- |
| `adam_000025` (mid-run) | 0.0 | equal |
| `rar_before_000050`, `rar_after_000050`, `adam_end` | 0.0 | equal |
| `lbfgs_000002`, `lbfgs_000004` | 0.0 | equal |
| negative control: final vs `adam_end` | 0.0696 (weights) | 112 mismatches reported |

Tolerance used in tests: exact for counters/RNG/pools/stage, 1e-12 for weights/optimizer/history (platform
reduction order); measured 0.0. Bit-identity is shown for this machine only.

**Tiny step vs full batch:** Adam step, chunk 7/3/1 vs full: 5.6e-17 in weights (gradients 3e-16 relative); full batch vs independent closed form 2.8e-17.
L-BFGS step chunk 7/1 vs full: 5.6e-17 (step size 1.2e-2).
**nu = 0:** reduced and full operator agree exactly (0.0) on tiny-random and smoke-trained networks with |u_xx| up to 6.87.

**A1 unit Delta jump on smoke-trained weights** (max over 16 rows of |J−1|; seeds 0–4):

| eps | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1e-2 | 2.89e-04 | 4.15e-04 | 4.86e-04 | 1.93e-04 | 2.21e-04 |
| 1e-4 | 2.89e-06 | 4.15e-06 | 4.86e-06 | 1.93e-06 | 2.21e-06 |
| 1e-7 | 2.89e-09 | 4.15e-09 | 4.86e-09 | 1.93e-09 | 2.21e-09 |

(1e-3, 1e-5, 1e-6 rows are in the findings.) All within the A03 mean-value tolerance (ratio 0.94–0.95); linear in eps.

**Scorecard of the untrained smoke model against A02 labels** (accepted reference outputs only; eligible/requested):

| Grid | u | Delta | KΓ | u MAE / max | Delta MAE / max | KΓ MAE / max |
| --- | ---: | ---: | ---: | --- | --- | --- |
| headline | 413,611 / 413,696 | 392,988 / 413,696 | 392,991 / 413,696 | 0.0188 / 0.226 | 0.0590 / 0.788 | 0.293 / 11.27 |
| dense_strike | 446,304 / 446,464 | 424,025 / 446,464 | 424,117 / 446,464 | 0.0961 / 0.226 | 0.462 / 0.788 | 1.676 / 11.84 |

These prove plumbing, not accuracy (the model is untrained). Short-maturity Delta/KΓ: 0 eligible of 20,705 (headline) and 22,345 (dense_strike), as Q-A01 requires.

**Time and memory:** smoke train 24.1 s process wall (17.1 s internal), 0.281 s per Adam update, peak RSS 628 MB; `eval` of one grid 13.6 / 14.7 s, peak RSS 2.0 GB.
Full plan size on CPU (20 Adam, 1 RAR, 10 L-BFGS, measured under load 84–118): **13.34 s per Adam update, 1.06 s per RAR event (50,000 candidates), 12.97 s per L-BFGS closure**,
23 closures for the first 10 iterations, 590 s total, peak RSS 963 MB.
**Forecast per full run (INFERENCE):** CPU 59–79 h under the measured load (>= ~21–28 h if the machine were idle and scaling perfect); GPU 0.8–2.8 h (A100/H100-class)
at chunk 32,768 but **8–22 h at the plan's chunk 2,048 (launch-bound)**; 8–12 h on an fp64-throttled consumer GPU. Assumptions in the findings.

---

## 5. What was ruled out, and by what evidence

Full table in `docs/findings/smoke_run_2026-12-19.md`. In brief: resume drift from un-checkpointed state (six snapshots, bit-identical); L-BFGS
segmenting changing the trajectory (segments of 1, 2, 4, 8 give identical weights); torch's default `max_eval` truncating a long L-BFGS run
(cap raised, tested); chunking changing a step (5.6e-17); the reduced operator hiding an error (0.0 difference); Eq. 10's unit jump depending on
training (holds on non-random weights); a GPU run at chunk 2,048 being compute-bound (counted ~1,700 aten ops/chunk: launch-bound, inference).
Rejected design options: a `dtype` knob (no float32 evidence), auto-detected device (a CUDA job silently running on CPU), a scheduler object
(the learning rate is a pure function of the step counter), resetting Adam moments at RAR (the plan does not ask for it).

---

## 6. Caveats

Status is GREEN because every DoD item is met as written; these are the things that are unknown.

1. **Bouchet and Slurm are untested.** `scripts/slurm_train.sh` passed `bash -n` only; the runbook's account, partition, GPU type, host, paths, scratch
   purge policy and whether compute nodes have internet are `<PLACEHOLDERS>`. Affects: the first Phase B launch. Resolves: follow BOUCHET_HPC.md §2 (`nvidia-smi`, driver >= 580
   for the locked CUDA 13 wheels; if older, stop and ask) and the GPU smoke.
2. **GPU forecast is inference.** No GPU was available. It rests on profiler-counted matmul FLOPs, an assumed 25 % sustained fp64 efficiency, 10 µs per kernel launch and three assumed GPU classes. Affects: the GPU-hour request. Resolves: time the
   smoke config at chunk 2,048 / 8,192 / 32,768 on the actual GPU; pick one chunk size for both baselines.
3. **CPU forecast uses loaded timings** (load average 84–118 on 10 cores), so it is an upper bound for an idle machine; L-BFGS closures per iteration beyond iteration 10 are unmeasured (assumed 1.2–2.3).
4. **Bit-identical resume is shown on one machine/thread count on CPU.** On a GPU or another platform expect last-bit differences; the tests allow 1e-12 for that reason.
5. **Q-A03 (x = 0 Greeks)** affects how ATM Greek metrics are read before Phase B; no scorecard code was changed.
6. The plan's plateau check (+500 L-BFGS iterations) and the staircase LR sensitivity run are not executed (staircase is implemented).

---

## 7. Observations

* `uv run` re-created the editable install once during this task and the hidden-`.pth` problem from `docs/SETUP.md` came back
  (`ModuleNotFoundError: deep_svm`); `chflags nohidden` on the `.pth` in the isolated env fixed it. Consistent with the known cause; nothing to change in the repo.
* The scorecard names its all-positive-tau slice "headline", which collides with the grid name `headline`. On the dense-strike grid the "headline", "atm" slices are identical and "wings" is empty. Readability only.
* `docs/campaigns/2026-12-phase-a/tasks/A04.md` asked for a 500→200 refinement in the smoke; implemented as `rar.candidates: 500, rar.replace: 200`, one event at update 50 (mirrors the plan's event at the last update).
* The plan's L-BFGS "add 2,048 boundary points" is implemented as `lbfgs.extra_boundary` appended from a separate seed before L-BFGS (smoke sets 0 to keep exactly 64 boundary rows; baselines set 2048). That reading is mine.
* torch's default `LBFGS` setting `max_eval = max_iter * 5 // 4` is a silent trap for any plan that says "N iterations"; worth remembering for Phase C.

### Handoff: proposed `docs/PROJECT_STATE.md` text (not applied)

> **Next action:** Gate A is cleared once the orchestrator merges A04. Before the first Phase B launch run the Bouchet checks in `docs/BOUCHET_HPC.md` (§2 `nvidia-smi` driver >= 580, GPU model, then a GPU smoke at three chunk sizes); decide Q-A03 (scoring Delta/KΓ at x = 0).
>
> | Training and compute | A04: restartable Adam + RAR + frozen-pool L-BFGS (`src/deep_svm/train/`, `run.py train/eval/jump-check/checkpoint-diff`). The Gate A smoke run resumes bit-identically from every snapshot kind (CPU, one machine), the A1 unit Delta jump holds on smoke-trained weights, and a validation scorecard of the untrained smoke model ran on both grids against A02 labels (plumbing only). Full plan size on CPU: 13.3 s per Adam update, 13.0 s per L-BFGS closure (forecast 59–79 h per run under load); GPU forecast (inference) 0.8–2.8 h at chunk 32,768 but 8–22 h at chunk 2,048. Slurm template and runbook are untested on Bouchet. | [Smoke run](findings/smoke_run_2026-12-19.md), [Bouchet runbook](BOUCHET_HPC.md) |
>
> Open: Q-A03; confirm Bouchet driver/GPU; choose one `chunk_size` for R and B; run the plan's plateau check in Phase B.

---

## 8. Questions raised

* `Q-A03` — how to score Delta and KΓ at exactly x = 0 (blocks nothing for Gate A; matters before Phase B scoring).

---

## 9. Commits

```text
907d973 Add the A04 result: Gate A smoke run, resume equivalence and Bouchet readiness
5bbef91 Record the Gate A smoke run, resume equivalence, A1 on trained weights and the cost forecast
9d0cee1 Record elapsed time per update and tighten the tiny-step tolerances
fce5444 Raise Q-A03: pointwise Greeks at x = 0 omit the payoff kink
f535ff2 Add the Bouchet runbook and Slurm template, and document the train/eval commands
bb1dd0b Add the restartable Adam + RAR + frozen-pool L-BFGS training loop
(+ the final commit that adds this list and drops a redundant int() in rar.py)
```

## 10. Files changed

```text
config/baseline_b.yaml                             |  39 ++
 config/baseline_r.yaml                             |  39 ++
 config/training_smoke.yaml                         |  37 ++
 docs/ARCHITECTURE.md                               |  15 +
 docs/BOUCHET_HPC.md                                | 153 ++++++
 docs/CLI.md                                        |  18 +
 docs/campaigns/2026-12-phase-a/QUESTIONS.md        |  24 +
 .../2026-12-phase-a/results/A04_result.md          | 199 +++++++
 docs/findings/smoke_run_2026-12-19.md              | 325 +++++++++++
 run.py                                             |  53 +-
 scripts/slurm_train.sh                             |  47 ++
 src/deep_svm/config.py                             | 113 +++-
 src/deep_svm/pipeline.py                           |  68 ++-
 src/deep_svm/plotting.py                           |  69 +++
 src/deep_svm/train/__init__.py                     |   1 +
 src/deep_svm/train/checkpoint.py                   | 117 ++++
 src/deep_svm/train/evaluate.py                     | 242 ++++++++
 src/deep_svm/train/loop.py                         | 610 +++++++++++++++++++++
 src/deep_svm/train/rar.py                          |  92 ++++
 src/deep_svm/train/schedule.py                     |  21 +
 tests/test_training_smoke.py                       | 547 ++++++++++++++++++
 21 files changed, 2826 insertions(+), 3 deletions(-)
(plus src/deep_svm/train/rar.py, one line, and this result file, in the final commit)
```
