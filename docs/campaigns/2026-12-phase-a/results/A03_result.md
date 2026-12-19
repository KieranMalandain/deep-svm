STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: torch/matplotlib locked, Eq. 10 model, physical operator, R/B samplers and A1 jump gate pass; 92 tests green.

<!--
The four lines above are MACHINE-READ by the next agent. Keep them as the first
four lines of the file, one per line, in this order, with these exact key names.
Everything below is for humans.
-->

# A03 — PyTorch DeepONet (Eq. 10), physical PDE operator & analytic derivative gate

| | |
| --- | --- |
| **Branch** | `phase-a/A03-model-physics` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-19 |
| **Wall clock** | not timed by the agent (budget: 3 hours) |
| **Commits** | 7 or more including review fixes, listed below |

---

## 1. What was done

Added `torch==2.16.0` and `matplotlib>=3.10` as direct dependencies with one portable `uv.lock`
(own commit). Implemented `model.py` (Eq. 10 DeepONet, in-graph scaling), `pde.py` (physical
operator, boundary targets, loss, Δ/KΓ, chunk-invariant gradient accumulation) and `sampling.py`
(scrambled-Sobol joint strict-Feller draws, warps R, B, uniform, ATM, boundary) with 53 new
float64 tests, plus the dated findings. No training loop, RAR or L-BFGS (A04). Nothing under
`data/` or `sealed_inputs` was touched; no data files are needed.

---

## 2. Definition of Done

- [x] `torch` and `matplotlib` added cleanly to `[project.dependencies]` and `uv.lock` (verified with `uv lock --check` and `--no-dev` import of every module in `src/deep_svm/`). See §4.
- [x] DeepONet implements 5 branch / 3 trunk inputs, in-graph linear scaling to [−1, 1], 4 hidden residual GELU layers, unscaled dot product, and Eq. 10; exact terminal payoff (bitwise, incl. x=0) and u ≥ φ asserted (`tests/test_model.py`).
- [x] Physical-coordinate autodiff operator, residual, boundary targets (0 at −2, e² − e^(−rτ) at +2) and loss L = P(interior) + B + P(ATM) pass float64 analytic tests: N[1]=−r, N[eˣ]=0, N[xν] (plus N[x²ν²]), mixed-partial symmetry, finite-difference agreement away from x=0, chunk-size gradient invariance (`tests/test_pde.py`).
- [x] A1 unit-Δ-jump test passes on random weights in float64 at ε = 1e−2 … 1e−7, 5 seeds, with a stated tolerance rule (2ε·max|S′|, see findings).
- [x] Samplers implement strict Feller rejection + R and B warps with unit-tested range, determinism, acceptance and centre-density ordering (`tests/test_sampling.py`).
- [x] `uv run python scripts/check.py` green and pasted below; dated findings and this result written. `docs/PROJECT_STATE.md` deliberately NOT edited (orchestrator instruction): proposed text is in §7 Handoff.

---

## 3. The gate

```text
===============================
PASS  lockfile        0.2s
PASS  ruff lint       0.4s
PASS  ruff format     0.4s
PASS  pyrefly         2.1s
PASS  pytest         68.3s
===============================

All gates passed.
```

Run on the review-fix tip (see §9). pytest wall time is NOT stable: I measured 10–68 s for the same 92 tests, with machine load average ~35 (parallel agents) during the slow runs. `--durations` shows the slowest tests are the pre-existing CLI tests in `tests/test_config.py` (13.5 s, 10.4 s, 5.1 s under load; 3.5 s, 2.1 s, 0.9 s unloaded); the new torch tests are each ≤ 0.2 s. pyrefly reports 0
errors and 9 warnings; the warnings are missing type stubs for `yaml` and `scipy.stats`
(pre-existing for yaml; `scipy.stats` is new in `sampling.py`, same class of warning as scipy in
`reference.py`). No tool config was loosened.

Runtime-only check (separate env, `uv sync --locked --no-dev`):

```text
11 modules imported without dev dependencies: deep_svm, config, frozen, model, pde, pipeline, reference, sampling, schema, scorecard, transforms
run.py ok                                         # uv run --locked --no-dev python run.py --help
```

CI's own `runtime-deps` and `secrets` jobs were not run by this agent (orchestrator triggers CI).

---

## 4. Measurements

| Item | Value |
| --- | --- |
| Tests | 92 total = 31 baseline + 61 new (14 model, 33 pde, 14 sampling) |
| Added test time | new files ≈4 s in isolation (incl. ~1.5 s torch import) when the machine is quiet; full suite 10–68 s depending on load. None marked `slow`. |
| torch | 2.16.0 exact pin |
| matplotlib | `>=3.10`; lock resolves 3.11.2 |
| `uv lock --check` | passes |
| macOS arm64 lock entry | `torch-2.16.0-cp311-cp311-macosx_14_0_arm64.whl`, 125 MB, no nvidia deps (markers `sys_platform == 'linux'`) |
| Linux x86_64 lock entry | `torch-2.16.0-cp311-cp311-manylinux_2_28_x86_64.whl`, 547 MB, plus `nvidia-*-cu13`, `cuda-toolkit`, `cuda-bindings`, `triton 3.9.0` |
| Linux CUDA stack size (sum of lock `size` fields, x86_64 wheels) | ≈ 3.1 GB |
| Other lock entries present | manylinux aarch64, win_amd64 |

A1 jump, operator residual and R/B tables are in
[`docs/findings/physics_gate_2026-12-19.md`](../../../findings/physics_gate_2026-12-19.md). Headline
numbers: max |J−1| from ≈9e−4 at ε=1e−2 to ≈9e−9 at ε=1e−7 (linear in ε); operator identities
≤ 4.4e−16; R density at x=0 is 0.1248 (analytic 0.125), B 0.5169 (analytic 0.5187); Feller
acceptance 0.5179.

---

## 5. What was ruled out, and by what evidence

See the findings table. Additionally, design choices rejected:

- **`torch.clamp`/`relu` for the payoff:** autodiff tie behaviour at x=0 is implementation
  detail; `torch.where(x>0, expm1(x), 0)` fixes it (derivative 0 at the kink) and is tested.
- **A fixed absolute tolerance for the jump gate:** can pass a wrong jump or fail a right one,
  since the smooth part is O(ε). Used the mean-value bound instead.
- **`random_base2` for Sobol blocks:** scipy refuses it after an offset or partial block. Used
  `random()` with the specific balance-property warning filtered; the stream is verified identical
  and prefix-consistent (test).
- **Resampling σ alone to satisfy Feller:** plan A4 says joint row rejection; implemented that.

---

## 6. Caveats

Status is GREEN; these are limits of the evidence, not open DoD items.

1. **A1 is on random weights only.** The plan also wants trained weights; those do not exist
   until A04/B. Random Xavier weights give small |S′| (≈0.03), so the tolerance rule is exercised
   in an easy regime. Resolve: re-run the same test on A04's smoke checkpoint.
2. **CUDA 13 on Linux.** The lock pulls `nvidia-*-cu13` wheels. Bouchet's NVIDIA driver must
   support CUDA 13 (≥ 580, my understanding, not verified). Affects Phase B+ and A04's Slurm
   runbook. Resolve: `nvidia-smi` on a Bouchet GPU node; if older, A04 must pin a torch build for
   an older CUDA (needs a different index and a lock decision, so tell the orchestrator).
3. **CI install cost, inferred, not measured.** Linux resolves ≈3.1 GB of wheels vs 125 MB on
   macOS, and all three CI jobs run `uv sync` (the `runtime-deps` job too, since torch is a
   runtime dependency). Expect each cold install to add minutes, and the ≈3 GB uv cache may crowd
   GitHub's 10 GB per-repo cache limit across branches. CI has not run on this branch.
   Mitigation if it hurts (not done, out of scope): a CPU-only torch index for CI would break the
   "one lock" property, so prefer cache tuning.
4. **GPU and float32 untested.** All tests are CPU float64; chunk-invariance on GPU summation
   order and float32 behaviour are unmeasured.
5. **Choices not fixed by the report:** width/p = 128, depth 4 (first layer + 3 residual), Xavier
   uniform, zero bias, pooled boundary mean, quartic weight 0.1 with the pointwise e⁴ reading
   (the `mean(e²)+0.1 mean(e²)²` variant is not implemented). Sobol (not plain RNG) for draws,
   per plan A4. The ATM draw is x uniform on [−0.05, 0.05] and boundary points alternate −2/+2.
6. **Softplus threshold (negligible):** torch `Softplus` uses threshold=20 (linear above 20, so its derivative has a discontinuity of about 2e−9 there). Recorded as an observation only; not changed.
7. `matplotlib` is declared but no code imports it yet (as the task required); it is
   therefore not exercised by the runtime import check.

---

## 7. Observations

- Torch is imported by `model.py` and `pde.py` only; `reference.py`/`scorecard.py` stay torch-free.
- `Draw.proposed` is the stream position after the last accepted row, so A04's RAR candidate
  pool can continue the same stream with `offset=draw.proposed` for disjoint draws. RAR will need
  per-set seeds (plan: separate streams per set); a seed policy belongs in A04's config.
- `evaluate_loss(..., backward=True)` accumulates into `.grad`; A04 must zero once per closure.
  For L-BFGS closures the three sets are chunked independently, which is correct for the
  means but the caller decides `chunk_size`.
- The `PAPER_BOUNDS` dict in `transforms.py` is now the single source for the model scaling and
  samplers; changing it changes the network's input scaling and invalidates checkpoints.
- Pre-existing: pyrefly warns about missing `yaml` stubs.

### Handoff: proposed `docs/PROJECT_STATE.md` update (not applied)

- Phase A row: "A01, A03 merged; A02 …; A04 depends on both" once merged.
- Add row: **Model and physics** — "A03 adds `torch==2.16.0` and `matplotlib` (one portable lock:
  macOS arm64 CPU/MPS, Linux x86_64 CUDA 13 wheels), the Eq. 10 DeepONet, the physical operator
  and loss, and strict-Feller R/B samplers. Gate A analytic and A1 jump tests pass on random
  weights." Evidence: [Physics gate](findings/physics_gate_2026-12-19.md).
- Open: "Check Bouchet driver supports CUDA 13 before A04 Slurm runbook. Repeat the A1 jump test
  on trained weights. Measure CI install time with torch."

---

## 8. Questions raised

NONE. (Caveat 2 may need a question once Bouchet's driver is known.)

---

## 9. Commits

```text
83e84a5  Add torch and matplotlib so one lockfile serves laptop, HPC and CI
d669409  Implement the Eq. 10 DeepONet so the payoff kink is the only non-smooth term
2878ef5  Add the physical-coordinate operator and its analytic and jump gates
cc4d005  Add seeded samplers with strict Feller rejection and both x warps
9921e38  Record the physics gate measurements so later Greek defects are attributable
1e638f7  Report A03 with gate evidence and the PROJECT_STATE handoff
REVIEW   Review fixes: see `git log` on the branch tip (spec-pinned order/bounds test and shared BRANCH_NAMES; graph-free derivatives; chunked graph-mode test; comment and docs corrections)
```

## 10. Files changed

```text
 docs/findings/physics_gate_2026-12-19.md | 130 ++++++++
 pyproject.toml                           |   7 +
 src/deep_svm/model.py                    | 144 +++++++++
 src/deep_svm/pde.py                      | 222 ++++++++++++++
 src/deep_svm/sampling.py                 | 145 +++++++++
 tests/test_model.py                      | 126 ++++++++
 tests/test_pde.py                        | 303 +++++++++++++++++++
 tests/test_sampling.py                   | 104 +++++++
 uv.lock                                  | 501 +++++++++++++++++++++++++++++++
 9 files changed, 1682 insertions(+)
(see the commit list for the review-fix commits)
```
