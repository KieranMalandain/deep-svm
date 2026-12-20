STATUS: GREEN
PROCEED: YES-WITH-CAVEATS
BLOCKED-ON: NONE
SUMMARY: 865,541 keys labeled and reconciled under one uniform rule; PDE audit published separately; floors provisional.

# A02 · Bulk validation reference labels & stratified PDE audit

| | |
| --- | --- |
| **Branch** | `phase-a/A02-validation-labels` |
| **Agent / date** | Claude Sonnet 5.5 (execution agent), 2026-12-19, reworked after review |
| **Wall clock** | about 3 h in total including one rework and a campaign pause (budget: 3 hours) |
| **Commits** | listed in §9 |

---

## 1. What was done

A vectorized Fourier engine (`batch.py`) and QuantLib evidence builder reproduce the A01 scalar engines. `labels.py` applies the
P02 comparison set minus the PDE, plus value-shape checks, the P02 unresolved-regime gates and the Q-02 floors, as one rule identical for every
row. `adi.py` is the P02 ADI solver (renamed from `pde.py`, which A03 now owns). `audit.py` selects and audits a stratified 898-point sample and its
verdicts are published only in separate `audit_*` columns. `labeling.py` runs chunked, resumable labeling, hashing and reconciliation behind five thin
`run.py` commands. All 865,541 frozen validation and diagnostic keys were labeled. Evidence:
[findings](../../../findings/validation_labels_2026-12-19.md) and [A02_summary.json](A02_summary.json).

---

## 2. Definition of Done

- [x] Vectorized/batched Fourier + QuantLib pricing matches single-point `A01` outputs within $10^{-14}$ on unit tests and measures throughput on a pilot before full run.
  `tests/test_batch.py` asserts ≤ 1e−14 without `data/`. On 300 real validation points the Fourier maximum is 1.4e−16, QuantLib evidence is 0 on 100. Pilot: 30,240 rows in 63.0 s (480 rows/s), forecast 0.50 h.
- [x] Full `validation` split (`headline` + `dense_strike`) and historical diagnostics (`slide8`, `figure3`, `expiry`, `scale`) priced into ignored `data/` with immutable SHA-256 manifest recorded in `results/A02_summary.json`.
  213 files, manifest hash `d2af7b8798bd631648a7ddb1044bed38b16ab416b0abb2938c14ed854532026a`, engine hash `bece31df1b4f96d8071df8b265baea8c9eb7282348d1e1035cefbd94b253b05d`. Three chunk replays reproduced their SHA-256.
- [x] Stratified PDE audit subsample covers ordinary, ATM, wing, short-maturity, low-variance, and high-variance slices; per-output status counts (`accepted`, `unresolved`, `undefined`, `failed`) reconciled across all 413,696 headline IDs.
  898 points in eight strata. Reconciliation below.
- [x] Dated findings doc, `PROJECT_STATE.md`, and `results/A02_result.md` written; `uv run python scripts/check.py` green and pasted; `--no-dev` import check green.
  **`PROJECT_STATE.md` was deliberately NOT edited** (orchestrator reconciles it). The proposed text is in §6 Handoff.

---

## 3. The gate

`uv run python scripts/check.py` at the final tip (tree identical to the pushed tip apart from this pasted block), isolated uv environment:

```text
===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.1s
PASS  ruff format     0.0s
PASS  pyrefly         0.4s
PASS  pytest         19.6s
===============================

All gates passed.
(pytest: 128 passed)
```

Runtime-only (`uv sync --locked --no-dev` in a separate env, which now includes torch from A03):

```text
15 submodules imported: adi, audit, batch, config, frozen, labeling, labels, model, pde, pipeline, reference, sampling, schema, scorecard, transforms
run.py --help exit 0
```

CI has not run on this branch. `pyproject.toml` and `uv.lock` are unchanged by A02.

---

## 4. Measurements

| Stage | Size | Wall | CPU |
| --- | ---: | ---: | ---: |
| Pilot, 18 vectors, 9 workers | 30,240 rows | 63.0 s | 540 s |
| Bulk run, resumed call (129 of 138 chunks) | 807,365 rows | 1,520 s | all 138 chunks: 14,924 s |
| PDE audit | 898 points, 75 chunks | 620 s | 5,275 s |

The machine was shared (load average 30–70). The first bulk call was killed on a campaign pause after 9 chunks. The resumed call skipped exactly those 9, whose engine hash was current.

Reconciliation, validation grids (all grids reconcile; see the findings and summary). Requested: headline 413,696, dense strike 446,464.

| Grid | Output | accepted | unresolved | undefined | failed | Sum | Requested |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| headline | u | 413,611 | 85 | 0 | 0 | 413,696 | 413,696 |
| headline | delta | 392,988 | 20,708 | 0 | 0 | 413,696 | 413,696 |
| headline | k_gamma | 392,991 | 20,705 | 0 | 0 | 413,696 | 413,696 |
| dense_strike | u | 446,304 | 160 | 0 | 0 | 446,464 | 446,464 |
| dense_strike | delta | 424,025 | 22,439 | 0 | 0 | 446,464 | 446,464 |
| dense_strike | k_gamma | 424,117 | 22,347 | 0 | 0 | 446,464 | 446,464 |

Zero `failed` rows. Counts sum exactly in all 24 grid-output pairs. Per-SPEC §5 slice counts are in the findings and `A02_summary.json`.

Replay evidence: `headline:0` (`a2fd82a0…`), `dense_strike:2` (`6b953e6b…`), `slide8:0` (`69685180…`) each reproduced the stored SHA-256, and `label-verify` matched all 213 file hashes. All three chunks contain audited rows, and `headline:0` was written by the killed first call.

Audit |x| split (points passing every P02 check, u / Delta / KΓ):

| Stratum | Region | Points | u pass | Delta pass | KΓ pass |
| --- | --- | ---: | ---: | ---: | ---: |
| atm | |x| ≤ 0.2 | 120 | 117 | 114 | 111 |
| dense_atm | |x| ≤ 0.2 | 60 | 59 | 53 | 52 |
| feller_failing | |x| ≤ 0.2 | 26 | 21 | 16 | 15 |
| feller_failing | |x| > 0.2 | 94 | 94 | 92 | 92 |
| high_variance | |x| ≤ 0.2 | 27 | 27 | 27 | 26 |
| high_variance | |x| > 0.2 | 93 | 93 | 93 | 93 |
| low_variance | |x| ≤ 0.2 | 32 | 28 | 26 | 24 |
| low_variance | |x| > 0.2 | 88 | 88 | 88 | 88 |
| ordinary | |x| ≤ 0.2 | 120 | 119 | 114 | 117 |
| short_maturity | |x| ≤ 0.2 | 20 | 19 | 17 | 16 |
| short_maturity | |x| > 0.2 | 100 | 99 | 99 | 99 |
| wings | |x| ≤ 0.2 | 18 | 18 | 18 | 18 |
| wings | |x| > 0.2 | 102 | 101 | 102 | 101 |

Richardson check of the PDE misses (recomputed from the stored space changes):

| Output | Audited | Final PDE within budget | PDE budget exceeded | Extrapolated PDE within budget (of exceeded) | Median space change / agreement (exceeded) | Extrapolated within budget (all audited) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| delta | 898 | 858 | 40 | 38 | 3.11 | 896 |
| k_gamma | 898 | 851 | 47 | 29 | 3.54 | 880 |
| u | 898 | 882 | 16 | 16 | 3.06 | 898 |

### Status rule applied

One row-wise rule for every row: all non-PDE P02 comparisons within their frozen budgets, valid value shape, no regime gate. Gates (kept by Kieran): Delta and KΓ at τ ≤ 0.05, all outputs when 2κθ ≤ σ². Floors: Q-02 constants, and 4.810e−5 for `u` at τ ≤ 0.05, P02's own `confirm-short` `u` floor. Audit verdicts are separate columns and change no status or floor. Exact text is in the findings.

---

## 5. What was ruled out, and by what evidence

See the findings table. In short: throughput is not a blocker; vectorization does not change the numbers; whole-stratum audit pass rates hide a 15–40 % near-the-money failure rate in the gated regimes; audit misses are PDE error (Richardson recovers 16/16 `u`, 38/40 Delta, 29/47 KΓ), not label error; a label never depends on being sampled; a stale chunk is never reused.

---

## 6. Caveats

STATUS is GREEN with `PROCEED: YES-WITH-CAVEATS`: two items are open by design, and the labels depend on an unreviewed assumption below.

1. **Q-A01, regime gates: decided (Kieran, 2026-12-19): keep both.** Short-maturity Delta/KΓ (20,705 headline and 22,345 dense-strike keys) and all strict-Feller outputs (80 % of Slide 8, 67 % of Fig. 3) stay `unresolved` with finite raw estimates and null floors. The audit shows why: near the money 15–20 % (τ ≤ 0.05) and 38–42 % (Feller) of audited points fail a Delta or KΓ check, against 2–7 % for ordinary. Lifting a gate is a relabel from `cheap_checks_pass_*`. Revisit after Phase B or the optional A05.
2. **Q-A02, floors, open for Phase D.** The Q-02 constants measure how finely the PDE could confirm a value, not label error. Observed audited floors exceed them in 1–10 % of passing points. The short-maturity `u` floor now uses P02's 4.810e−5.
3. **What "accepted" does not mean.** Accepted rows were not PDE-checked unless audited. Fourier converges in cutoff and nodes, QuantLib agrees within 1e−8, bump derivatives agree in both engines, and the PDE confirmed 882 / 858 / 851 of 898 audited points (u / Delta / KΓ). The misses are consistent with PDE error (second-order Richardson ratio near 3), but KΓ extrapolation recovers only 29 of 47, so KΓ near the strike is not proven to be PDE error.
4. **Audit coverage.** No PDE evidence for 1.2 ≤ |x| ≤ 2. Strata of 120 resolve rates only to about ±3 %. Near-money gate strata have 20 and 26 points.
5. **Portability.** Label chunk SHA-256 hashes and `label-verify --chunk` replays are platform-specific: byte-equal on macOS arm64 only. A Linux or Bouchet replay may differ in the last ulp (CI saw 3e-17 in the ADI solve), so cross-platform checks must compare values with a tolerance, not hashes. The ADI parity test now uses 1e-13 relative.
6. **Not run:** CI, sealed data, Bouchet.

### Handoff for the orchestrator (not applied: `PROJECT_STATE.md` is not edited by this branch)

Proposed `docs/PROJECT_STATE.md` row:

> | Bulk validation labels (A02) | 865,541 keys (headline 413,696, dense strike 446,464, diagnostics 5,381) labeled with Fourier + QuantLib under one uniform rule, reconciled, zero failures, SHA-256 manifest of 213 files. Short-maturity Delta/KΓ and strict-Feller outputs stay unresolved (Q-A01 decided: keep gates). `u` at τ ≤ 0.05 carries P02's confirm-short floor. 898-point PDE audit published in separate `audit_*` columns. Labels are in ignored `data/a02_labels/`. | [Validation labels](findings/validation_labels_2026-12-19.md), [summary](campaigns/2026-12-phase-a/results/A02_summary.json) |
>
> Open: `Q-A02` (revisit Q-02 floors before Phase D). Phase B scoring should read `data/a02_labels/labels/<grid>/chunk_*.parquet` and check hashes with `run.py label-verify`.

`docs/CLI.md` and `docs/ARCHITECTURE.md` are updated on this branch. The labels are not committed; regenerate with the findings' reproduction commands (about 40 minutes).

---

## 7. Observations

- A01 `Point` allows σ = 0 but QuantLib needs σ > 0. The labeler marks σ = 0 `failed` with a reason.
- `tests/support.py` is imported with `importlib` because pyrefly's search path is `src/` only. A `pythonpath` entry in `pyproject.toml` would be cleaner but is outside this scope.
- `scripts/probe_convergence.py` computes bump numerators with `math.fsum`; the batch uses plain arithmetic, which differs by far less than the 5e−4 budget.
- The merge with A03 required renaming A02's solver to `adi.py`. A03's `pde.py` and `sampling.py` were not touched.

---

## 8. Questions raised

- `Q-A01`: answered by Kieran, keep the gates.
- `Q-A02`: open, blocks nothing before Phase D.

---

## 9. Commits

```text
98ce017 Regenerate A02 evidence for the audit-independent labels
3022584 WIP (paused): rework A02 per review; code/tests done, findings and result not yet regenerated
549d5f0 Make published labels independent of audit sampling and bind label identity to its audit
98302dc Merge epic/phase-a (A03) into A02
6be6ce4 Move the promoted ADI solver to adi.py so A03's neural PDE operator can own pde.py
75d33c2 Hand the A02 evidence to review with its caveats and open questions
f1532ce Record the validation labels, their reconciliation and the PDE audit
7dde385 Keep audited labels honest: raise floors to observed values and expose cheap-check passes
6d8caf0 Give bulk labeling a tested batch engine, status rule and PDE audit
```

## 10. Files changed

```text
config/settings.yaml                               |   40 +
 docs/ARCHITECTURE.md                               |   10 +
 docs/CLI.md                                        |    5 +
 docs/campaigns/2026-12-phase-a/QUESTIONS.md        |   45 +
 .../2026-12-phase-a/results/A02_result.md          |  211 +
 .../2026-12-phase-a/results/A02_summary.json       | 5131 ++++++++++++++++++++
 docs/findings/validation_labels_2026-12-19.md      |  248 +
 run.py                                             |   63 +-
 src/deep_svm/adi.py                                |   87 +
 src/deep_svm/audit.py                              |  173 +
 src/deep_svm/batch.py                              |  197 +
 src/deep_svm/config.py                             |   75 +
 src/deep_svm/frozen.py                             |   23 +-
 src/deep_svm/labeling.py                           |  529 ++
 src/deep_svm/labels.py                             |  371 ++
 src/deep_svm/pipeline.py                           |   25 +-
 src/deep_svm/scorecard.py                          |    4 +-
 tests/support.py                                   |   25 +
 tests/test_adi.py                                  |   56 +
 tests/test_audit.py                                |   86 +
 tests/test_batch.py                                |   83 +
 tests/test_labeling.py                             |  179 +
 tests/test_labels.py                               |  217 +
 23 files changed, 7870 insertions(+), 13 deletions(-)
```
