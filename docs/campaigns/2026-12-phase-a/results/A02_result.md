STATUS: GREEN
PROCEED: YES-WITH-CAVEATS
BLOCKED-ON: NONE
SUMMARY: 865,541 validation and diagnostic keys labeled and reconciled; PDE audit done; Q-A01 and Q-A02 open.

# A02 · Bulk validation reference labels & stratified PDE audit

| | |
| --- | --- |
| **Branch** | `phase-a/A02-validation-labels` |
| **Agent / date** | Claude Sonnet 5.5 (execution agent), 2026-12-19 |
| **Wall clock** | about 1 h 10 min including 0.40 h bulk run and 0.20 h audit (budget: 3 hours) |
| **Commits** | 4, listed below |

---

## 1. What was done

A vectorized Fourier engine (`batch.py`) and QuantLib evidence builder reproduce the A01 scalar
engines, and `labels.py` applies the P02 comparison set minus the PDE to assign per-output status
and floors. `pde.py` promotes the P02 ADI solver unchanged, `audit.py` selects and audits a
stratified 900-point sample, and `labeling.py` runs chunked, resumable bulk labeling, hashing and
reconciliation behind five thin `run.py` commands. All 865,541 frozen validation and diagnostic keys
were labeled. Evidence is in the [findings](../../../findings/validation_labels_2026-12-19.md) and
[A02_summary.json](A02_summary.json).

---

## 2. Definition of Done

- [x] Vectorized/batched Fourier + QuantLib pricing matches single-point `A01` outputs within $10^{-14}$ on unit tests and measures throughput on a pilot before full run.
  `tests/test_batch.py` asserts ≤ 1e−14 on synthetic points (no `data/`). On 300 real validation
  points the Fourier max difference is 1.4e−16, and QuantLib evidence vs the scalar pricer is 0 on 100.
  Pilot: 30,240 rows in 96.0 s (315 rows/s), forecast 0.76 h, then the full run.
- [x] Full `validation` split (`headline` + `dense_strike`) and historical diagnostics (`slide8`, `figure3`, `expiry`, `scale`) priced into ignored `data/` with immutable SHA-256 manifest recorded in `results/A02_summary.json`.
  213 files, manifest hash `9e0fe9bbea27bfe1a9651cb32f55cfc57bd93db1b18a1c832bee77910839ace3`. Three chunk replays reproduced their SHA-256.
- [x] Stratified PDE audit subsample covers ordinary, ATM, wing, short-maturity, low-variance, and high-variance slices; per-output status counts (`accepted`, `unresolved`, `undefined`, `failed`) reconciled across all 413,696 headline IDs.
  900 points in eight strata (plus dense ATM and Feller-failing). Reconciliation below.
- [x] Dated findings doc, `PROJECT_STATE.md`, and `results/A02_result.md` written; `uv run python scripts/check.py` green and pasted; `--no-dev` import check green.
  **`PROJECT_STATE.md` was deliberately NOT edited**, per the orchestrator, because A03 runs in parallel. The proposed text is in §6 Handoff.

---

## 3. The gate

`uv run python scripts/check.py` at `f1532ce` with the isolated uv environment:

```text
===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.1s
PASS  ruff format     0.0s
PASS  pyrefly         0.4s
PASS  pytest          14.8s
===============================

All gates passed.
```

63 tests (31 from A01, 32 new). Runtime-only environment (`uv sync --locked --no-dev`, separate env):

```text
12 submodules imported: audit, batch, config, frozen, labeling, labels, pde, pipeline, reference, schema, scorecard, transforms
run.py --help exit 0
```

CI has not run on this branch. `pyproject.toml` and `uv.lock` are unchanged.

---

## 4. Measurements

| Stage | Size | Wall | CPU |
| --- | ---: | ---: | ---: |
| Pilot, 18 vectors, 9 workers | 30,240 rows | 96.0 s | 811 s |
| Full bulk run, 9 workers | 865,541 rows, 138 chunks | 1,435 s (0.40 h) | 13,387 s |
| PDE audit | 900 points, 75 chunks | 704 s | 6,018 s |

The machine was shared (load average 30–70), so these are conservative.

Reconciliation, validation grids (all other grids reconcile too, see the summary):

| Grid | Output | accepted | unresolved | undefined | failed | Sum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| headline | u | 413,603 | 93 | 0 | 0 | 413,696 |
| headline | delta | 392,980 | 20,716 | 0 | 0 | 413,696 |
| headline | k_gamma | 392,977 | 20,719 | 0 | 0 | 413,696 |
| dense_strike | u | 446,303 | 161 | 0 | 0 | 446,464 |
| dense_strike | delta | 424,022 | 22,442 | 0 | 0 | 446,464 |
| dense_strike | k_gamma | 424,114 | 22,350 | 0 | 0 | 446,464 |

Requested: headline 413,696, dense strike 446,464. Per-SPEC §5 slice counts for every grid are in the
findings and in `A02_summary.json`. There were no `failed` rows.

PDE audit, over 900 points: 887 / 866 / 857 pass every P02 check (u / Delta / KΓ). Audit
non-acceptances are PDE budget exceedances in 12 / 13, 33 / 34 and 42 / 43 cases. 37 bulk-accepted
outputs were demoted by the audit. Observed floors exceed the Q-02 constants in 67 / 39 / 14 rows.

### Status rule applied

`accepted` needs every non-PDE P02 comparison within its frozen budget (Fourier cutoff and nodes,
QuantLib price, order and parity, bump refinement and agreement for both engines), valid value shape,
no regime gate, and a passing PDE audit if the row was audited. Gates are P02's unresolved regimes:
Delta and KΓ at τ ≤ 0.05, and all outputs when 2κθ ≤ σ². Floors are the Q-02 constants, raised to
the observed discrepancy on audited rows. Exact text is in the findings.

---

## 5. What was ruled out, and by what evidence

See the findings table. In short: throughput is not a blocker (0.40 h); vectorization does not change
the numbers; stress-regime failures are mostly PDE budget exceedances, not engine disagreement; four
cases do not fix the floors; chunking does not make labels depend on worker count.

---

## 6. Caveats

STATUS is GREEN with `PROCEED: YES-WITH-CAVEATS` because two decisions are open and have applied defaults.

1. **Q-A01, regime gates.** Short-maturity Delta/KΓ (about 5 % of each validation grid, 20,705 headline
   and 22,345 dense-strike keys) and all strict-Feller-failing outputs (80 % of Slide 8, 67 % of Fig. 3)
   remain `unresolved` although 93–98 % of audited points in those regimes pass every P02 check. Affects
   how many keys Phase B can score. Resolve by Kieran lifting the gates, using the stored
   `cheap_checks_pass_*` columns (no repricing), or by optional A05 stretched-grid PDE work.
2. **Q-A02, floors.** Q-02 constants are below the observed per-point floor for 1.6–7.6 % of audited
   accepted rows. Affects Phase D sensitivity, not Phase B/C. Resolve with a stratum-level floor
   before Phase D.
3. **Audit coverage.** No PDE evidence for 1.6 ≤ |x| ≤ 2 (the P02 ladder needs |x| < 1.6). Strata
   of 120 resolve rates only to about ±3 %. Audit eligibility excludes τ = 0.
4. **Audit-dependent labels.** Audited rows were demoted or had floors raised, so a label depends on
   whether the row was sampled. The sample is seeded and input-only, and each affected label carries
   the audit reason. Unaudited rows in the same regime may be similarly mislabeled at the audit rate
   (about 1–4 % per output for ordinary rows).
5. **Portability.** Byte-equal replays were checked only on this macOS arm64 machine. Bouchet may
   differ and need a portability comparison.
6. **Not run:** no CI, no sealed data, no Bouchet run.

### Handoff for the orchestrator (not applied: PROJECT_STATE.md and CLI docs are outside this branch's merge scope)

Proposed `docs/PROJECT_STATE.md` rows and next action:

> | Bulk validation labels (A02) | 865,541 keys (headline 413,696, dense strike 446,464, diagnostics 5,381) labeled with Fourier + QuantLib, reconciled, zero failures, SHA-256 manifest of 213 files. Short-maturity Delta/KΓ and strict-Feller outputs stay unresolved by rule. 900-point PDE audit complete. Labels live under ignored `data/a02_labels/`. | [Validation labels](findings/validation_labels_2026-12-19.md), [summary](campaigns/2026-12-phase-a/results/A02_summary.json) |
>
> Open: `Q-A01` (lift regime gates?) and `Q-A02` (revisit Q-02 floors before Phase D).

Proposed `docs/CLI.md` additions, one line each: `run.py label-pilot --vectors N`,
`audit-pde [--limit N]`, `label-bulk`, `label-manifest [--summary PATH]`, `label-verify [--chunk GRID:INDEX]`.
The labels are not committed. Regenerate with the findings' reproduction commands (about 40 minutes
on this machine). A04 and Phase B scoring should read `data/a02_labels/labels/<grid>/chunk_*.parquet`
and check hashes with `run.py label-verify`.

---

## 7. Observations

- The A01 `Point` model requires `sigma ≥ 0` but QuantLib needs σ > 0. The labeler marks σ = 0 as
  `failed` with a reason rather than inventing a path.
- Mixed `tests/` helper module: `tests/support.py` is imported with `importlib` because pyrefly's
  search path is `src/` only. A `pythonpath` entry in `pyproject.toml` would be cleaner but is outside this scope.
- `scripts/probe_convergence.py` computes spot-bump Gamma numerators with `math.fsum`. The batch uses
  plain arithmetic, which differs by roundoff far below the 5e−4 budget.
- `docs/CLI.md` and `docs/ARCHITECTURE.md` do not yet list the new modules and commands.

---

## 8. Questions raised

- `Q-A01` blocks the number of scoreable short-maturity and Feller-failing keys. Applied default: keep the gates.
- `Q-A02` blocks nothing before Phase D. Applied default: Q-02 constants, raised on audited rows.

---

## 9. Commits

```text
6d8caf0  Give bulk labeling a tested batch engine, status rule and PDE audit
7dde385  Keep audited labels honest: raise floors to observed values and expose cheap-check passes
f1532ce  Record the validation labels, their reconciliation and the PDE audit
(result file commit follows)
```

## 10. Files changed

```text
config/settings.yaml                               |   36 +
 docs/campaigns/2026-12-phase-a/QUESTIONS.md        |   43 +
 .../2026-12-phase-a/results/A02_summary.json       | 4057 ++++++++++++++++++++
 docs/findings/validation_labels_2026-12-19.md      |  213 +
 run.py                                             |   63 +-
 src/deep_svm/audit.py                              |  183 +
 src/deep_svm/batch.py                              |  197 +
 src/deep_svm/config.py                             |   39 +
 src/deep_svm/frozen.py                             |   23 +-
 src/deep_svm/labeling.py                           |  496 +++
 src/deep_svm/labels.py                             |  379 ++
 src/deep_svm/pde.py                                |   87 +
 src/deep_svm/pipeline.py                           |   25 +-
 src/deep_svm/scorecard.py                          |    4 +-
 tests/support.py                                   |   25 +
 tests/test_audit.py                                |   76 +
 tests/test_batch.py                                |   83 +
 tests/test_labeling.py                             |  172 +
 tests/test_labels.py                               |  147 +
 tests/test_pde.py                                  |   56 +
 20 files changed, 6391 insertions(+), 13 deletions(-)
```
