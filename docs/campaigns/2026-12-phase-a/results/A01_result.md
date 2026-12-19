STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: Heston core, verified public validation inputs and sliced scorecards are ready for Phase A review.

# A01 · Replace the template with the Heston numerical core

| | |
| --- | --- |
| Branch | `phase-a/A01-core-package` |
| Agent and date | Codex, 2026-12-19 |
| Wall clock | 13 minutes to the evidence record (budget 3 hours) |
| Verified revision | `d22a4c3` (clean-clone gate), based on `24e012d` |

## 1. What was done

The package enforces a physical query key and per-engine result key. Fourier
provides normalized price, Delta and KΓ. QuantLib cross-checks price on
positive-time queries with positive volatility of variance. The evaluator
verifies both frozen validation grids, loads the six physical diagnostics
and scores matched results by output and slice. Numerical failures retain
their key, reason and typed null fields.

The CLI runs nine configured reference cases, verifies a named validation
store and scores keyed JSON records. The campaign orchestrator authorized
replacing the obsolete smoke commands in `docs/SETUP.md` with the Heston
reference command.

## 2. Definition of Done

- [x] Template `demo` source, schema, config, CLI commands, and tests are completely removed and replaced by the approved Heston numerical schema (`SPEC.md §4`) and core modules (`src/deep_svm/`).
- [x] Core package includes: canonical schema + conformance/validation (including explicit failed-row retention with typed nulls and reasons), Fourier + QuantLib reference pricing, frozen-split loader/verifier (matching `P03_manifest.json`), and sliced scorecard (`SPEC.md §5`).
- [x] `pytest` suite covers: `tests/fixtures/reference.json` exact counts/keys, format/encoding equivalence, unit/sign/scale invariance ($K=1$ vs $K=7$), deterministic $\sigma\to 0$ Black–Scholes limit, expiry kink undefined Greeks, failed-row retention, metric tie-breaks/empty slices/missing-ID rejection, and thin CLI smoke tests.
- [x] `uv run python scripts/check.py` is green and pasted verbatim in `A01_result.md`; `uv sync --locked --no-dev` + import every module in `src/deep_svm/` + `uv run --no-dev python run.py --help` succeeds.
- [x] `README.md`, `docs/CLI.md`, `docs/ARCHITECTURE.md`, `docs/SPEC.md`, `docs/PROJECT_STATE.md`, and `results/A01_result.md` updated.

The setup guide, including pre-commit install, ran in a fresh local clone
with its isolated uv environment. Runtime-only verification ran in that
same clone.

```text
Clean-clone reference: 9 rows and 9 price checks
Runtime-only import: 7 modules
Runtime-only CLI help: exit 0
```

## 3. The gate

`uv run python scripts/check.py` at `d22a4c3`, from the clean clone.
Pyrefly reported zero errors and eight dependency-stub warnings.

```text
===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.3s
PASS  ruff format     0.0s
PASS  pyrefly         1.0s
PASS  pytest          7.8s
===============================

All gates passed.
```

Pull request CI is pending at branch handoff. The campaign orchestrator opens
the PR and Kieran reviews and merges.

## 4. Measurements

| Check | Observed |
| --- | --- |
| Baseline local gate | All five checks passed at `24e012d`, 31 tests in 0.12 s |
| Clean-clone local gate | All five checks passed, 31 tests in 7.14 s |
| P01 fixture | 9 unique query and result keys, 7 in the paper box, 8 strict Feller, 6 both, 2 expiry, 27 null floors |
| Discovery CLI | 9 rows and 9 price checks, maximum absolute Fourier–QuantLib discrepancy 1.665e-16 over 6 QuantLib prices |
| P03 public validation hash | `ea6d2a4a942d8797d35b9f99c0a715d0a281d1de6b1fca5aa2a9b925de43b31e` |
| Validation headline | 413,696 unique keys, from `validation-headline-v000-s00-x000` to `validation-headline-v255-s15-x100` |
| Validation dense strike | 446,464 unique keys, from `validation-dense_strike-v000-s00-x000` to `validation-dense_strike-v255-s15-x108` |

The public loader verified raw array metadata and hashes before materializing
canonical validation keys. `verify-validation --target local` reported both
grid counts and the tracked validation hash.

| Physical diagnostics loaded | Rows | Scenarios | Strike |
| --- | ---: | ---: | ---: |
| `slide8` | 4,010 | 10 | 1 |
| `slide8_strike_offsets` | 120 | 10 | 1 |
| `figure3` | 1,203 | 3 | 1 |
| `figure3_strike_offsets` | 36 | 3 | 1 |
| `figure3_scale` | 9 | 3 | 7 |
| `expiry` | 3 | 1 | 1 |

| Phase 0 replay | Observed |
| --- | --- |
| `probe_reference.py --replay` | Byte-identical P01 replay, 9 points |
| P02 pilot | Byte-identical canonical JSON, 4 IDs, 17.70 s |
| P02 confirmation | Byte-identical canonical JSON, 6 IDs, 26.48 s |
| `probe_evaluation.py self-test` | Metric controls passed |
| `probe_evaluation.py replay --store data/p03_frozen` | Historical validation scorecard matched, 413,696 requested and 4 eligible headline rows |

## 5. What was ruled out, and by what evidence

| Hypothesis | Evidence |
| --- | --- |
| Input formatting changes query identity | Reordered headers, UTF-8 BOM, numeric strings and a trailing blank row produce the original canonical frame |
| Missing or duplicate IDs can disappear in the join | Regression tests reject both, as well as a mismatched strike and mixed reference engines |
| Sevenfold strike scaling changes normalized Greeks | Normalized Fourier outputs and independent normalized prices match the unit-strike control. Physical Gamma changes by the inverse strike ratio |
| Reference failures can reduce the requested denominator | Failed requests retain their keys and typed nulls. Slices reconcile failed, expiry-undefined and unresolved outputs |

## 6. Caveats and handoff

The nine reference-command cases produce diagnostic estimates. A02 owns
bulk labeling and the Q-02 PDE audit. Q-01 is reflected in the frozen Figure
3 fallback and sevenfold scale arrays. Scoring rejects sealed paths,
including case variants and symlink aliases, and sealed split rows.

A02 can use `frozen.load_validation`, `frozen.load_diagnostic`,
`FrozenGrid.queries`, and the solvers in `reference`. The result adapter
is `schema.conform_results`. The scorecard requires one prediction per
requested key, with null predictions allowed on ineligible outputs. Submit
headline and dense-strike as separate comparisons.

## 7. Observations

The offline gate produced eight type-stub warnings from PyYAML and SciPy
dependencies, with zero type errors. The baseline had those dependency
warnings and two demo-specific warnings.

## 8. Questions raised

NONE

## 9. Commits

```text
2fc3647  Keep clean-clone verification in scope when A01 retires demo commands (orchestrator)
9e0aa4e  Give Heston validation a reproducible numerical core
d22a4c3  Document the reproducible Heston workflow for the next phase
```

The branch tip adds this evidence record.

## 10. Files changed

New Python modules are `frozen.py`, `reference.py` and `scorecard.py`,
with a focused test file for each. The changed package boundary comprises
`config.py`, `pipeline.py`, `schema.py`, `transforms.py` and `run.py`.
The demo adapters, writer and their tests were retired. The diff lists the
configuration, documentation and test updates. This result file is also new.

```text
README.md                                   |  24 +--
 config/domain.yaml                          |  20 +-
 config/settings.yaml                        |  23 +-
 docs/ARCHITECTURE.md                        |  57 ++---
 docs/CLI.md                                 |  72 ++-----
 docs/PROJECT_STATE.md                       |  19 +-
 docs/SETUP.md                               |   6 +-
 docs/SPEC.md                                |  97 ++++-----
 docs/campaigns/2026-12-phase-a/tasks/A01.md |   1 +
 run.py                                      | 102 +++------
 src/deep_svm/config.py                      | 237 ++++++--------------
 src/deep_svm/frozen.py                      | 168 +++++++++++++++
 src/deep_svm/pipeline.py                    | 110 +++++-----
 src/deep_svm/reference.py                   | 201 +++++++++++++++++
 src/deep_svm/schema.py                      | 322 ++++++++++++++++++----------
 src/deep_svm/scorecard.py                   | 187 ++++++++++++++++
 src/deep_svm/sources/__init__.py            |   1 -
 src/deep_svm/sources/base.py                |  35 ---
 src/deep_svm/sources/demo.py                |  49 -----
 src/deep_svm/storage/__init__.py            |   1 -
 src/deep_svm/storage/backend.py             |  48 -----
 src/deep_svm/storage/writer.py              |  45 ----
 src/deep_svm/transforms.py                  |  55 ++---
 tests/conftest.py                           |  57 +----
 tests/test_config.py                        | 139 +++++-------
 tests/test_frozen.py                        | 110 ++++++++++
 tests/test_pipeline_e2e.py                  |  43 ----
 tests/test_reference.py                     | 109 ++++++++++
 tests/test_schema.py                        | 155 +++++++------
 tests/test_scorecard.py                     | 141 ++++++++++++
 tests/test_transforms.py                    |  40 ----
 tests/test_writer.py                        |  56 -----
 32 files changed, 1563 insertions(+), 1167 deletions(-)
```
