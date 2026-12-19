STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: Frozen validation/sealed splits, 20 diagnostic arrays, metric controls, and P02 validation replay verified.

# P03 · Freeze and replay evaluation

| | |
| --- | --- |
| **Branch** | `phase0/P03-evaluation` from `epic/phase0` (`5a1b4d5`) |
| **Agent / date** | Execution agent, 2026-12-18 |
| **Wall clock** | ~10 minutes (budget: 2 hours) |
| **Commits** | 5 (4 prior milestones + this result commit), listed below |

---

## 1. What was done

Audited and fixed `config/evaluation.yaml` and `scripts/probe_evaluation.py`
(ruff line-length fixes, pyrefly cleanup, 1-ULP RMSE tolerance in `self_test()`,
`+inf` rejection test, canonical JSON replay comparison, and copying
`config/reference.yaml` into the isolated P02 scratch workspace). Ran the full
P03 pilot, deterministic freeze/restore verification, isolated P02 validation
reference measurement, and canonical JSON replay while keeping `sealed_inputs`
unopened. Recorded [evaluation findings](../../../findings/evaluation_2026-12-18.md),
[P03_manifest.json](P03_manifest.json), [P03_validation.json](P03_validation.json),
and updated [PROJECT_STATE.md](../../../PROJECT_STATE.md).

---

## 2. Definition of Done

- [x] Freeze separate validation and sealed test arrays with exact counts, stream offsets, hashes and overlap checks. Record any departure from A4.
- [x] Preserve ten slide cases, three Fig. 3 cases and Fig. 4 slices as distinct diagnostics. Include shrinking strike offsets from A1.
- [x] Check metrics using hand-computable errors, ties, missing IDs, failures and empty slices. Replay validation from saved arrays and reconcile all counts.
- [x] Record storage and restore procedure. Keep sealed outcomes closed. Update project state and result, paste the passing gate and link CI.

---

## 3. The gate

Run in an isolated `UV_PROJECT_ENVIRONMENT` per [SETUP.md](../../../SETUP.md)
(avoiding the intermittent macOS hidden `.pth` flag). 31 pytest tests passed in
0.12s; pyrefly reported 0 errors (10 pre-existing/missing-stub warnings).

```text
===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.6s
PASS  ruff format     0.0s
PASS  pyrefly         1.4s
PASS  pytest          4.5s
===============================

All gates passed.
```

Runtime-only (`--no-dev`) verification in a separate clean `UV_PROJECT_ENVIRONMENT`:

```text
$ uv sync --locked --no-dev --quiet
$ uv run --locked --no-dev python scripts/probe_evaluation.py self-test
Metric controls passed: signed errors, nearest rank, ties, status totals, empty slice, bad IDs and missing/nonfinite eligible values
```

CI workflow for this branch:
[Branch CI runs](https://github.com/KieranMalandain/deep-svm/actions/workflows/ci.yml?query=branch%3Aphase0%2FP03-evaluation).

---

## 4. Measurements

Measured at commit `11b7b0b` on macOS arm64, Python 3.11.15, NumPy 2.4.3,
SciPy 1.17.1, QuantLib 1.44.1 (`uv.lock` SHA-256 `93943a5375865233...`,
`config/evaluation.yaml` SHA-256 `f938f73a09dfee38...`,
`scripts/probe_evaluation.py` SHA-256 `a9f14352ad7b6881...`).

| Stage | Wall time | Disk size | Headline / split | Dense-strike / split | Shared branches / pts |
| --- | ---: | ---: | ---: | ---: | --- |
| `pilot` (`8×16`) | 0.035 s | 3.7 MB | 12,928 | 13,952 | 0 / 0 |
| `freeze` (`256×16` + 20 diagnostics) | 0.195 s | 119 MB | 413,696 | 446,464 | 0 / 0 |
| `freeze` restore verify (`data/p03_verify`) | 0.197 s | 119 MB | 413,696 | 446,464 | 0 / 0 |

| Split | Branch seed | Branch offsets considered | Accepted / rejected | Acceptance rate | State seed | Suite SHA-256 |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `validation` | 4817 | `[0, 488)` | 256 / 232 | 0.5246 | 4819 | `ea6d2a4a942d8797...` |
| `sealed_inputs` | 4931 | `[0, 507)` | 256 / 251 | 0.5049 | 4933 | `81852ebb1be800f2...` |
| `figure4` top filtered | 4993 | `[0, 985)` | 512 / 473 | 0.5198 | — | — |

```text
$ uv run --locked python scripts/probe_evaluation.py freeze --store data/p03_frozen --write-evidence
frozen {'validation': {'headline': 413696, 'dense_strike': 446464}, 'sealed_inputs': {'headline': 413696, 'dense_strike': 446464}}; zero split overlap; 0.195s
Tracked freeze manifest written

$ uv run --locked python scripts/probe_evaluation.py freeze --store data/p03_verify
frozen {'validation': {'headline': 413696, 'dense_strike': 446464}, 'sealed_inputs': {'headline': 413696, 'dense_strike': 446464}}; zero split overlap; 0.197s
Tracked freeze manifest verified

$ uv run --locked python scripts/probe_evaluation.py measure-reference --store data/p03_frozen
confirmation: 5 reconciled IDs, 21.95s
validation-headline-v000-s13-x045 [('u', 'accepted', 7.276462764615153e-05), ('delta', 'accepted', 0.0005562173182693253), ('k_gamma', 'accepted', 0.007668460040749281)]
validation-headline-v000-s13-x050 [('u', 'accepted', 1.1438926897699986e-05), ('delta', 'accepted', 5.535075628315678e-05), ('k_gamma', 'accepted', 0.004596645140225508)]
validation-headline-v000-s13-x055 [('u', 'accepted', 6.802763910684906e-06), ('delta', 'accepted', 8.440306868706671e-05), ('k_gamma', 'accepted', 0.000751448622963502)]
validation-headline-v008-s01-x051 [('u', 'unresolved', 0.00012466192991748837), ('delta', 'unresolved', 0.0009253856858785214), ('k_gamma', 'unresolved', 0.1894140033151066)]
validation-headline-v001-s00-x049 [('u', 'accepted', 2.1066079305132046e-06), ('delta', 'accepted', 3.3402460044795745e-05), ('k_gamma', 'accepted', 0.0002846568975070074)]

$ uv run --locked python scripts/probe_evaluation.py replay --store data/p03_frozen
Validation replay ea6d2a4a942d8797d35b9f99c0a715d0a281d1de6b1fca5aa2a9b925de43b31e
u {'requested': 413696, 'eligible': 4, 'scored': 4, 'unrun': 413691, 'failed': 0, 'unresolved': 413692, 'undefined': 0, 'mae': 6.288372600415926e-17, 'rmse': 9.546103061336933e-17, 'p95': 1.8214596497756474e-16, 'max': 1.8214596497756474e-16, 'max_point_id': 'validation-headline-v000-s13-x045'}
delta {'requested': 413696, 'eligible': 4, 'scored': 4, 'unrun': 413691, 'failed': 0, 'unresolved': 413692, 'undefined': 0, 'mae': 6.288713867590168e-05, 'rmse': 9.910170156302957e-05, 'p95': 0.0001951338856098217, 'max': 0.0001951338856098217, 'max_point_id': 'validation-headline-v000-s13-x045'}
k_gamma {'requested': 413696, 'eligible': 4, 'scored': 4, 'unrun': 413691, 'failed': 0, 'unresolved': 413692, 'undefined': 0, 'mae': 0.000993452520192617, 'rmse': 0.0012940547234391044, 'p95': 0.0021064641468795386, 'max': 0.0021064641468795386, 'max_point_id': 'validation-headline-v000-s13-x045'}
```

---

## 5. What was ruled out, and by what evidence

- **Array generation bottleneck:** Full `256×16` validation + sealed test + 20
  diagnostic `.npy` files took 0.195 s (119 MB) and re-verified byte-identically
  in 0.197 s.
- **Full-grid P02 PDE labeling on one CPU:** 5 validation points took 21.95 s
  (~4.4 s/point); labeling all 413,696 validation points with full P02 PDE sweeps
  would take ~21 CPU-days.
- **Cross-split collisions:** Exact branch uniqueness check across all 512
  realized validation + sealed-test branch vectors proved 0 shared branches and
  0 shared physical points.
- **Short-maturity Feller-passing points passing P02 automatically:**
  `validation-headline-v008-s01-x051` passed Feller and lay in-box, yet all three
  outputs remained `unresolved` under P02 spatial budgets (null floors).

---

## 6. Caveats

- **Departures from A4 (documented in findings):** Separate 5D branch + 2D state
  scrambled Sobol streams are used instead of a single 8D Sobol stream; Figure 4
  stores realized Cartesian factors instead of tens of millions of repeated rows;
  Slide 8 and Figure 3 diagnostics use the A7 fallback state `(K=1, nu=0.04, tau=0.25)`
  (Q-01).
- **Reference coverage:** Only 5 validation points were priced via P02 here;
  413,691 remain `unrun` (reconciled as `unresolved`), and `sealed_inputs` was
  never opened or priced. Scaling reference generation for Phase B/C validation
  remains an open design decision.

---

## 7. Observations

- The macOS hidden `_editable_impl_deep_svm.pth` flag recurred in the default
  `.venv` between runs; the isolated `UV_PROJECT_ENVIRONMENT` workaround in
  `docs/SETUP.md` ran cleanly on both dev and `--no-dev` checks.

---

## 8. Questions raised

NONE. Existing `Q-01` and `Q-02` remain open.

---

## 9. Commits

```text
3845792  P03: add evaluation freeze and replay probe with frozen configuration
11b7b0b  P03: copy config/reference.yaml into P02 scratch directory
ae7e3e1  P03: record frozen evaluation manifest and validation reference replay
de46a65  P03: document evaluation freeze findings, A4 departures, and restore procedure
```
*(Plus the final commit adding this result file.)*

## 10. Files changed

```text
 config/evaluation.yaml                                      |  50 ++
 docs/PROJECT_STATE.md                                       |  20 +-
 docs/campaigns/2026-12-phase0/results/P03_manifest.json     | 461 ++++++++++++
 docs/campaigns/2026-12-phase0/results/P03_result.md         | 151 ++++
 docs/campaigns/2026-12-phase0/results/P03_validation.json   | 623 ++++++++++++++++
 docs/findings/evaluation_2026-12-18.md                      | 172 +++++
 scripts/probe_evaluation.py                                 | 815 +++++++++++++++++++++
```
