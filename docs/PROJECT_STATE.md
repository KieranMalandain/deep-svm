# Project state · 19 December 2026

## Next action

Review and merge `epic/phase0` into `main` to close Phase 0 (`P00`–`P03` all
`GREEN / PROCEED: YES`). Next campaign is **Phase A** (`epic/phase-a`):
replace the template `demo` scaffold with the approved Heston numerical schema
and production reference/evaluation modules (`A01`), generate bulk validation
reference labels (`A02`), build and verify the PyTorch DeepONet + PDE operator
(`A03`), and run the restartable Gate A smoke run + Yale Bouchet HPC handoff
(`A04`).

| Item | State | Evidence |
| --- | --- | --- |
| Historical v1.0.0 | Final paper governs. Slides secondary. | [Record audit](findings/record_2026-12-18.md) |
| Scaffold | 31 tests passed in clean local clone and CI. Template `demo` still active; scheduled for replacement in Phase A (`A01`). | [Setup](SETUP.md) |
| Local environment | Intermittent hidden editable path file on macOS | See below |
| Reference pricing and metrics | Four ordinary P02 cases passed all three checks. Short-maturity Greeks and all three Feller-failing outputs remain unresolved. Hybrid precision policy locked in Q-02. | [Convergence findings](findings/convergence_2026-12-18.md) |
| Frozen evaluation suites | Validation and sealed test arrays (`256×16×101` headline, `256×16×109` dense-strike) plus 20 diagnostic arrays frozen and deterministically verified with zero overlap. Five validation points measured via P02 and replayed byte-identically; sealed outcomes remain closed. | [Evaluation findings](findings/evaluation_2026-12-18.md) |
| Research schema | Nine distinct P01 queries, 25 unresolved values and two undefined derivatives. Ready for adoption in Phase A (`A01`). | [Spec §4](SPEC.md#4-canonical-schema) |
| Training and compute | No model code yet. Laptop for dev/tests/smoke runs; Yale Bouchet HPC (Lu Group) for GPU training and full results. | [Plan](deepsvm-research-plan.md) |
| CI | Check the `epic/phase0` → `main` pull request before merge | [Workflow](../.github/workflows/ci.yml) |

## Local import failure

Before documentation edits, pytest stopped at tests/conftest.py:22 with
`ModuleNotFoundError: No module named 'deep_svm'`. The editable path was
correct but hidden. Python 3.11.15 site.py skips hidden .pth files. Clearing
the flag restored the import and the flag later returned. Its cause is unknown.
A clean clone worked. [Setup](SETUP.md) gives an isolated uv fallback.

## Open

- Merge `epic/phase0` → `main`, archive `docs/campaigns/2026-12-phase0/`, and
  cut `epic/phase-a` for Gate A (`A01`–`A04`).
- Decouple bulk validation reference labeling (413,696 headline points via fast
  Fourier + QuantLib) from stratified PDE audit checks (`A02`, Q-02).
- Keep sealed test inputs (`data/p03_frozen/sealed_inputs/`) closed to model
  selection until Phase D.
- Optional non-blocking follow-ups (`A05`): (a) digitize Figure 3 dashed curves
  to infer `(nu, tau, K)` alongside the A7 fallback (Q-01); (b) stretched-grid
  PDE refinement for short-maturity and Feller-failing stress regimes (Q-02).
- Keep batching and network width labelled as reconstruction assumptions.
  See [questions](campaigns/2026-12-phase0/QUESTIONS.md).
