# Project state · 18 December 2026

## Next action

Review P03's frozen evaluation manifests, diagnostic grids, and validation replay
evidence (`phase0/P03-evaluation`) and merge into `epic/phase0`. Once Phase 0
discovery findings and the proposed schema are reviewed, proceed to Phase 1
(plan Gate A: physical derivative tests and a restartable training smoke run).

| Item | State | Evidence |
| --- | --- | --- |
| Historical v1.0.0 | Final paper governs. Slides secondary. | [Record audit](findings/record_2026-12-18.md) |
| Scaffold | 31 tests passed in a clean local clone of d63a1ed. Runtime-only imports and demo verified. | [Setup](SETUP.md) |
| Local environment | Intermittent hidden editable path file on macOS | See below |
| Reference pricing and metrics | Four ordinary P02 cases passed all three checks. Short-maturity Greeks and all three Feller-failing outputs remain unresolved. | [Convergence findings](findings/convergence_2026-12-18.md) |
| Frozen evaluation suites | Validation and sealed test arrays (`256×16×101` headline, `256×16×109` dense-strike) plus 20 diagnostic arrays frozen and deterministically verified with zero overlap. Five validation points measured via P02 and replayed byte-identically; sealed outcomes remain closed. | [Evaluation findings](findings/evaluation_2026-12-18.md) |
| Research schema | Nine distinct P01 queries, 25 unresolved values and two undefined derivatives. Review pending. | [Spec §4](SPEC.md#4-canonical-schema) |
| Training and evaluation | No model code, checkpoints or recovered predictions | [Plan](deepsvm-research-plan.md) |
| CI | Check the current pull request before merge | [Workflow](../.github/workflows/ci.yml) |

## Local import failure

Before documentation edits, pytest stopped at tests/conftest.py:22 with
`ModuleNotFoundError: No module named 'deep_svm'`. The editable path was
correct but hidden. Python 3.11.15 site.py skips hidden .pth files. Clearing
the flag restored the import and the flag later returned. Its cause is unknown.
A clean clone worked. [Setup](SETUP.md) gives an isolated uv fallback.

## Open

- Remeasure u, Delta and KΓ on new queries, including independent PDE spatial
  refinements for unresolved short-maturity and Feller-failing stress quantities
  (including validation point `validation-headline-v008-s01-x051`).
- Decide the reference labeling strategy at scale for the 413,696 validation
  points (full P02 three-engine sweeps take ~4.4 s/point).
- Keep sealed test inputs (`data/p03_frozen/sealed_inputs/`) closed to model
  selection until Phase D.
- Keep Figure 3 state guesses, batching and network width labelled as assumptions.
  See [questions](campaigns/2026-12-phase0/QUESTIONS.md).
- Obtain review of the real schema and discovery findings before production code.
  Phase 0 alone does not complete the research plan's Gate A.
