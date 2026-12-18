# Project state · 18 December 2026

## Next action

Review P02's ordinary convergence and unresolved stress results before
dispatching P03. Carry the independent checks forward when freezing reference
values on new queries.

| Item | State | Evidence |
| --- | --- | --- |
| Historical v1.0.0 | Final paper governs. Slides secondary. | [Record audit](findings/record_2026-12-18.md) |
| Scaffold | 31 tests passed in a clean local clone of d63a1ed. Runtime-only imports and demo verified. | [Setup](SETUP.md) |
| Local environment | Intermittent hidden editable path file on macOS | See below |
| Reference pricing and metrics | Four ordinary P02 cases passed all three checks. Short-maturity Greeks and all three Feller-failing outputs remain unresolved. | [Convergence findings](findings/convergence_2026-12-18.md) |
| Research schema | Nine distinct queries, 25 unresolved values and two undefined derivatives. Review pending. | [Spec §4](SPEC.md#4-canonical-schema) |
| Training and evaluation | No code, checkpoints or recovered predictions | [Plan](deepsvm-research-plan.md) |
| CI | Check the current pull request before merge | [Workflow](../.github/workflows/ci.yml) |

## Local import failure

Before documentation edits, pytest stopped at tests/conftest.py:22 with
`ModuleNotFoundError: No module named 'deep_svm'`. The editable path was
correct but hidden. Python 3.11.15 site.py skips hidden .pth files. Clearing
the flag restored the import and the flag later returned. Its cause is unknown.
A clean clone worked. [Setup](SETUP.md) gives an isolated uv fallback.

## Open

- Remeasure u, Delta and KΓ on new queries, including independent PDE spatial
  refinements for the unresolved P02 stress quantities.
- Freeze validation and test draws before any network selection.
- Keep Figure 3 state guesses, batching and network width labelled as assumptions.
  See [questions](campaigns/2026-12-phase0/QUESTIONS.md).
- Obtain review of the real schema and discovery findings before production code.
  Phase 0 alone does not complete the research plan's Gate A.
