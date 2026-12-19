# Project state · 19 December 2026

## Next action

Phase 0 (`P00`–`P03`) is merged to `main` (`213e98c`) and `epic/phase-a` is
open with [Phase A campaign docs](campaigns/2026-12-phase-a/README.md).
Dispatch **A01** (`phase-a/A01-core-package`) first to retire the template
`demo` scaffold and establish the production Heston schema, reference/evaluation
modules, CLI, and tests; then dispatch **A02** and **A03** in parallel, followed
by **A04** to clear Gate A.

| Item | State | Evidence |
| --- | --- | --- |
| Historical v1.0.0 | Final paper governs. Slides secondary. | [Record audit](findings/record_2026-12-18.md) |
| Phase 0 discovery | Complete and merged to `main` (`213e98c`). `Q-01` and `Q-02` answered. | [Phase 0](campaigns/2026-12-phase0/README.md) |
| Scaffold | 31 tests passed on `main`. Template `demo` still active; scheduled for replacement in `A01`. | [Setup](SETUP.md) |
| Local environment | Intermittent hidden editable path file on macOS | See below |
| Reference pricing and metrics | Four ordinary P02 cases passed all three checks. Short-maturity Greeks and Feller-failing outputs remain unresolved. Hybrid precision policy locked in Q-02. | [Convergence findings](findings/convergence_2026-12-18.md) |
| Frozen evaluation suites | Validation and sealed test arrays (`256×16×101` headline, `256×16×109` dense-strike) plus 20 diagnostic arrays frozen and deterministically verified with zero overlap. Sealed outcomes remain closed. | [Evaluation findings](findings/evaluation_2026-12-18.md) |
| Phase A (Gate A) | Campaign opened on `epic/phase-a`; tasks `A01`–`A05` defined, none dispatched yet. | [Phase A](campaigns/2026-12-phase-a/README.md) |
| Training and compute | Laptop (macOS arm64) for dev/tests/smoke runs; Yale Bouchet HPC (Lu Group, Linux GPU) for Phase B+ training and full results. | [Plan](deepsvm-research-plan.md) |

## Local import failure

Before documentation edits, pytest stopped at tests/conftest.py:22 with
`ModuleNotFoundError: No module named 'deep_svm'`. The editable path was
correct but hidden. Python 3.11.15 site.py skips hidden .pth files. Clearing
the flag restored the import and the flag later returned. Its cause is unknown.
A clean clone worked. [Setup](SETUP.md) gives an isolated uv fallback.

## Open

- Dispatch `A01` on `epic/phase-a` to retire `demo` and promote the Heston
  schema, reference pricer, frozen-split loader, and scorecard into `src/deep_svm/`.
- Dispatch `A02` (bulk validation reference labeling + stratified PDE audit) and
  `A03` (PyTorch DeepONet Eq. 10, $\mathcal{N}[u]$, samplers, A1 jump gate) in
  parallel after `A01` merges.
- Dispatch `A04` (restartable smoke run + Yale Bouchet HPC Slurm template/runbook)
  after `A02` and `A03` merge to clear Gate A.
- Optional non-blocking `A05`: Fig. 3 curve digitization (`Q-01`) and stretched-grid
  PDE stress refinement (`Q-02`).
- Keep `sealed_inputs` closed to model selection until Phase D.
- Archive `docs/campaigns/2026-12-phase0/` once `A01` migrates any referenced
  manifests so `scripts/probe_evaluation.py` is not broken prematurely.
