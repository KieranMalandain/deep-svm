# Project state · 19 December 2026

## Next action

Dispatch **A02** and **A03** in parallel from updated `epic/phase-a` in
separate worktrees. A01 merged at `0f88774` with `PROCEED: YES`.
Follow the [direct integration protocol](campaigns/2026-12-phase-a/04_AGENT_PROTOCOL.md#6-task-integration).

| Item | State | Evidence |
| --- | --- | --- |
| Historical v1.0.0 | Final paper governs. Slides secondary. | [Record audit](findings/record_2026-12-18.md) |
| Phase 0 discovery | Complete and merged to `main` (`213e98c`). `Q-01` and `Q-02` answered. | [Phase 0](campaigns/2026-12-phase0/README.md) |
| Heston core package | A01 implements the schema, Fourier and QuantLib estimates, frozen public inputs and scorecard. | [A01 result](campaigns/2026-12-phase-a/results/A01_result.md) |
| Local environment | Intermittent hidden editable path file on macOS | See below |
| Reference pricing and metrics | Four ordinary P02 cases passed all three checks. Short-maturity Greeks and Feller-failing outputs remain unresolved. Hybrid precision policy locked in Q-02. | [Convergence findings](findings/convergence_2026-12-18.md) |
| Frozen evaluation suites | Validation and sealed test arrays (`256×16×101` headline, `256×16×109` dense-strike) plus 20 diagnostic arrays frozen and deterministically verified with zero overlap. Sealed outcomes remain closed. | [Evaluation findings](findings/evaluation_2026-12-18.md) |
| Phase A (Gate A) | A01 merged. A02 and A03 await dispatch. A04 depends on both. | [Phase A](campaigns/2026-12-phase-a/README.md) |
| Training and compute | Laptop (macOS arm64) for dev/tests/smoke runs; Yale Bouchet HPC (Lu Group, Linux GPU) for Phase B+ training and full results. | [Plan](deepsvm-research-plan.md) |

## Local import failure

Before documentation edits, pytest stopped at tests/conftest.py:22 with
`ModuleNotFoundError: No module named 'deep_svm'`. The editable path was
correct but hidden. Python 3.11.15 site.py skips hidden .pth files. Clearing
the flag restored the import and the flag later returned. Its cause is unknown.
A clean clone worked. [Setup](SETUP.md) gives an isolated uv fallback.

## Open

- Dispatch `A02` (bulk validation reference labeling + stratified PDE audit) and
  `A03` (PyTorch DeepONet Eq. 10, $\mathcal{N}[u]$, samplers, A1 jump gate) in
  parallel from the same verified epic commit.
- Dispatch `A04` (restartable smoke run + Yale Bouchet HPC Slurm template/runbook)
  after `A02` and `A03` merge to clear Gate A.
- Optional non-blocking `A05`: Fig. 3 curve digitization (`Q-01`) and stretched-grid
  PDE stress refinement (`Q-02`).
- Keep `sealed_inputs` closed to model selection until Phase D.
- Keep Phase 0 manifests at the recorded paths for probe replay and frozen
  validation loading. Migrate both consumers before archiving the campaign.
