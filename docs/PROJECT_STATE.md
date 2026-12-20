# Project state · 19 December 2026

## Next action

Dispatch **A04** (restartable Adam + RAR + L-BFGS smoke run, checkpoint
equivalence, cost forecast, Bouchet Slurm runbook). A01, A02 and A03 are merged.
Follow the [direct integration protocol](campaigns/2026-12-phase-a/04_AGENT_PROTOCOL.md#6-task-integration).

| Item | State | Evidence |
| --- | --- | --- |
| Historical v1.0.0 | Final paper governs. Slides secondary. | [Record audit](findings/record_2026-12-18.md) |
| Phase 0 discovery | Complete and merged to `main` (`213e98c`). `Q-01` and `Q-02` answered. | [Phase 0](campaigns/2026-12-phase0/README.md) |
| Heston core package | A01 implements the schema, Fourier and QuantLib estimates, frozen public inputs and scorecard. | [A01 result](campaigns/2026-12-phase-a/results/A01_result.md) |
| Local environment | Intermittent hidden editable path file on macOS | See below |
| Reference pricing and metrics | Four ordinary P02 cases passed all three checks. Short-maturity Greeks and Feller-failing outputs remain unresolved. Hybrid precision policy locked in Q-02. | [Convergence findings](findings/convergence_2026-12-18.md) |
| Frozen evaluation suites | Validation and sealed test arrays (`256×16×101` headline, `256×16×109` dense-strike) plus 20 diagnostic arrays frozen and deterministically verified with zero overlap. Sealed outcomes remain closed. | [Evaluation findings](findings/evaluation_2026-12-18.md) |
| Model and physics | A03 adds `torch==2.16.0` and `matplotlib` in one portable lock (macOS arm64 CPU/MPS, Linux x86_64 CUDA 13 wheels), the Eq. 10 DeepONet, the physical operator and loss, and strict-Feller R/B samplers. Gate A analytic and A1 jump tests pass on random weights. | [Physics gate](findings/physics_gate_2026-12-19.md) |
| Bulk validation labels | A02 labels 865,541 keys (headline 413,696, dense strike 446,464, diagnostics 5,381) with Fourier + QuantLib under one uniform rule: reconciled, zero failures, SHA-256 manifest `d2af7b87…` of 213 files, engine `bece31df…`. Short-maturity Delta/KΓ and strict-Feller outputs stay `unresolved` (Q-A01: keep gates). `u` at τ ≤ 0.05 carries P02's confirm-short floor. 898-point PDE audit published in separate `audit_*` columns. Labels live in ignored `data/a02_labels/`; check with `run.py label-verify`. | [Validation labels](findings/validation_labels_2026-12-19.md), [summary](campaigns/2026-12-phase-a/results/A02_summary.json) |
| Phase A (Gate A) | A01, A02 and A03 merged. A04 ready to dispatch. | [Phase A](campaigns/2026-12-phase-a/README.md) |
| Training and compute | Laptop (macOS arm64) for dev/tests/smoke runs; Yale Bouchet HPC (Lu Group, Linux GPU) for Phase B+ training and full results. | [Plan](deepsvm-research-plan.md) |

## Local import failure

Before documentation edits, pytest stopped at tests/conftest.py:22 with
`ModuleNotFoundError: No module named 'deep_svm'`. The editable path was
correct but hidden. Python 3.11.15 site.py skips hidden .pth files. Clearing
the flag restored the import and the flag later returned. Its cause is unknown.
A clean clone worked. [Setup](SETUP.md) gives an isolated uv fallback.

## Open

- `Q-A02`: revisit the Q-02 floors (audited floors reach 3.7×/2.4×/1.5× for u/Delta/KΓ) before Phase D. KΓ near the strike is not fully explained as PDE error.
- Confirm Bouchet's NVIDIA driver supports CUDA 13 (driver >= 580) before the A04
  Slurm runbook; repeat the A1 jump test on trained (A04 smoke) weights. (CI with torch measured at about 1 minute per job.)
- Dispatch `A04` (restartable smoke run + Yale Bouchet HPC Slurm template/runbook)
  to clear Gate A.
- Optional non-blocking `A05`: Fig. 3 curve digitization (`Q-01`) and stretched-grid
  PDE stress refinement (`Q-02`).
- Keep `sealed_inputs` closed to model selection until Phase D.
- Keep Phase 0 manifests at the recorded paths for probe replay and frozen
  validation loading. Migrate both consumers before archiving the campaign.
