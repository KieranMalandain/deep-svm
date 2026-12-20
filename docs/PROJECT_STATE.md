# Project state · 20 December 2026

## Next action

**Gate A is cleared.** A01–A04 are merged on `epic/phase-a` with `PROCEED: YES`
(A02 `YES-WITH-CAVEATS`). Kieran reviews the epic-to-`main` PR. Before the first
Phase B launch, run the Bouchet checks in [the runbook](BOUCHET_HPC.md):
`nvidia-smi` driver >= 580, GPU model, flock support, then a GPU smoke at chunk
sizes 2,048 / 8,192 / 32,768. `Q-A03` (scoring Delta and KΓ at x = 0) awaits Kieran.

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
| Phase A (Gate A) | **Cleared.** A01–A04 merged; epic PR to `main` awaits Kieran. | [Phase A](campaigns/2026-12-phase-a/README.md) |
| Training and compute | A04: restartable Adam on plan §3 minibatches (2,048/512/512) + RAR + whole-pool frozen L-BFGS (5,000 iterations, tolerance stops off) in `src/deep_svm/train/`, with `run.py train/eval/jump-check/checkpoint-diff`. Baselines R and B differ only in the x warp; seed 17 with every stream derived from the run seed. The Gate A smoke run resumes bit-identically from every checkpoint kind (CPU, one machine); the A1 unit Delta jump holds on smoke-trained weights; the untrained smoke model scored both validation grids against A02 labels (plumbing only). Full plan size on CPU: 0.19 s per Adam update, 11.2 s per L-BFGS closure, so about 18–97 h per CPU run. GPU forecast (inference): 0.5–5 h at chunk 32,768, 3–32 h at chunk 2,048. Laptop for dev and smoke; Yale Bouchet HPC (Lu Group, Linux GPU) for Phase B+. Slurm template and runbook untested on Bouchet. | [Smoke run](findings/smoke_run_2026-12-19.md), [Bouchet runbook](BOUCHET_HPC.md) |

## Local import failure

Before documentation edits, pytest stopped at tests/conftest.py:22 with
`ModuleNotFoundError: No module named 'deep_svm'`. The editable path was
correct but hidden. Python 3.11.15 site.py skips hidden .pth files. Clearing
the flag restored the import and the flag later returned. Its cause is unknown.
A clean clone worked. [Setup](SETUP.md) gives an isolated uv fallback.

## Open

- `Q-A02`: revisit the Q-02 floors (audited floors reach 3.7×/2.4×/1.5× for u/Delta/KΓ) before Phase D. KΓ near the strike is not fully explained as PDE error.
- `Q-A03`: how to score Delta and KΓ at exactly x = 0 (4,096 rows per validation grid).
  Decide before any R-vs-B comparison.
- Bouchet: confirm driver >= 580 (lock installs CUDA 13 torch), GPU model and flock
  support; choose one `chunk_size` for R and B; time a long L-BFGS segment
  (measured 1.1–6.2 closures per iteration); run the plan's plateau check in Phase B.
- Optional non-blocking `A05`: Fig. 3 curve digitization (`Q-01`) and stretched-grid
  PDE stress refinement (`Q-02`).
- Keep `sealed_inputs` closed to model selection until Phase D.
- Keep Phase 0 manifests at the recorded paths for probe replay and frozen
  validation loading. Migrate both consumers before archiving the campaign.
