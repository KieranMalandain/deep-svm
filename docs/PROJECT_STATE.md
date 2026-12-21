# Project state · 20 December 2026

## Next action

**Gate A is cleared.** A01–A04 are merged on `epic/phase-a` with `PROCEED: YES`
(A02 `YES-WITH-CAVEATS`). Kieran reviews the epic-to-`main` PR. **A06** (on its task branch,
awaiting orchestrator review) makes the first Bouchet session one command and implements the
answered `Q-A03` convention. Bouchet itself is unreachable for several days (VPN re-verification).
When it is back, follow [the runbook](BOUCHET_HPC.md): put one tagged copy on Bouchet (deploy-key
clone or `git archive`, Kieran's choice), `uv sync --locked` once on the login node, then
`run.py preflight` on a typed GPU node. Its last line is `PREFLIGHT GO chunk_size=… gpu=…
forecast_R=… forecast_B=… recommended_time=…` or `PREFLIGHT NO-GO: …`; submit R and B together
only on GO.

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
| CUDA hardening and preflight | A06: SIGUSR1 safe-point stop (exit 75) and Slurm requeue, per-process provenance sessions (commit, lock, CUDA stack, GPU, Slurm) incl. `git archive` deploys, dirty-tree guard for `baseline_*`, deterministic CUDA required, OOM record (exit 3), RAR selection hashes, section-aware `checkpoint-diff --mode`, read-only pinned deploy runbook, `run.py preflight` (P0–P10). Everything built and tested on the Mac (CPU, some on MPS and mocks); **nothing has run on CUDA**. Mac dry run ends `PREFLIGHT MAC-DRY-RUN`. | [Mac verification](findings/preflight_mac_2026-12-20.md), [A06 result](campaigns/2026-12-phase-a/results/A06_result.md) |
| Scoring Delta at x = 0 | `Q-A03` answered and implemented in A06: model Delta at x = 0 is the midpoint of its one-sided limits, every Delta slice is also reported `_excl_x0`; KΓ and price unchanged. Scorecards written before A06 charged x = 0 rows the left limit (about ½ error) and are not comparable on slices containing x = 0. | [Mac verification §1](findings/preflight_mac_2026-12-20.md) |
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
- Bouchet (VPN re-verification pending): `run.py preflight` settles driver >= 580 (lock installs
  CUDA 13 torch; if it fails, review C1's cu126 contingency is a decision, not a workaround), GPU
  model, flock support, the single `chunk_size` for R and B, the long L-BFGS segment cost (Mac range
  1.1–6.2 closures per iteration) and whether one 250-iteration segment fits the 600 s signal lead.
  Then run the plan's plateau check in Phase B. Choose Option A or B of the deploy runbook.
- `A05` done as B02 (on its task branch): stretched-grid PDE converges to the Fourier label at all 99 stress points (label error ≲ 1e−6 Delta, ≲ 6e−4 KΓ where measured; PDE error dominates), and all three Figure 3 columns fit with Gamma calibrated per column (ν≈0.042, τ≈0.49, K=1 shared, INFERRED). [Findings](findings/historical_and_stress_2026-12-20.md).
- `B03` Mac pilot evaluation (PILOT: seed 17, CPU, L-BFGS cut at 500 of 5,000, on its task branch): final headline scorecards regenerate exactly, A1 holds on trained weights, R and B differ by under 5% on every slice, but ATM price keeps only about a tenth of the label's time value and near-strike Delta is wrong across the whole |x| ≤ 0.05 band. That is STRUCTURAL: the pointwise residual omits the payoff's δ source, so the smooth c_b is a zero-loss solution and the full Eq. 10 run is expected to reproduce it (plan line 171, remedy V2-B). Measured 1.08 closures per iteration and 16.4 s per closure give about 26 h per full Mac run. [Findings](findings/mac_pilot_2026-12-20.md).
- `B06C` (AMBER): first CUDA run, Colab A100, driver 580.82, torch 2.16.0+cu132: all preflight checks PASS but NO-GO from a deliberately patched (dirty) clone; two preflight/Colab bugs go to B07; a full run is about 36 min (0.302 s/closure at chunk 65,536, 1.10 closures/iteration), about 5.7 Colab units. [Findings](findings/colab_cuda_preflight_2026-12-21.md).
- Keep `sealed_inputs` closed to model selection until Phase D.
- Keep Phase 0 manifests at the recorded paths for probe replay and frozen
  validation loading. Migrate both consumers before archiving the campaign.
