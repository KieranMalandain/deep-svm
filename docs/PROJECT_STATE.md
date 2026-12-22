# Project state · 22 December 2026

## Next action

**`v1.0.0` is released** (2026-12-22, `06244d3`): the paper model rebuilt with its errors, not a usable pricer. The
[v1.y campaign](campaigns/2026-12-v1y/README.md) is open on `epic/v1y`: diagnose those errors one change at a time,
as the **[roadmap](ROADMAP.md)** sets out. Architecture changes (v2.y.z) come after.

1. **V2-B passes the seed-17 screen; seeds 29 and 43 decide** (C01; its KΓ pass holds at the last checkpoint only):
   train seeds 29 and 43 (about 14 units; C04 adds their configs).
   [Findings](findings/v2b_production_2026-12.md).
2. The integrated-variance base is merged (C02). Train it on seed 17 in the same Colab session; C05 holds the rules,
   fixed before training.
3. The problem after Heston is scoped (C03). The advice is to start no new physics-only project now, and waits for
   Kieran (`Q-C02`). [Findings](findings/next_problem_2026-12.md).

Gate B closed with the release: Kieran merged PR #8, which proposed freezing run B.

Production runs on a **Colab A100** from a pinned tag, about 37 min and 6 compute units per run. Labels
never leave the Mac, so scoring happens there. Bouchet stays an unreachable option. Open: **Q-B01**
(defaults apply) and **Q-C02**. See the [Phase B record](campaigns/2026-12-phase-b/README.md) and
[GPU runbook](BOUCHET_HPC.md) (filename kept so links do not break).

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
| CUDA hardening and preflight | A06: SIGUSR1 safe-point stop (exit 75) and Slurm requeue, per-process provenance sessions (commit, lock, CUDA stack, GPU, Slurm) incl. `git archive` deploys, dirty-tree guard for `baseline_*`, deterministic CUDA required, OOM record (exit 3), RAR selection hashes, section-aware `checkpoint-diff --mode`, read-only pinned deploy runbook, `run.py preflight` (P0–P10). Everything built and tested on the Mac (CPU, some on MPS and mocks); first run on CUDA was B06C (Colab A100, `v0.3.0rc2`: clean `PREFLIGHT GO`); Bouchet itself is untested. Mac dry run ends `PREFLIGHT MAC-DRY-RUN`. | [Mac verification](findings/preflight_mac_2026-12-20.md), [Colab A100 run](findings/colab_cuda_preflight_2026-12-21.md), [A06 result](campaigns/2026-12-phase-a/results/A06_result.md) |
| Scoring Delta at x = 0 | `Q-A03` answered and implemented in A06: model Delta at x = 0 is the midpoint of its one-sided limits, every Delta slice is also reported `_excl_x0`; KΓ and price unchanged. Scorecards written before A06 charged x = 0 rows the left limit (about ½ error) and are not comparable on slices containing x = 0. | [Mac verification §1](findings/preflight_mac_2026-12-20.md) |
| Phase A (Gate A) | **Closed.** A01–A04 and A06 merged; epic PR #6 merged to `main` (`4db0b16`), tagged `v0.2.0`. | [Phase A](campaigns/2026-12-phase-a/README.md) |
| Training and compute | A04: restartable Adam on plan §3 minibatches (2,048/512/512) + RAR + whole-pool frozen L-BFGS (5,000 iterations, tolerance stops off) in `src/deep_svm/train/`, with `run.py train/eval/jump-check/checkpoint-diff`. Baselines R and B differ only in the x warp; seed 17 with every stream derived from the run seed. The Gate A smoke run resumes bit-identically from every checkpoint kind (CPU, one machine); the A1 unit Delta jump holds on smoke-trained weights; the untrained smoke model scored both validation grids against A02 labels (plumbing only). Full plan size on CPU: 0.19 s per Adam update, 11.2 s per L-BFGS closure, so about 18–97 h per CPU run. GPU forecast (inference): 0.5–5 h at chunk 32,768, 3–32 h at chunk 2,048. Measured on the A100 (B06C): 0.302 s per closure at chunk 65,536, forecast about 36 min per run; B05 measured 37 min and about 6 units. Laptop for dev, smoke and pilots; Colab A100 for Phase B production; Yale Bouchet HPC (Lu Group, Linux GPU) remains an option once reachable. Slurm template and runbook untested on Bouchet. | [Smoke run](findings/smoke_run_2026-12-19.md), [Bouchet runbook](BOUCHET_HPC.md) |

## Local import failure

Before documentation edits, pytest stopped at tests/conftest.py:22 with
`ModuleNotFoundError: No module named 'deep_svm'`. The editable path was
correct but hidden. Python 3.11.15 site.py skips hidden .pth files. Clearing
the flag restored the import and the flag later returned. Its cause is unknown.
A clean clone worked. [Setup](SETUP.md) gives an isolated uv fallback.

## Open

- `Q-B01` (open): what B02's evidence means for the Q-A01 gates, the Q-A02 floors and the Figure 3 slice. Proposed defaults apply: keep both gates, leave floors until Phase D, add the inferred Fig. 3 states as an INFERRED diagnostic slice.
- `Q-A02`: revisit the Q-02 floors (audited floors reach 3.7×/2.4×/1.5× for u/Delta/KΓ) before Phase D. KΓ near the strike is not fully explained as PDE error.
- Bouchet (VPN re-verification pending): its GPU driver is unknown. `run.py preflight` there settles driver >= 580 (the lock installs CUDA 13 torch; Colab's 580.82 works, which resolves review C1 for Colab only), GPU model, flock support, the single `chunk_size`, the L-BFGS segment cost and whether one 250-iteration segment fits the 600 s signal lead. Choose Option A or B of the deploy runbook if Bouchet is used.
- Colab: the `colab` CLI cannot allocate an A100 (upstream issues #292, #282, #273), so runs use a pasted browser notebook. Labels never leave the Mac, so P10 does not run on Colab and checkpoints are scored on the Mac.
- `B02` (merged, `a0f158d`): stretched-grid PDE converges to the Fourier label at all 99 stress points (label error ≲ 1e−6 Delta, ≲ 6e−4 KΓ where measured; PDE error dominates), and all three Figure 3 columns fit with Gamma calibrated per column (ν≈0.042, τ≈0.49, K=1 shared, INFERRED). [Findings](findings/historical_and_stress_2026-12-20.md).
- `B03` (merged, `518cd78`): Mac pilot evaluation (PILOT: seed 17, CPU, L-BFGS cut at 500 of 5,000): final headline scorecards regenerate exactly, A1 holds on trained weights, R and B differ by under 5% on every slice, but ATM price keeps only about a tenth of the label's time value and near-strike Delta is wrong across the whole |x| ≤ 0.05 band. That is STRUCTURAL: the pointwise residual omits the payoff's δ source, so c_b is a smooth, wrong, near-zero-loss solution and B05's full Eq. 10 runs reproduced it (plan Appendix A1). Measured 1.08 closures per iteration and 16.4 s per closure give about 26 h per full Mac run. [Findings](findings/mac_pilot_2026-12-20.md).
- `B04M` (merged, `297b0ee`): `model.base` (`eq10` default, `payoff_signed`, `smooth_payoff` with `model.epsilon`, `black_scholes`) and the `RUNS` launcher. Its four PILOT runs finished and B05M scored them.
- `B05M` (PILOT, merged `b5c91b3`): the four V2 pilots scored against Eq. 10. A smooth base closes the ATM shortfall (time value at x = 0: label 0.120; Eq. 10 0.010, signed control 0.010, V2-A ε 0.1/0.3 0.114/0.122, V2-B 0.119; ATM price MAE 0.093 → 0.0020 for V2-B) but a bare-base control shows the untrained V2-B base already has x = 0 time value 0.128 and trained V2-B is worse than its own base off the money (headline price, Delta, KΓ; true at 500 iterations, see C01); KΓ is 1.12–2.8× Eq. 10's (which is a null KΓ predictor), and the signed head creates wing noise, negative prices and bound breaches; one seed, loss still falling. Q-B03 is answered: one full-length V2-B run, scored in C01 below. [Findings](findings/v2_bases_pilot_2026-12-21.md).
- `B05` (PRODUCTION: seed 17, CUDA-trained on a Colab A100 from `v0.3.0rc3`, evaluated on the Mac CPU; merged `9810b98`): R and B at full length load and regenerate exactly on the Mac (scorecards and decoded plots, also from a clean clone), and no R/B difference is detectable on any slice (B/R MAE 0.987 to 1.042, 0.996 to 1.007 at `final`; both trained models sit close to c_b), but ATM time value is still 0.010 against a label of 0.120 and the model sits close to payoff + c_b, one of many near-zero-loss wrong solutions (mean distance 2.8e-4 R / 2.4e-4 B at x = 0, 3.1e-4 off it; the discounted-bound breaches and the large negative KΓ at the strike follow from c_b): 10× more L-BFGS lowered the loss 3.7 to 5.3× and moved no scorecard mean by more than 6%. The pilot's R-only v097 overshoot is gone; Delta error is still a band; KΓ is 5% worse than predicting 0 at the money. One seed. 37.3 / 37.4 min per run, 12.46 compute units for the session. See `docs/findings/seed17_production_2026-12-21.md`.
- `B14` (seeds 29 and 43, `v0.3.0rc4`): **seed 17 is typical** (headline and at-the-money errors within 0.5%; 8.8% of the
  strike time value), R stays faithful with listed exceptions on all three seeds, and **v1.1 fails** (B within 0.2% of R
  at the money). B fails the loss criterion at seeds 29 and 43. [Findings](findings/seeds_2026-12.md).
- `B13` (roadmap and related work): **an untrained Black–Scholes base with integrated variance beats every model scored before C01 on headline price, Delta and KΓ** (1.11e-3, 4.62e-3, 0.033, against 1.07e-2, 5.02e-2, 0.270 for R and 3.25e-3, 1.01e-2, 0.060 for the bare √ν base). It loses to the smooth-base pilots on at-the-money Delta. Its Heston residual is only the ρ and σ² terms (to 1.4e-15). The idea is published prior art. [Roadmap](ROADMAP.md), [related work](findings/related_work_2026-12.md).
- `C01` (PRODUCTION, one seed: CUDA-trained from `v0.3.0rc4`, Mac-scored): **full-length V2-B passes the seed-17 screen;
  seeds 29 and 43 decide**. Rule 1 holds at `final` only: KΓ fails at all 20 saved checkpoints before it.
  Headline price / Delta / KΓ MAE 6.70e-4 / 3.63e-3 / 0.0582 against 3.25e-3 / 1.01e-2 / 0.0597 for its untrained √ν
  base; time value at x = 0 is 0.998 of the label's. The KΓ margin is narrow, and KΓ fails if only |x| > 0.05 is
  scored. Against the integrated-variance base it wins price and Delta and loses KΓ (0.033). It adds a price error
  of about 6e-4 where the base was exact, and breaks bounds and Gamma sign. Ten times more L-BFGS than the pilot cut
  errors 5 to 7 times. [Findings](findings/v2b_production_2026-12.md).
- `B12` (merged `fdec485`; no training): the four average errors of an independent DeepSVM rebuild (arXiv 2610.19254v1, Table 18) are within about 3% of those of payoff + c_b, with no network (price 0.124 against 0.126, Delta 0.205 against 0.207): **Supported** under the fixed 10% rule, and consistent with a smooth correction that omits most of the strike time value. Other smooth ramps also pass, so it does not identify c_b or the cause. [Findings](findings/external_trap_check_2026-12-21.md).
- `B06C` (merged, `44a8af8`) and `B07` (merged, `7712bcc`): first CUDA run, Colab A100, driver 580.82, torch 2.16.0+cu132. The rc1 run found two bugs (preflight GPU row `TypeError`, inherited `MPLBACKEND`), fixed in B07; **`PREFLIGHT GO` from a clean `v0.3.0rc2` clone**. A full run is about 36 min (0.302 s/closure at chunk 65,536, 1.10 closures/iteration), about 5.7 Colab units. [Findings](findings/colab_cuda_preflight_2026-12-21.md).
- `B11` (merged `80dc337`): run R against the original network curves (seed 17, states INFERRED) is **faithful with listed exceptions**: unit Delta jump, price and Delta curves, peak price error and losses match (the loss match depends on the separate ATM term); the Gamma lobe depths (column 1 fails, columns 2 and 3 state-dependent), Gamma just left of the strike, the deep-OTM error wing, Figure 4's bottom-left map and low-variance concentration, and its printed MSEs do not. [Findings](findings/v1_fidelity_2026-12-21.md).
- Repo location: the checkout sits under `~/Documents`, which syncs to iCloud, so pilot outputs go to `~/deep-svm-runs/`. Kieran plans to move the repo out of `~/Documents` later.
- Keep `sealed_inputs` closed to model selection until Phase D.
- Keep Phase 0 manifests at the recorded paths for probe replay and frozen
  validation loading. Migrate both consumers before archiving the campaign.
