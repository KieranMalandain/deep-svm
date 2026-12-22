# Questions · Phase B

Append as `Q-B<nn>`: what it blocks, the options, and a proposed default so work does not stall.

## Q-B01 · What B02's evidence means for Q-A01, Q-A02 and the Figure 3 fallback

**Status: OPEN** (no answer from Kieran yet; the proposed defaults apply until there is one).

**Raised:** 2026-12-20 by the orchestrator. **Blocks:** nothing in Phase B training. It
matters before the Gate B scorecards are frozen (Figure 3 slice) and before Phase D (floors).

**Evidence** (`docs/findings/historical_and_stress_2026-12-20.md`, reviewed):
- At every audit point A02 left unresolved (59 points, including all 46 near-money short-τ
  and Feller-failing ones), a stretched-grid PDE independent of the labels converges to the
  Fourier label. Where measured, label error is at most about 1e-6 in Delta and 6e-4 in KΓ.
  The A02 failures there were uniform-grid PDE error.
- Not covered: about 1k near-money short keys with √(ντ) < 0.013 or τ < 0.0023, the range
  1.2 ≤ |x| ≤ 2, and high ν. 88 of the 99 points stopped at the third grid level.
- Figure 3 (inferred): columns 1–2 fit ν ≈ 0.042, τ ≈ 0.48, K ≈ 1. Column 3 fits
  ν ≈ 0.054, τ ≈ 0.45, K ≈ 1. One shared state fits all three at the noise level. The A7
  fallback (ν 0.04, τ 0.25) fits none of them; the Delta curves alone exclude it.

**Options and proposed defaults:**
1. **Q-A01 gates.** Default: keep both gates for now. The evidence clears the audited points,
   not the gated regimes. Alternative: lift the Feller gate, since validation has no
   Feller-failing keys and B02 covers the Slide 8 and Figure 3 rows, and keep the short-τ gate
   until a run reaches √(ντ) < 0.013.
2. **Q-A02 floors.** Default: leave the floors unchanged until Phase D. Before Phase D, run a
   PDE-confirmation pass stratified by √(ντ), and set the floors from it.
3. **Figure 3 slice.** Default: keep the frozen A7 fallback slice unchanged, since it is the
   frozen evaluation contract, and add the inferred states as an extra diagnostic slice
   labelled INFERRED.

## Q-B02 · The Eq. 10 baseline converges to the wrong at-the-money price

**Status: ANSWERED 2026-12-21.** **Raised:** 2026-12-20 by the orchestrator. **Blocked:** nothing. It decided what runs on the
Mac while Bouchet is unavailable, and whether B05 runs only the planned Eq. 10 pair.

**Evidence** (B03 Mac pilot, seed 17, L-BFGS cut to 500; independent Opus review, reproduced
by the orchestrator; [`docs/findings/mac_pilot_2026-12-20.md`](../../findings/mac_pilot_2026-12-20.md), B03 merged):
- At x = 0 the trained models keep about a tenth of the true time value: label 0.111, model
  0.0095 (mean over 41 headline rows with τ > 0.05). This holds for R and B alike. The
  at-the-money price MAE is 0.093, the same after Adam as after L-BFGS, while the loss fell
  7–11×.
- **The cause is structural, not a code bug.**
  - With u = payoff + c, the true correction solves c_τ − N[c] = r·1{x>0} + (ν/2)δ(x).
  - The payoff's autodiff u_xx is 0, so the pointwise residual sees only the r·1{x>0}
    source.
  - One smooth, wrong solution c_b of that reduced problem has about zero residual and meets both
    boundary targets, so the loss as formulated cannot reject it.
  - The trained models match c_b: mean abs diff 6e-4, correlation ≈ 0.998. L-BFGS moved
    them toward c_b.
  - Ruled out: the evaluation mapping (model by hand = eval to 4e-17), the labels (= Fourier),
    the PDE operator (checked term by term), the input order and units, and the pool
    coverage.
- Research plan A1 (line 171) predicts this: a residual evaluated away from the strike cannot
  certify the price. Phase C's V2-A (smoothed payoff, so its u_xx carries the strike source)
  and V2-B (Black–Scholes base function) are the planned remedies.
- The near-strike Delta band error, R ≈ B, and "contamination half-width > 0.05 everywhere"
  all follow from the same mechanism. The full 5,000-iteration Eq. 10 runs are expected to
  reproduce it.

**Options:**
1. **Run Phase B as planned** (proposed default). The plan says to preserve Eq. 10 for the
   main run, and Gate B says to proceed even if price accuracy disappoints. The shortfall is
   recorded as Gate B condition 3's structural failure, and B05 runs unchanged on Bouchet.
2. **Also pilot V2-A and V2-B on the Mac now** (recommended alongside option 1). The Mac is
   idle until Bouchet is reachable. A B01-sized pilot (seed 17, warp B, L-BFGS 500) takes
   about 3.4 h per run, two at a time. This pulls Phase C pilots forward but does not change
   the frozen Phase B recipe or Gate B. It needs a small, reviewed `src/` change: a base-function
   option, with Eq. 10 the unchanged default.
3. **Change the Phase B recipe** (δ-source term, at-the-money price anchoring). Not
   recommended: it breaks the controlled replication the plan asks for.

**Answer (Kieran, 2026-12-21):** approve the V2 pilots. Phase B runs as planned on Bouchet. On the Mac, B04M adds the base-function option and B05M evaluates the pilots. They run on CPU in float64, because PyTorch MPS has no float64.

**Consequences (2026-12-21).**
- The V2 pilots were built as B04M (merged, `297b0ee`) and launched on the Mac at 11:47 to `~/deep-svm-runs/b04m_pilot/`. B05M evaluated them (merged, `b5c91b3`).
- The full-length Eq. 10 runs did reproduce the shortfall (B05, seed 17), as predicted above.
- "Bouchet" in the answer above is superseded as the platform, not as the decision: Bouchet is still unreachable, so Phase B production runs on a Colab A100 from a pinned tag (B09 driver, then B05). The recipe is unchanged and the Eq. 10 pair is still what Gate B scores. See the [Phase B README](README.md).

## Q-B03 · Carry a smooth base (V2-B) to a full-length CUDA run?

**Status: ANSWERED 2026-12-21.** Kieran: "Sure, add it" (option 1). One full-length V2-B run (seed 17, B warp, `model.base: black_scholes`, otherwise `baseline_b`) on the Colab A100 beside the Eq. 10 pair, judged by the success criterion in option 1. Gate B still scores Eq. 10; the head redesign (option 2) stays Phase C design work. Task: [B10](tasks/B10.md).

**Raised status was: OPEN.** **Raised:** 2026-12-21 by B05M. **Blocks:** nothing in Phase B (the Eq. 10 pair runs as planned). It decides whether a `black_scholes` run is added beside it.

**Evidence** (B05M, PILOT: seed 17, warp B, L-BFGS cut at 500; [`docs/findings/v2_bases_pilot_2026-12-21.md`](../../findings/v2_bases_pilot_2026-12-21.md)):
- At x = 0 the model's time value is 0.0103 (Eq. 10), 0.0102 (signed control), 0.1142 (V2-A ε 0.1), 0.1217 (V2-A ε 0.3) and 0.1185 (V2-B), against a label of 0.1198. ATM price MAE: 0.093, 0.093, 0.0076, 0.0035, 0.0020. The control matches Eq. 10, so the smooth base, not the signed head, is what closes the shortfall.
- Bare-base control: the untrained V2-B base alone has x = 0 time value 0.128 and ATM price MAE 1.4e-2 (Eq. 10: 0.093). Trained V2-B is **worse than its own base** on headline price (4.68e-3 against 3.25e-3), Delta (2.0e-2 against 1.0e-2) and KΓ (0.303 against 0.060); it is better only near the money. V2-A ε 0.3 is the only arm whose training beats its base on headline price.
- Costs against Eq. 10 on the headline grid: KΓ MAE 1.12× (V2-B), 1.99× (ε 0.3), 2.81× (ε 0.1); Eq. 10's KΓ (0.2705) is a null predictor (KΓ ≡ 0 gives 0.2754). Low-variance price 1.5× (V2-B). These costs are signed-head effects: the control (signed head on the payoff base) has them too (KΓ 2.1×).
- Deep wings (|x| ≥ 1.5): Eq. 10's left wing is exact and its right wing has MAE 8.8e-4 (max 1.07e-2); the signed-head arms have MAE 4e-3 to 1e-2 (max 0.02 to 0.1); the bare V2-B base is exact there (8e-6).
- Bounds: Eq. 10 is structurally ≥ max(eˣ − 1, 0) (τ·Softplus ≥ 0); the signed-head arms are not (negative prices on 15–37% of headline rows, 0 for Eq. 10), and every arm, Eq. 10 included, breaks the stricter discounted bound. The bare bases do not breach beyond 1e-3 (smooth ones).
- The V2 runs were still improving at iteration 500; one seed, one warp.

**Options:**
1. **Add a V2-B run as is beside the Eq. 10 pair on the Colab A100** (about 36 min and 7 credits), with "beat the bare BS base off the money" (headline price, Delta, KΓ) as an explicit success criterion alongside ATM accuracy. Gate B still scores Eq. 10; V2-B is a Phase C pull-forward.
2. Keep Phase B to Eq. 10 only; first fix the head, then pilot: a positivity-preserving or bounded head on a smooth base, a smaller or regularised head, or a `reference.deterministic` base. Revisit in Phase C with seeds and ε selection.
3. Add V2-A ε = 0.3 as a second arm (the only arm whose training beats its base on headline price; its KΓ is still worse than its base).

**Proposed default:** option 1, V2-B only, judged by the criterion above; option 2 is the better use of Mac time if the criterion matters more than a quick CUDA data point. Kieran decides.

**Update (B13, 2026-12-21).** The run's criterion stands as fixed: beat the bare √ν base. That bar is no
longer the strongest one. The bare integrated-variance base (`reference.deterministic`, option 2) scores
1.11e-3, 4.62e-3 and 0.033 on headline price, Delta and KΓ. Report V2-B against both. Whether the base
function counts as v1.y or v2 is now Q-B04, not "Phase C".

## Q-B04 · Decisions the roadmap needs

**Status: ANSWERED** (Kieran, 2026-12-21: agrees with all seven defaults). **Raised:** 2026-12-21 by B13.
The reasons are in [`docs/ROADMAP.md`](../../ROADMAP.md) section 6. The proposed defaults are:

1. **Base function: v1.y or v2?** Default: v1.y.
2. **Untrained integrated-variance base as a mandatory baseline?** Default: yes.
3. **Run test D1?** Default: yes, after v1.4, to explain BeTINN's plain DeepONet and give v2 a plain baseline.
4. **If V2-B fails its criterion, go straight to the integrated-variance base (v1.4)?** Default: yes.
5. **The project's claim?** Default: European Heston as a testbed for why physics losses miss a kink. No
   speed, hedging or calibration claim until tested.
6. **Labelled training data?** Default: a separate track.
7. **The v2.0.0 bar?** Default: beat both untrained formulas on headline price, Delta and KΓ: the
   integrated-variance base by half, and the first-order formula.
