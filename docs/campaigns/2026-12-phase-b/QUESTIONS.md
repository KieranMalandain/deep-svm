# Questions · Phase B

Append as `Q-B<nn>`: what it blocks, the options, and a proposed default so work does not stall.

## Q-B01 · What B02's evidence means for Q-A01, Q-A02 and the Figure 3 fallback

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
