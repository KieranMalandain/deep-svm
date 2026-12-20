STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: PILOT scored; regen exact, A1 holds; ATM structural (c_b), R≈B; ~26 h per Mac run.

<!--
The four lines above are MACHINE-READ by the next agent. Keep them as the first
four lines of the file, one per line, in this order, with these exact key names.
Everything below is for humans.
-->

# B03 — Mac pilot evaluation (seed 17, R and B, PILOT)

| | |
| --- | --- |
| **Branch** | `phase-b/B03-pilot-eval` |
| **Agent / date** | Sonnet 5.5, 2026-12-20 |
| **Wall clock** | about 1 hour including the fix round (budget: 3 hours) |
| **Commits** | 2, listed below |

**Everything here is PILOT**: CPU, float64, seed 17, L-BFGS truncated at 500 of 5,000. It is not the Phase B
baseline and it cannot rank the warps.

---

## 1. What was done

Added `scripts/probe_pilot_eval.py` (stages `collect`, `evals`, `jumps`, `rows`, `residual`, `summarize`, `tables`), which drives the
existing `run.py eval` and `run.py jump-check`, recomputes per-row predictions with the library's own `predict`, and builds
`B03_evidence.json` (180 KB) from `data/b03_eval/` alone. Wrote `docs/findings/mac_pilot_2026-12-20.md` and one line in
`docs/PROJECT_STATE.md`. Nothing in `src/`, configs, seeds, labels, floors, gates or slices changed; the pilot directory was only read;
`sealed_inputs` was never touched.

---

## 2. Definition of Done

- [x] **Scorecards.** All 8 evaluations ran ({R, B} x {`adam_end`, `final`} x {`headline`, `dense_strike`}); `--figure` on the `final`
  checkpoints. Slices `headline`, `atm`, `wings`, `short_positive_time`, `low_variance`, `high_variance`, `fails_feller`, `out_of_box`, `expiry`
  with MAE, RMSE, p95, max for price, Delta (and `_excl_x0`) and KΓ, plus Gamma-shape fields, are in findings section 1.
  Failures are 0 everywhere; empty slices (`fails_feller`, `out_of_box`, `expiry`: 0 requested rows) and ineligible ones
  (`short_positive_time` Delta and KΓ: 0 eligible of 20,705 / 22,345) are listed, not dropped.
- [x] **Regeneration (Gate B condition 1).** The two `final` headline evaluations re-run into `data/b03_eval/regen/`: scorecard JSONs identical
  (largest difference 0.0) for R and B, wall-clock `seconds` and figure path excluded. Same machine only; no other platform compared.
- [x] **A1 jump on trained weights.** `max |J−1|`: R `adam_end` 5.8e-4, R `final` 1.5e-2, B `adam_end` 5.3e-4, B `final` 1.6e-2 (all at eps 1e-2;
  1e-7 gives 5.8e-9, 1.5e-7, 5.3e-9, 1.7e-7). All four are within the A03 tolerance at ratio 0.952 (limit 1).
- [x] **Dense-strike Delta near the strike (Q-A03).** Median e at x = 0: 0.052 (R) and 0.054 (B) at `final`, 0.096 and 0.092 at `adam_end`; at ±1e-7:
  0.552 and 0.448 (R), 0.553 and 0.447 (B) at `final`, summing to 1.000. Contamination half-width w: **">0.05" for all 3,885 complete curves** (205
  short-tau curves are unlabelled, 6 more are partially labelled and not counted), both runs, both stages, so w/sqrt(nu tau) is not resolvable inside |x| <= 0.05 (median sqrt(nu tau) 0.278). The error decays on the scale
  sqrt(nu tau): median e 0.50, 0.48, 0.43, 0.36, 0.17 for |x|/sqrt(nu tau) of 0 to 0.01, 0.01 to 0.1, 0.1 to 0.3, 0.3 to 1, 1 to 3. **Answer: the error spreads
  over a band, it is not confined to x = 0**; the points next to x = 0 are the structural jump (the two sides sum to 1).
- [x] **Paired R vs B (PILOT).** B/R for every slice, output and metric: findings section 1 (all MAE ratios 0.98 to 1.05). Row-matched fractions
  with B smaller (headline grid, `final`): price 0.501, Delta 0.514, KΓ 0.523, with slice splits that point both ways. One truncated seed cannot rank the warps.
- [x] **Training record.** Loss components, validation residual, RAR events (counts, selected rows' x and tau trend) and L-BFGS segment-head losses:
  findings section 6. The loss was still falling at iteration 500 (last segment -14.6% R, -8.4% B; e-fold 237 and 340 iterations over the last five segments).
- [x] **Measured L-BFGS cost.** Closures per iteration 1.102 (R) and 1.098 (B), 1.082 and 1.078 excluding the 10 segment heads; 16.4 s per closure
  under the two-run load (4 threads each); 0.301 s per Adam update; run wall 3.37 h (Adam 0.84, L-BFGS 2.51). Re-forecast, Mac CPU: 5,000 x 1.082 + 20 =
  5,430 closures x 16.41 s = 24.76 h + 0.85 h = **25.6 h**. Bouchet (INFERENCE): A100-class 3.1 to 5.9 h at chunk 2,048 and 0.75 to 1.1 h at chunk 32,768.
  Arithmetic: findings section 7.
- [x] **Material differences.** Report loss "order 1e-5" against 8.6e-5 (R) and 7.1e-5 (B) at 500 of 5,000 iterations, still falling: not material by
  itself. No report baseline exists for price, Delta or KΓ accuracy. The ATM shortfall is **structural** (root cause in findings section 8: the model sits within 6e-4 of the zero-loss solution c_b); other items listed there.
- [x] **Write-up.** This file, the findings doc (leads with what the pilot shows and cannot show) and `B03_evidence.json`, regenerable by
  `scripts/probe_pilot_eval.py summarize` (re-run: byte-identical).
- [x] **Gate.** `uv run python scripts/check.py` green; table below.

---

## 3. The gate

```text
254 passed, 3 deselected, 1 warning in 90.10s (0:01:30)

===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.0s
PASS  ruff format     0.0s
PASS  pyrefly         0.6s
PASS  pytest         91.2s
===============================

All gates passed.
```

---

## 4. Measurements (PILOT)

Headline grid, `final`, R / B (full tables in the findings):

| slice | price MAE | Delta MAE | Delta MAE (excl x0) | KΓ MAE |
| --- | --- | --- | --- | --- |
| headline | 1.088e-2 / 1.085e-2 | 5.04e-2 / 5.03e-2 | 5.04e-2 / 5.02e-2 | 0.272 / 0.271 |
| atm | 9.31e-2 / 9.31e-2 | 0.304 / 0.305 | 0.429 / 0.429 | 1.73 / 1.75 |
| wings | 8.37e-3 / 8.33e-3 | 4.27e-2 / 4.25e-2 | same | 0.227 / 0.225 |
| low_variance | 4.32e-3 / 4.52e-3 | 2.84e-2 / 2.81e-2 | 2.83e-2 / 2.81e-2 | 0.262 / 0.258 |
| high_variance | 1.63e-2 / 1.60e-2 | 6.54e-2 / 6.51e-2 | 6.54e-2 / 6.50e-2 | 0.283 / 0.282 |
| short_positive_time | 6.9e-4 / 6.9e-4 | 0 of 20,705 eligible | 0 eligible | 0 of 20,705 eligible |

Negative Gamma frequency (headline grid): 0.3749 / 0.3749 at `final`, 0.542 / 0.452 at `adam_end`.
ATM time value (|x| <= 0.01): label 0.115, model 0.0098 (both runs). Training loss (whole pool): `adam_end` 6.15e-4 / 7.75e-4, `final` 8.60e-5 / 7.08e-5; validation residual 8.9e-6 / 5.7e-6.

## 5. What was ruled out, and by what evidence

- A defect in the evaluation path: regeneration exact, A1 within tolerance, model by hand equals eval `p_u` to 3.8e-17, label equals `reference.fourier` on the same key (not wing accuracy, which is weak evidence since the wing time value ≈ c_b).
- A warp effect at this depth: every B/R MAE ratio is 0.98 to 1.05 (one truncated seed; not a finding about warps).
- Label error as the source of the ATM shortfall: B02 puts it at about 1e-6 (Delta) and 6e-4 (KΓ), against a 0.09 price error. Undertraining: the pilot is already within 6e-4 of c_b.
- The 2.3 and 6.2 closures-per-iteration branches of the old forecast, for iterations 0 to 500: measured 1.08 to 1.10.

## 6. Caveats

1. **PILOT only.** One seed, CPU, L-BFGS at 10% of its iterations, the loss still falling. Affects every number here as evidence about the converged model.
   Resolved by the full seed-17 run (B05).
2. **The ATM time-value shortfall is STRUCTURAL (Gate B condition 3), not undertraining.** Root cause (independent review, reproduced; findings section 8):
   `payoff()` uses `torch.where`, so the pointwise residual sees only the r·1{x>0} part of N[payoff] and not the (ν/2)δ(x) term; the smooth c_b solving
   c_τ − N[c] = r·1{x>0}, c(0) = 0, meets both boundary targets and has about zero residual, so it is a zero-loss solution of the loss as formulated, while
   the true correction has a kink a smooth net fits only at large residual cost. Measured at x = 0 (41 rows): label 0.111, c_b 0.0098, R final 0.0095; R final
   against c_b mean abs 6.2e-4 (correlation 0.998), B final 6.0e-4 (0.997), R `adam_end` 1.3e-3 (0.925); error against the label stays 0.10. L-BFGS moved the
   model toward c_b, not the label. The full 5,000-iteration Eq. 10 run is expected to reproduce it (plan line 171; plan remedy V2-B, Phase C). Affects: price and
   Delta accuracy at the money for both warps; Phase B's R vs B comparison will compare two models that share this failure.
3. **Closures per iteration beyond iteration 500 and the load behind 16.4 s per closure** are unmeasured; the Mac forecast (25.6 h) and the GPU forecast are
   extrapolations (the GPU one is inference from the A04 model, nothing measured on a GPU). Resolved by B04's long-segment timing.
4. **Dense-strike w is censored** by the grid's |x| <= 0.05 window: it cannot separate "larger than 0.05" from "of order sqrt(nu tau)" (median 0.278). Resolved by a
   wider dense grid, which is outside B03.

---

## 7. Observations

- The scorecard names its all-positive-tau slice `headline`, which collides with the grid name (also in A04's observations).
- **R-only deep-left-wing overshoot, introduced by L-BFGS.** `validation-headline-v097-s14-x000` is x = −2.0 (not an x = 0 row; κ 0.84, θ 0.0134, σ 0.145, ρ −0.07, r 0.075, ν 0.011, τ 0.96, Feller margin 1.5e-3). R `final` prices it 0.122 against a label and boundary target of 0 (R's max Delta error 1.07, KΓ 13.2; B 0.62, 11.1). It is 153 rows at x ≤ −1.5 with price error > 0.01, all on vector v097 (12 states); R `adam_end` max there 0.0026, B `final` 2.2e-4. Sparsely sampled low-θ/σ near-Feller corner: nearest training branch vectors in the unit box are interior 0.068, ATM 0.096, boundary 0.18, left-boundary row (8-d) 0.34. The wing MAE is small; the wing maximum is not.
- Seconds per closure fell about 10% across the pilot (17.4 to 15.8), so the machine load was not constant.
- A resumed pilot would not be bit-identical across thread changes (B01 caveat); this evaluation does not depend on that.

---

## 8. Questions raised

NONE appended to `QUESTIONS.md` (outside this task's allowed files). Proposed for the orchestrator, **Q-B02**: the full baseline runs will reproduce the structural
ATM shortfall (findings section 8). Decide whether to (a) run Phase B as planned, with the shortfall documented as the structural failure, and/or (b) also pilot a V2-B /
δ-source variant early. The decision is Kieran's; no default beyond "run Phase B as planned, since Gate B says proceed even if price accuracy disappoints".

---

## 9. Commits

```text
2072fbb  Add the B03 pilot evaluation driver so the Mac pilot is scored the same way every time
b3c5da4  Record the PILOT evaluation so the first trained-model evidence and the measured L-BFGS cost are on file
c517b13  Fix the B03 write-up after review: the ATM shortfall is structural, and two facts were wrong
(the tip after c517b13 only corrects this list; `git log epic/phase-b..HEAD` is authoritative)
```

## 10. Files changed

```text
docs/PROJECT_STATE.md
docs/campaigns/2026-12-phase-b/results/B03_evidence.json
docs/campaigns/2026-12-phase-b/results/B03_result.md
docs/findings/mac_pilot_2026-12-20.md
scripts/probe_pilot_eval.py
```
