# Seed-17 production evaluation (R and B, Colab A100) · 2026-12-21

**PRODUCTION (seed 17, CUDA-trained, Mac-evaluated).** Both models were trained on a Colab A100-SXM4-40GB from the
pin `v0.3.0rc3` (`133f772`), with the full recipe (10,000 Adam updates, 20 RAR events, 5,000 L-BFGS iterations),
seed 17. They were scored on the Mac CPU in float64 from the saved checkpoints. This is **one seed**, so it is not a
ranking of the warps and it is the first Gate B evidence, not the whole of it (seeds 29 and 43 follow). Produced by
`scripts/probe_production_eval.py` (B05); the compact numbers are in
`docs/campaigns/2026-12-phase-b/results/B05_evidence.json`. Comparisons "against the pilot" are against the B03 PILOT
(`mac_pilot_2026-12-20.md`: same seed and recipe, Mac CPU, L-BFGS cut at 500 of 5,000). The pilot per-row numbers were
recomputed here from the pilot checkpoints, read in place, and reproduce B03's scorecard MAEs to 2.2e-16 (see "Checks").

Gate B items this feeds: condition 1 (regeneration), 2 (paired R and B by slice, seed 17 only) and 3 (structural versus
empirical).

## What this shows, and what it cannot show

**It shows**

1. **The CUDA-trained checkpoints load and evaluate on the Mac CPU with no change to `src/`**, and the two final
   headline evaluations, re-run with `--figure` into a second directory, give identical scorecards (largest difference
   0.0) and identical plots (decoded pixels, max difference 0.0) for R and for B; a fresh clone of the epic at `553dda4`
   gives the same again. **Gate B condition 1 is met for metrics and plots, on this one machine**; nothing here compares
   platforms.
2. **Ten times more L-BFGS lowered the training loss 3.7 to 5.3 times and left the validation scorecard almost
   unchanged.** Whole-pool loss at `final`: R 1.62e-5 (pilot 8.60e-5), B 1.92e-5 (pilot 7.08e-5). Every slice's MAE
   on the headline grid moved to between 0.942 and 1.008 times its pilot value, and the largest move is a 6% fall in
   B's low-variance price MAE (maxima moved more, see section 6). The loss is a poor proxy for accuracy
   here, as it was in the pilot.
3. **The ATM time-value shortfall is unchanged, and the model still sits on c_b.** At x = 0 (3,891 rows, 256 vectors,
   τ > 0.05) the label's time value averages 0.1198 and the model's 0.0104 (R) and 0.0106 (B), the pilot's 0.0103 and
   0.0103. The model is nearer to the smooth zero-loss solution c_b than the pilot was (mean |model − c_b| 2.8e-4 R
   and 2.4e-4 B against 6.5e-4 and 5.7e-4) and exactly as far from the label (mean |model − label| 0.1093 and 0.1092
   against 0.1094 and 0.1095). c_b is itself close to r·τ/2 (correlation 0.995), so correlation alone is weak evidence;
   the stronger tests are in section 5 (a null proxy, the partial correlation given r·τ, and 280 rows off x = 0, where the model
   tracks c_b to 3.1e-4 against 4.0e-2 from the label). Full-length L-BFGS refines the wrong solution: it does not change
   the shortfall. That is the structural reading B03 gave, and the one B05M's smooth bases tested.
4. **No R-versus-B difference is detectable on seed 17, and none is expected under Eq. 10:** both warps are pinned to the
   same zero-loss c_b, so the loss, not the warp, sets the answer. (Qualifier, 2026-12-21: c_b is not a unique minimiser;
   that both runs sit near it is measured, not implied by the loss. See [B12](external_trap_check_2026-12-21.md).) B/R MAE ratio over every scored slice, output, grid and
   stage spans 0.987 to 1.042 (1.042 is `adam_end` low-variance price; 0.987 `adam_end` high-variance KΓ); at `final` it spans
   0.996 to 1.007; the maxima span 0.984 to 1.011. On the 99-point B02 audit set: price 1.006, Delta 1.002, KΓ 1.000; on the
   802 accepted slide-8 rows: price 0.998, Delta 0.996, KΓ 0.998.
5. **Delta near the strike is a band, not a point, and the A1 jump holds on trained weights.** Median Delta error is 0.0531 (R) and
   0.0529 (B) at x = 0 and 0.55 and 0.45 at the two points either side (they sum to 1.000, the forced jump). The
   contamination half-width is ">0.05" on all 3,885 complete curves, both runs, both stages.
6. **The pilot's R-only deep-left-wing overshoot on vector v097 is gone.** R `final` prices
   `validation-headline-v097-s14-x000` (x = −2) at 1.8e-8 against a label of 0 (pilot 0.1218); rows at x ≤ −1.5 with
   price error above 0.01: 0 for R and for B (pilot R 153, all on v097). R's headline Delta max fell from 1.072 to
   0.625 and KΓ max from 13.2 to 11.4. One pilot and one production run: this cannot say whether the cause was the
   truncated L-BFGS, the platform, or a seed-17 accident of the optimisation path.
7. **The training and cost record is complete:** see "Training record" and "Cost". Per run, 37.3 min (R) and 37.4 min
   (B) on the A100, 1.128 and 1.134 closures per L-BFGS iteration, 0.309 s per closure; the B06C forecast (35.7 min,
   1.10, 0.307) was low by 4% to 5%.

**It cannot show**

- Anything about seeds 29 and 43, so no R-versus-B ranking and no statement about seed-to-seed spread.
- **Gate B condition 4 (freeze B and its suite).** Freezing B is a plan decision (the plan says to proceed even if B
  disappoints, and to retain R as a comparator if B underperforms R). This evidence neither supports nor contradicts it: R and B
  are not separable on seed 17.
- That the ATM shortfall is the *only* thing wrong with Eq. 10, or that a smooth base closes it at full length: B05M's
  smooth-base result is a pilot (500 iterations), and its V2-B run is a separate, later full-length job.
- A bit-for-bit link between the CUDA run and the Mac evaluation. The two platforms differ in kernels and reductions,
  so nothing here asserts bit-equality across them. The agreement it does show is at the metric level: the pilot's and
  production's `adam_end` scorecards agree to three or four digits (negative-Gamma frequency 0.542 and 0.452 in both),
  though the Adam phase ran on different hardware. The A1 `max |J − 1|` at `adam_end` is 5.2603e-4 (B) and 5.8184e-4 (R) in both the
  pilot and production, equal to five digits. (A1 at `final` says nothing about the Mac evaluation: its 0.952 ratio to the tolerance is
  by construction.)
- Short-maturity Delta and KΓ (labels unresolved, Q-A01), strict-Feller failures, out-of-box and expiry rows on the
  validation grids: those slices are empty or ineligible and are listed as such, never dropped.
- Whether a further 5,000 iterations would help. The loss was still falling 3% per 250 iterations at the end, but
  the scorecard did not respond to the last 4,500.

## Checks that the pipeline is trustworthy

- Recomputed per-row MAEs (the library's `predict`) equal the scorecards' on 138 slice and output comparisons
  (largest difference 8.9e-16): 108 for the production checkpoints against this task's scorecards and 30 for the recomputed
  pilot `final` rows against B03's. The production-over-pilot ratios in section 6 use the two scorecard sets; the time-value,
  c_b and bounds comparisons use the recomputed rows.
- The c_b quadrature (16 Gauss–Legendre nodes in √s) agrees with a 48-node rule to 8.6e-10 on the first 20 rows.
- `scripts/probe_production_eval.py summarize` run twice gives byte-identical `B05_evidence.json`.

## 1. Scorecards (8 evaluations)

Slices, metrics and Gamma-shape fields are the ones B03 reported; every table below is from the evidence JSON
(`scorecards`, `paired_scorecards`) and from `probe_production_eval.py tables`. **Empty slices stay visible:** `fails_feller`,
`out_of_box`, `expiry` have 0 requested rows on both validation grids (and `wings` has 0 on the dense-strike grid, which only
has |x| ≤ 0.05). `short_positive_time` has 0 eligible Delta and KΓ rows of 20,705 (headline) and 22,345 (dense-strike): their
labels are unresolved. Failures (rows the model could not score) are 0 everywhere; "unresolved" rows are labels the A02 gates did not accept (for example 85 of 413,696 headline prices) and are not scored. All `final` evaluations used `--figure`.

Headline grid, `final`, R / B (MAE; the full table with RMSE, p95 and max for every slice, both stages and both grids is in
the evidence JSON and the `tables` output):

| slice | price MAE | Delta MAE | Delta MAE (excl x = 0) | KΓ MAE | KΓ max |
|---|---|---|---|---|---|
| headline | 1.065e-2 / 1.066e-2 | 5.02e-2 / 5.02e-2 | 5.02e-2 / 5.01e-2 | 0.2703 / 0.2700 | 11.40 / 11.52 |
| atm (\|x\| ≤ 0.05) | 9.30e-2 / 9.28e-2 | 0.3043 / 0.3044 | 0.4291 / 0.4293 | 1.746 / 1.740 | 11.40 / 11.52 |
| wings | 8.13e-3 / 8.15e-3 | 4.25e-2 / 4.24e-2 | same | 0.2251 / 0.2250 | 6.06 / 6.08 |
| low_variance (ν ≤ 0.04) | 4.23e-3 / 4.26e-3 | 2.81e-2 / 2.81e-2 | 2.80e-2 / 2.80e-2 | 0.2582 / 0.2571 | 11.40 / 11.52 |
| high_variance (ν ≥ 0.30) | 1.59e-2 / 1.59e-2 | 6.51e-2 / 6.50e-2 | 6.50e-2 / 6.50e-2 | 0.2816 / 0.2815 | 3.20 / 3.19 |
| short_positive_time | 6.77e-4 / 6.79e-4 | 0 of 20,705 eligible | 0 eligible | 0 of 20,705 eligible | n/a |

Price max error: 0.2110 (R) and 0.2108 (B), at x = 0 and τ about 0.9 to 1.0 (for example `validation-headline-v026-s08-x050`, error 0.2110
and 0.2108): the largest errors are the same ATM rows that carry the shortfall. Dense-strike grid, `final`: price MAE 9.43e-2 and 9.42e-2,
Delta 0.4542 and 0.4543, KΓ 1.758 and 1.755 (the grid is all within |x| ≤ 0.05).

Gamma shape, headline grid (negative-Gamma count and frequency; max negative KΓ):

| run | stage | negative Gamma | frequency | max negative KΓ | non-convex segments | scorecard `price_violations` |
|---|---|---|---|---|---|---|
| R | `adam_end` | 224,183 | 0.5419 | 0.031 | 219,700 | 99,892 |
| B | `adam_end` | 187,166 | 0.4524 | 0.038 | 184,000 | 74,401 |
| R | `final` | 147,930 | 0.3576 | 3.362 | 141,700 | 133,378 |
| B | `final` | 115,544 | 0.2793 | 3.332 | 110,100 | 147,940 |
| pilot R | `final` | 155,086 | 0.3749 | n/a | n/a | 144,689 |
| pilot B | `final` | 155,102 | 0.3749 | n/a | n/a | 129,893 |

`price_violations` is the scorecard's own discounted lower bound (see "Bounds"). The jump from a 0.03 to a 3.3 worst negative KΓ
between `adam_end` and `final` is the model reaching c_b, whose second derivative jumps at the strike (section 8).

## 2. Regeneration (Gate B condition 1)

The two `final` headline evaluations (R and B) were re-run from the same checkpoints twice over: first scorecards only into
`data/b05_eval/regen/`, then **with `--figure`** into `data/b05_eval/regen_fig/` (stage `regen-figure`). The scorecard JSONs are
**identical** (largest absolute difference 0.0, compared without wall-clock `seconds` and the figure path), and the plots are
identical **by decoded pixels** (`matplotlib.image.imread`, shape 546 × 1430 × 4, max absolute pixel difference 0.0; the file bytes also
match), for both runs. A **clean-clone regeneration** was done too: a fresh clone of the epic at its merge base `553dda4`, a new
environment (`uv sync --locked`), the label and frozen-suite data copied in (they are untracked), and the same two `eval --figure`
commands: scorecards and decoded pixels again identical to the first evaluation, for R and B. So **condition 1 (regenerate baseline
metrics and plots from saved checkpoints) is met on this machine, including from a clean clone.** This is the same machine only. **Training ran on CUDA (Colab A100, torch 2.16.0+cu132) and evaluation on the Mac CPU (float64);
no claim of bit-equality across those platforms is made or implied.** Checkpoint loading needed no `map_location` or `src/` change.

## 3. A1 unit-Delta jump on trained weights

`run.py jump-check`, five seeds, eps 1e-2 down to 1e-7; tolerance is the A03 mean-value bound (ratio ≤ 1 passes):

| checkpoint | max abs(J − 1), eps 1e-2 | eps 1e-7 | max ratio to tolerance | max abs S' |
|---|---|---|---|---|
| R `adam_end` | 5.82e-4 | 5.82e-9 | 0.952 | 0.029 |
| B `adam_end` | 5.26e-4 | 5.26e-9 | 0.952 | 0.027 |
| R `final` | 2.54e-2 | 3.50e-7 | 0.952 | 2.47 |
| B `final` | 2.34e-2 | 2.61e-7 | 0.952 | 2.37 |

All four are within tolerance. The 0.952 ratio is 1/1.05 by construction (B05M, caveat 4), so this check cannot fail and is **not** evidence about the
Mac evaluation; the information is in J − 1 growing with eps and with the smooth slope. The `adam_end` values equal the pilot's to five digits (B 5.2603e-4 in both; R 5.8184e-4
in both), which is the real cross-platform agreement note for the Adam phase. The jump is 1 up to the smooth part's slope, which grew about 85-fold during L-BFGS (0.03 to 2.4) and is
larger than the pilot's 1.6 to 1.8 (pilot `max|J − 1|` 1.5e-2 R and 1.6e-2 B at 1e-2; production 2.5e-2 and 2.3e-2). Per B03 §8 that growth moved the model toward c_b,
not toward the label.

## 4. Dense-strike Delta near the strike (Q-A03)

e(x) = |Δ_model − Δ_label| over |x| ≤ 0.05, 3,885 complete curves (211 short-τ curves are unlabelled or partial and not counted; B03 had
205 + 6):

| run / stage | median e(0) | median e(−1e-7) | median e(+1e-7) | share of curves with e(0) ≥ 0.05 | w > 0.05 | median √(ντ) |
|---|---|---|---|---|---|---|
| R `final` | 0.0531 | 0.5524 | 0.4476 | 0.513 | 3,885 of 3,885 | 0.278 |
| B `final` | 0.0529 | 0.5522 | 0.4478 | 0.513 | 3,885 of 3,885 | 0.278 |
| R `adam_end` | 0.0955 | 0.5955 | 0.4045 | 0.887 | 3,885 of 3,885 | 0.278 |
| B `adam_end` | 0.0916 | 0.5916 | 0.4084 | 0.883 | 3,885 of 3,885 | 0.278 |
| (B03 pilot `final`) | 0.052 and 0.054 | 0.552 and 0.553 | 0.448 and 0.447 | n/a | all | 0.278 |

**Contamination half-width: ">0.05" for every complete curve**, both runs, both stages, so w / √(ντ) is not resolvable inside |x| ≤ 0.05
(the median √(ντ) is 0.278, wider than the window). The error does not decay inside the window; it decays on the scale √(ντ): median e at
|x| / √(ντ) of 0–0.001, 0.001–0.01, 0.01–0.1, 0.1–0.3, 0.3–1, 1–3 is 0.500, 0.498, 0.479, 0.429, 0.353, 0.163 (R `final`; B equal to
3 digits, 0.166 in the last bin), and e ≥ 0.05 holds at every point with x ≠ 0 in every bin (at x = 0 itself e(0) ≥ 0.05 on 51.3% of curves, because the midpoint
convention puts the model's Delta at the average of the two one-sided limits, so the label and model agree on average there). **Answer to the Q-A03 question: the near-strike Delta error
spreads over a band, it is not confined to the x = 0 point.** The two points at ±1e-7 carry the structural jump (the two errors sum to 1.000); the
band is the Delta of the missing time value, scaled by √(ντ). That is now tested rather than inferred: off x = 0 the model tracks payoff + c_b to 3.1e-4 in price on 280 sampled rows (section 5), and c_b's
x-derivative differs from the label's by the same amount the band shows. Nothing changed from the pilot, and the w is censored by the window exactly as B03 said.

## 5. ATM time value and the c_b mechanism (Q-B02, B03 §8)

Time value at x = 0 (model u, label u; payoff = 0 there), headline grid, accepted labels, τ > 0.05:

| model | rows | mean model | mean label | median per vector, model / label | median of row ratio model / label | mean abs error vs label |
|---|---|---|---|---|---|---|
| R `final` | 3,891 | 0.0104 | 0.1198 | 0.0107 / 0.1204 | 0.0709 | 0.1093 |
| B `final` | 3,891 | 0.0106 | 0.1198 | 0.0107 / 0.1204 | 0.0718 | 0.1092 |
| R `adam_end` | 3,891 | 0.0104 | 0.1198 | 0.0104 / 0.1204 | 0.0710 | 0.1094 |
| B `adam_end` | 3,891 | 0.0105 | 0.1198 | 0.0106 / 0.1204 | 0.0719 | 0.1092 |
| pilot R `final` | 3,891 | 0.0103 | 0.1198 | 0.0109 / 0.1204 | 0.0715 | 0.1094 |
| pilot B `final` | 3,891 | 0.0103 | 0.1198 | 0.0102 / 0.1204 | 0.0695 | 0.1095 |

Price error by |x| (R `final`; B equal to 3 digits): label time value 0.115 at |x| ≤ 0.01, 0.054 at 0.1–0.25, 0.0129 at 0.5–1, 0.0101 at 1–2; the model's
is 0.0099, 0.0096, 0.0098, 0.0099. These are averages over both sides of the strike and must not be read as "a flat 0.01": c_b goes to 0 deep out of the money
(x ≤ −0.5: mean 0.0000) and to 1 − e^(−rτ) deep in the money (x in (1.2, 2.01]: c_b 0.0203, need 0.0203), so the two wings average to about 0.01. Price MAE 0.105 at |x| ≤ 0.01 and 3e-4 at |x| 1 to 2.

**Does full-length L-BFGS change the ATM shortfall? No, to the precision measured.** The model's mean time value at x = 0 went from 0.0103 (pilot) to
0.0104 (R) and 0.0106 (B), and its mean error against the label from 0.1094 to 0.1093 (R) and 0.1095 to 0.1092 (B); the shortfall is 91% of the label's time value
in the pilot and in production (median row ratio 0.07). The c_b check, with c_b(0, τ) = r ∫₀^τ (u_x − u)(0, s) ds from the Fourier reference (B03 §8; mean c_b 0.01058 on these rows):

| model | mean model | mean abs(model − c_b) | max abs(model − c_b) | correlation with c_b | mean abs(model − label) |
|---|---|---|---|---|---|
| R `final` | 0.01041 | 2.78e-4 | 3.8e-3 | 0.9994 | 0.1093 |
| B `final` | 0.01056 | 2.35e-4 | 4.4e-3 | 0.9993 | 0.1092 |
| R `adam_end` | 0.01036 | 9.76e-4 | 2.3e-2 | 0.9860 | 0.1094 |
| B `adam_end` | 0.01055 | 9.10e-4 | 2.1e-2 | 0.9881 | 0.1092 |
| pilot R `final` | 0.01031 | 6.48e-4 | 4.8e-3 | 0.9960 | 0.1094 |
| pilot B `final` | 0.01030 | 5.66e-4 | 4.0e-3 | 0.9972 | 0.1095 |

c_b is 0.0106 on average against a label of 0.1198. The model's distance to c_b fell 2.3 (R) and 2.4 (B) times against the pilot's, to about 2.6% (R) and 2.2% (B) of c_b itself, while
its distance to the label did not move. Correlation is weak evidence here, because c_b is itself nearly a function of r·τ. Two null baselines (stage `summarize`, `c_b_null_baselines`):

| model | mean abs(model − c_b) | mean abs(model − r·τ/2) | corr(model, r·τ/2) | partial corr(model, c_b) given r·τ, (r·τ)², r·τ², const |
|---|---|---|---|---|
| R `final` | 2.78e-4 | 6.44e-4 | 0.9946 | **0.947** |
| B `final` | 2.35e-4 | 6.38e-4 | 0.9941 | **0.943** |
| R `adam_end` | 9.76e-4 | **8.95e-4** | 0.9894 | 0.105 |
| B `adam_end` | 9.10e-4 | **7.32e-4** | 0.9928 | 0.020 |
| pilot R `final` | 6.48e-4 | 1.08e-3 | 0.9860 | 0.896 |
| pilot B `final` | 5.66e-4 | 8.92e-4 | 0.9906 | 0.854 |

(corr(c_b, r·τ) = 0.995.) **The claim that the model is closer to c_b than at `adam_end` has to be read with this:** at `adam_end` the crude proxy r·τ/2 is as near the model as c_b is (even nearer), and the partial correlation with c_b is
0.02 to 0.1, so `adam_end` follows the r·τ trend, not c_b's detail. At `final` c_b beats the proxy 2.3 times and the model tracks c_b's variation beyond r·τ (partial correlation 0.94 to 0.95, pilot 0.85 to 0.90): L-BFGS moves the model onto c_b itself.

**Off x = 0 (item "model ≈ payoff + c_b", tested).** 280 accepted headline rows, 40 in each of 7 x bands (seed-0 sample, τ > 0.05, 16-node quadrature of the same c_b formula at the row's x):
mean |R − c_b| 3.1e-4 (correlation 0.9996), mean |B − c_b| 3.2e-4 (0.9994), against mean |model − label| 4.0e-2 (R and B). By band the model's distance to c_b is 1.8e-5 to 4.1e-4, and the label's is 1.2e-1 at x just below 0 down to 1.8e-4 at x > 1.2.
The model is payoff + c_b across the whole x range, not just at the strike.

**The discounted-bound breaches are c_b's own (tested).** For x > 0, c_b = r∫e^(−rs) Q(S_s > K) ds < 1 − e^(−rτ), so payoff + c_b sits below the discounted bound by construction. Breach rates in the same 280 rows (time value below the need):

| x band | rows | c_b | R | B | label | mean label tv | mean c_b | mean need |
|---|---|---|---|---|---|---|---|---|
| (−0.08, 0] binding part | 40 | 0.025 | 0.025 | 0.025 | 0 | 0.1437 | 0.0227 | 0.0135 |
| (0, 0.1] | 40 | 1.000 | 0.925 | 0.925 | 0 | 0.0967 | 0.0126 | 0.0194 |
| (0.1, 0.3] | 40 | 1.000 | 0.975 | 0.975 | 0 | 0.0693 | 0.0159 | 0.0192 |
| (0.3, 0.7] | 40 | 1.000 | 0.800 | 0.750 | 0 | 0.0353 | 0.0195 | 0.0203 |
| (0.7, 1.2] | 40 | 0.975 | 0.600 | 0.725 | 0.025 | 0.0208 | 0.0181 | 0.0182 |
| (1.2, 2.01] | 40 | 0.800 | 0.600 | 0.725 | 0 | 0.0205 | 0.0203 | 0.0203 |
| (−2.01, −0.5] (bound is 0) | 40 | 0.050 | 0 | 0 | 0.050 | 0.0005 | 0.0000 | 0.0000 |

c_b breaches the bound on every row for 0 < x ≤ 0.7 and on most deep in the money; the model follows (at or below c_b's rate where its small errors happen to help); the label breaches essentially nowhere (the 0.025 and 0.05
are shortfalls of 2e-16 to 6e-17: floating-point rounding in a near-zero comparison). **So the breaches are structural, a consequence of the model being payoff + c_b**, not a separate failure. At x = 0 the bound's need is 1 − e^(−rτ)
only to the right; the model's shortfall against it is the label's shortfall in another guise.

## 6. Production against the pilot (the effect of 10× more L-BFGS), `final`

MAE production / pilot (a value below 1 means production is better). Headline grid; the dense-strike grid is within 0.990 and 1.001 on every slice and
output except low-variance KΓ (R 1.026, B 1.013), low-variance price R 1.014 and high-variance KΓ B 1.006:

| slice | R price | R Delta | R KΓ | B price | B Delta | B KΓ |
|---|---|---|---|---|---|---|
| headline | 0.978 | 0.996 | 0.995 | 0.983 | 0.998 | 0.998 |
| atm | 0.999 | 1.001 | 1.008 | 0.997 | 0.999 | 0.997 |
| wings | 0.971 | 0.995 | 0.992 | 0.978 | 0.997 | 0.999 |
| low_variance | 0.979 | 0.991 | 0.987 | 0.942 | 0.997 | 0.996 |
| high_variance | 0.977 | 0.995 | 0.997 | 0.993 | 0.999 | 1.000 |
| short_positive_time | 0.983 | n/a | n/a | 0.987 | n/a | n/a |

**Improved:** price MAE by 2% (R) and 2% (B) on the headline grid, 3% and 2% in the wings, 6% (B) in low variance; R's headline Delta max (1.072 to 0.625) and KΓ max
(13.2 to 11.4); the whole v097 deep-left-wing overshoot (above); negative-Gamma frequency (B 0.375 to 0.279, R 0.375 to 0.358). Training loss 5.3× lower (R) and 3.7× (B) and
validation residual 5.8× and 3.5× lower (8.9e-6 to 1.54e-6 and 5.7e-6 to 1.65e-6).

**Did not improve:** everything at the money: ATM price (0.0931 to 0.0930 R, 0.0931 to 0.0928 B), ATM Delta (0.304), ATM KΓ (1.73 to 1.75 R, worse by 0.8%), the near-strike Delta
band, the max price error (0.2124 to 0.2110), and the time-value shortfall. KΓ max on the dense-strike grid got worse by 6.5% (R) and 7.3% (B). Nothing improved by more than 6%, and
no mean error that matters for Gate B moved at all.

The pilot's `final` and production's iteration-500 L-BFGS head are not the same object, but they are close (loss 8.60e-5 against 9.85e-5 (R) and 7.08e-5 against 7.16e-5 (B)): a
CUDA run and a CPU run reached nearly the same loss at the same point of the schedule.

## 7. Paired R vs B (Gate B condition 2; seed 17 only)

MAE and ratio B/R, `final`, headline grid (from section 1; the maxima ratios are 0.994 to 1.011):

| slice | price R / B (B/R) | Delta R / B (B/R) | KΓ R / B (B/R) |
|---|---|---|---|
| atm | 9.30e-2 / 9.28e-2 (0.998) | 0.3043 / 0.3044 (1.000) | 1.746 / 1.740 (0.996) |
| short_positive_time | 6.77e-4 / 6.79e-4 (1.003) | 0 eligible | 0 eligible |
| low_variance | 4.23e-3 / 4.26e-3 (1.007) | 2.81e-2 / 2.81e-2 (0.999) | 0.2582 / 0.2571 (0.996) |
| high_variance | 1.59e-2 / 1.59e-2 (1.000) | 6.51e-2 / 6.50e-2 (0.999) | 0.2816 / 0.2815 (1.000) |
| wings | 8.13e-3 / 8.15e-3 (1.002) | 4.25e-2 / 4.24e-2 (0.998) | 0.2251 / 0.2250 (1.000) |
| headline | 1.065e-2 / 1.066e-2 (1.001) | 5.02e-2 / 5.02e-2 (0.999) | 0.2703 / 0.2700 (0.999) |

**Stress (two sets).** The scorecard's stress slices (`fails_feller`, `out_of_box`, `expiry`) have 0 requested rows on both validation grids, so stress is scored on two other sets.

*(a) The B02 audit set (99 points).* B02's 99 points are not a sample: 51 are labelled `stress` and 48 `ordinary`, selected for label difficulty (the P02 pilots, near-money audit points and other non-acceptances), and 34 are B02-INCONCLUSIVE for at least one
output. Model against B02's Fourier labels (B02's measured label-error maxima over the 99 are 4.1e-7 in price, 2.9e-5 in Delta and 5.3e-3 in KΓ; the extrapolated-gap maxima are 4.3e-8, 2.8e-6 and 6.0e-4; all far below the model errors). **All 99 lie inside the Table I
box** (0 outside); "Feller-failing" points are outside the *training distribution* (sampling rejects Feller-failing draws, so none is trained on), not outside the box. MAE R / B (B/R), `final`:

| group (points) | price | Delta | KΓ |
|---|---|---|---|
| B02 audit set (99) | 1.415e-2 / 1.424e-2 (1.006) | 0.1784 / 0.1787 (1.002) | 3.082 / 3.082 (1.000) |
| B02 stress (51) | 9.303e-3 / 9.497e-3 (1.021) | 0.1393 / 0.1399 (1.005) | 2.669 / 2.659 (0.996) |
| B02 ordinary (48) | 1.930e-2 / 1.928e-2 (0.999) | 0.2199 / 0.2200 (1.000) | 3.521 / 3.531 (1.003) |
| B02-inconclusive (34) | 9.925e-3 / 1.007e-2 (1.014) | 0.1812 / 0.1814 (1.001) | 2.925 / 2.925 (1.000) |
| feller_failing (30) | 1.001e-2 / 1.034e-2 (1.033) | 0.1206 / 0.1216 (1.009) | 1.775 / 1.760 (0.991) |
| short_near_money (τ ≤ 0.05, \|x\| ≤ 0.2) (37) | 9.378e-3 / 9.378e-3 (1.000) | 0.1568 / 0.1569 (1.001) | 4.554 / 4.557 (1.001) |
| atm (\|x\| ≤ 0.05) (41) | 2.273e-2 / 2.280e-2 (1.003) | 0.2618 / 0.2619 (1.000) | 5.244 / 5.245 (1.000) |

The pilot's values on these points are within 1.5% of production for price and Delta and within 1% for KΓ. The table says how the models behave on these points, not how often.

*(b) The plan §4 stress suite: slide-8 rows (`data/a02_labels/labels/slide8`).* 4,010 rows, of which **802 have accepted labels** (u, Delta and KΓ alike); the other **3,208 are unresolved**, so 80% of this suite cannot be scored. All 802 pass Feller (0 failing) and none has τ = 0. Scored on
the 802 accepted rows, `final`, R / B (B/R):

| output | MAE | max | B smaller (rows) | zero-predictor MAE |
|---|---|---|---|---|
| price | 2.004e-3 / 1.999e-3 (0.998) | 5.34e-2 / 5.31e-2 | 0.668 | n/a |
| Delta | 2.168e-2 / 2.159e-2 (0.996) | 0.553 / 0.547 | 0.771 | n/a |
| KΓ | 0.2541 / 0.2536 (0.998) | 4.72 / 4.59 | 0.670 | 0.2554 |

R and B are again indistinguishable, and KΓ is again at the null predictor (0.995× and 0.993× the zero predictor's 0.2554). **The 3,208 unresolved slide-8 rows are the stress-slice gap for Gate B condition 2** (Q-A01 and Q-B01): the labels needed to score the
slide-8 stress slice at all are what is missing, not model accuracy on it.

**Paired-row fractions** (headline rows matched by key; fraction of rows where B's absolute error is smaller; `final`): price 0.527, Delta 0.550, KΓ 0.560 over all rows; ATM price 0.760 (also B smaller on 80% of vectors), Delta 0.481, KΓ 0.583; low-variance price 0.608, Delta 0.660, KΓ 0.615; high-variance price 0.466, Delta 0.482, KΓ 0.523; wings price 0.520. Median errors are 2.1e-4 (R) and 2.6e-4 (B) for price over all rows, so these fractions
are about differences of order 1e-4, and the means are within 1% of each other. At the money B's price error is smaller on 76% of rows and 80% of vectors, so within this seed B is
systematically (slightly) better there, but the size is negligible: ATM price MAE 9.284e-2 against 9.299e-2, a gap of about 1.5e-4 on errors of 0.093. At `adam_end` the fractions were price 0.624 and Delta 0.528. They point both ways across slices and stages.
**One seed cannot rank the warps, and these numbers do not try.**

The only R-versus-B differences larger than 3% are the Gamma-shape sign count (negative frequency 0.358 R and 0.279 B at `final`, where the pilot gave 0.375 for both), which section 8 shows to be a sign count on numerical noise at |x| > 1, not a model
difference, and the 30-point Feller-failing price MAE (1.033), which is unexplained and unreplicated (see the list below).

**Deep left wing (the v097 revisit).** x ≤ −1.5 (53,237 rows): MAE 5.0e-7 (R), 5.0e-7 (B); max 2.2e-4 and 2.2e-4 (both at `validation-headline-v164-s08-x012`); rows with error above 0.01: 0 and 0. Pilot R: MAE 1.2e-4, max 0.1218, 153 rows (all v097); pilot B: max 2.2e-4. `validation-headline-v097-s14-x000` (x = −2.0): R 1.8e-8, B 3.6e-11, label 0.

## 8. Bounds, and KΓ against the KΓ ≡ 0 reference

Headline grid (413,696 rows), model counts (any breach / beyond 1e-3; largest amount):

| model | u < max(eˣ − 1, 0) | u < max(eˣ − e^(−rτ), 0) (scorecard) | u > eˣ | u < 0 | KΓ < 0 |
|---|---|---|---|---|---|
| R `final` | **0** (structural) | 133,378 / 41,499 (0.0375) | 0 | 0 | 147,930 |
| B `final` | **0** (structural) | 147,940 / 42,698 (0.0384) | 0 | 0 | 115,544 |
| R `adam_end` | 0 | 99,892 / 69,315 (0.0461) | 0 | 0 | 224,183 |
| B `adam_end` | 0 | 74,401 / 54,882 (0.0436) | 0 | 0 | 187,166 |

The spec bound is structurally 0 for Eq. 10: u = payoff + τ·Softplus(·) and Softplus ≥ 0. (The recorded "max amount" of about −1e-17 for `final` is the closest approach to it, not a breach.) The stricter discounted
bound is breached on about a third of rows; the labels breach it nowhere (B05M, and checked on these rows). By region (headline grid): for −rτ < x ≤ 0, 83% (B) and 85% (R) of 4,745 rows, mean 0.010, max 0.038; for x > 0, 70% (B) and 63% (R) of 204,800 rows,
mean 1.4e-3 to 1.6e-3; for x ≤ −rτ (bound is 0) none. The pilot's are the same (83% to 85%; 62% and 69%). **These breaches are structural** (section 5, tested): the model is payoff + c_b, and for x > 0, c_b = r∫e^(−rs) Q(S_s > K) ds < 1 − e^(−rτ), so c_b
itself breaches on every row for 0 < x ≤ 0.7; the model's breach rate tracks c_b's. The dense-strike grid has the same pattern (0 spec breaches, about 270,000 of 446,464 rows on the discounted bound).

**KΓ against the KΓ ≡ 0 reference** (mean |KΓ error| of the model against that of predicting zero, same accepted rows):

| slice | R `final` | B `final` | zero predictor | R / zero | B / zero |
|---|---|---|---|---|---|
| headline | 0.2703 | 0.2700 | 0.2754 | 0.982 | 0.980 |
| atm | 1.746 | 1.740 | 1.665 | **1.049** | **1.045** |
| wings | 0.2251 | 0.2250 | 0.2329 | 0.967 | 0.966 |
| low_variance | 0.2582 | 0.2571 | 0.2614 | 0.988 | 0.983 |
| high_variance | 0.2816 | 0.2815 | 0.2872 | 0.981 | 0.980 |

At `adam_end` the models are worse than zero on the headline grid (1.031 R, 1.021 B); the pilot `final` was 0.986 and 0.982. So the trained models' KΓ is at most 3.4% better than predicting nothing away from the money
and **5% worse than predicting nothing at the money**. Eq. 10's headline KΓ is a null predictor, as B05M found for the pilot.

**The negative-Gamma frequencies and the R/B divergence (resolved).** Sign of the model's KΓ by |x| band, accepted headline rows at `final` (negative fraction; median |KΓ|):

| band | rows | R neg | B neg | median abs KΓ R / B | label median abs KΓ |
|---|---|---|---|---|---|
| \|x\| ≤ 0.05 | 11,673 | 0.634 | 0.628 | 0.125 / 0.126 | n/a |
| 0.05 < \|x\| ≤ 0.5 | 85,602 | 0.489 | 0.481 | 4.7e-2 / 5.0e-2 | n/a |
| 0.5 < \|x\| ≤ 1 | 101,166 | 0.460 | 0.440 | 2.0e-3 / 1.5e-3 | n/a |
| \|x\| > 1 | 194,550 | **0.241** | **0.094** | **1.2e-5 / 1.2e-5** | n/a |

With a threshold of |KΓ| > 1e-3 the divergence disappears: negative among the rows above it, R 72,522 of 166,223 (0.436) and B 71,768 of 154,605 (0.464); at |x| > 1, 333 and 156 rows. About 28,600 of the 32,400 extra negative rows in R are at |x| > 1,
where both models' KΓ is 1e-5, i.e. numerical noise around zero; the frequency difference is a sign count on noise, not a difference in the Gamma shape. (The negative-Gamma frequency itself, 28% to 36%, is the null-predictor effect: KΓ ≈ 0 plus noise.)

**The large negative KΓ rows (resolved).** KΓ < −1 occurs on 266 R and 243 B headline rows, only at x ∈ {0, 0.04, 0.08}, τ from 0.09 to 1.0 and ν from 0.010 to 0.096 (123 and 112 vectors); the worst are s14 states of v213, v137, v167, v097 and v070. At the strike c_b's
second x-derivative jumps by about −2r/ν (the one-sided c_xx of c_b, finite differences with h = 0.002), and the model, being payoff + c_b, inherits a strongly negative KΓ in the smoothed kink:

| vector s14 | r | ν | τ | −2r/ν | measured c_b c_xx jump | c_b KΓ, midpoint | model KΓ at x = 0, R / B | label KΓ |
|---|---|---|---|---|---|---|---|---|
| v213 | 0.068 | 0.0193 | 0.972 | −7.11 | −6.43 | −2.93 | −3.36 / −3.11 | 1.37 |
| v137 | 0.072 | 0.0131 | 0.829 | −10.95 | −8.90 | −4.63 | −2.57 / −3.33 | 1.29 |
| v167 | 0.063 | 0.0229 | 0.878 | −5.53 | −4.76 | −2.45 | −2.68 / −3.25 | 1.04 |
| v097 | 0.075 | 0.0112 | 0.964 | −13.41 | −12.78 | −4.35 | −2.48 / −2.05 | 2.76 |
| v070 | 0.072 | 0.0371 | 0.934 | −3.88 | −4.02 | −1.71 | −2.78 / −2.47 | 1.36 |

The measured jump agrees with −2r/ν to within 19% (4% to 19%; the finite-difference step limits it); the model's KΓ at x = 0 has the same sign and order as c_b's midpoint, not its exact value. This is the reason the worst negative KΓ appears only after L-BFGS has
pulled the model onto c_b (−0.03 at `adam_end`). That the same c_b is what the ATM loss share (87% R, 76% B of the final loss) is about is **inference**, not tested.

## 9. Training record

Loss components, whole pool except `initial` (Adam update 1, a minibatch):

| run | phase | total | interior | boundary | ATM | validation residual |
|---|---|---|---|---|---|---|
| R | initial | 1.255 | 0.540 | 0.1536 | 0.5616 | n/a |
| R | `adam_end` | 6.148e-4 | 1.043e-4 | 4.467e-6 | 5.061e-4 | 8.49e-5 |
| R | `final` | 1.618e-5 | 2.005e-6 | 1.075e-7 | 1.407e-5 | 1.536e-6 |
| B | initial | 1.253 | 0.538 | 0.1536 | 0.5616 | n/a |
| B | `adam_end` | 7.745e-4 | 2.681e-4 | 1.166e-5 | 4.948e-4 | 9.40e-5 |
| B | `final` | 1.916e-5 | 4.416e-6 | 1.968e-7 | 1.454e-5 | 1.645e-6 |

The ATM component is 87% (R) and 76% (B) of the final loss (its mechanism was not examined). Validation residual (first log, step 100): 6.8e-2 (R), 7.1e-2 (B); 1.2e-3 at step 500 (R).

L-BFGS loss at 250-iteration segment heads (every 4th shown; all 21 are in the evidence JSON), whole pool:

| iteration | 0 | 250 | 500 | 1,000 | 2,000 | 3,000 | 4,000 | 4,750 | 5,000 |
|---|---|---|---|---|---|---|---|---|---|
| R | 6.10e-4 | 2.20e-4 | 9.85e-5 | 4.93e-5 | 2.94e-5 | 2.28e-5 | 1.87e-5 | 1.67e-5 | 1.62e-5 |
| B | 7.75e-4 | 1.68e-4 | 7.16e-5 | 4.91e-5 | 3.16e-5 | 2.50e-5 | 2.18e-5 | 1.98e-5 | 1.92e-5 |

All 20 segments decreased the loss in both runs; none stopped early. **The loss was still falling at iteration 5,000:** the last segment fell 3.2% (R) and 3.4% (B), and a fit over the last five segment heads gives an e-fold of 6,800 (R) and 7,900 (B)
iterations (3.6% and 3.1% per 250). If the trend held, 5,000 more iterations would cut the loss to about 48% (R) and 53% (B) of its value: an extrapolation, not a measurement, and the validation scorecard did not respond to the last 4,500 of these iterations.
The first L-BFGS head (6.10e-4 R, 7.75e-4 B) differs from the `adam_end` loss (6.15e-4, 7.75e-4) by 0.8% and 0.1% because L-BFGS uses the expanded boundary pool (`extra_boundary` 2,048, pool boundary rows 4,096) while the whole-pool `adam_end` loss does not. The validation residual at the segment heads falls from 5.3e-5 (R), 1.3e-5 (B) to 1.5e-6 (R) and 1.7e-6 (B), with a plateau near 2e-6 from iteration 2,500 to 4,000 for R.

RAR: 20 events at Adam steps 500 to 10,000, each replacing 20,000 of the 200,000 interior rows from 50,000 candidates (acceptance about 0.52 at the first event). Candidate mean |e| fell from 2.2e-2 to 4.1e-3 (R) and 2.3e-2 to 8.5e-3 (B); the selected rows' mean |e| from 4.8e-2 to 8.9e-3
(R) and 4.9e-2 to 1.6e-2 (B). **Selection trend in x and τ:** selected rows move toward the money. Mean |x| of the selected rows falls from 1.294 to 1.016 (R, pool 1.325 to 1.100) and from 0.608 to 0.454 (B, pool 0.626 to 0.478); the share with |x| ≤ 0.05 rises from 1.4% to 2.9% (R, pool 1.2% to 2.5%) and from 5.4% to 10.0% (B, pool 5.2% to 8.6%).
Mean τ stays at 0.49 to 0.50 throughout, in the selected rows and in the pool. The pool drifts slowly toward the money, more for B. RAR did not remove the ATM shortfall: it is already present at `adam_end`, after all 20 events.

## 10. Cost (A100-SXM4-40GB, driver 580.82, torch 2.16.0+cu132, chunk 65,536)

Measured per run, from `summary.json` and `history.json`; the forecast is B06C's (`B06C_evidence.json`, `forecast_full_run`):

| item | B06C forecast | R measured | B measured |
|---|---|---|---|
| Adam, 10,000 updates | 436 s (0.0436 s/update) | 454.2 s (0.0454 s) | 460.0 s (0.0460 s) |
| L-BFGS, 5,000 iterations | 1,688.5 s (5,000 × 1.10 × 0.307) | 1,744.3 s (5,639 closures) | 1,755.9 s (5,670 closures) |
| closures per iteration | 1.10 | 1.1278 (1.1238 excl. 20 heads) | 1.1340 (1.1300) |
| s per closure | 0.307 | 0.3093 | 0.3097 |
| RAR, 20 events | 0.8 s | 1.1 s (0.057 s/event) | 1.1 s |
| checkpoints (writes) | 17 s | 22.3 s | 22.0 s |
| training elapsed | 2,142 s (35.7 min) | 2,223.4 s (37.1 min) | 2,240.5 s (37.3 min) |
| driver wall (incl. process start) | n/a | 2,235.1 s (37.3 min) | 2,246.8 s (37.4 min) |
| copy to Drive (3.45 GB, sha256-verified) | n/a | 8.5 s | 8.5 s |
| peak GPU / RSS | 6.96 GiB (P7) | 7,131 MB / 1,796 MB | 7,133 MB / 1,776 MB |

Training time exceeded the forecast by 3.8% (R) and 4.6% (B), almost all from closures per iteration (1.10 to 1.13: the first segment needs 1.07 and later ones 1.12 to 1.16, so the B03/B06C figure from the first 250 to 500 iterations
under-reads the rest), and 0.8% from s per closure. Seconds per closure is flat across all 20 segments (0.310 to 0.313). Compute units (supplied by the orchestrator, not measured here): balance 597.14 before and 584.68 after,
**12.46 units** for an 80-minute session (about 3 minutes of setup and sync, then 37.3 and 37.4 minutes of training); at the 9.59 units/h A100 rate, 12.79 would be expected (12.46 is an effective 9.35 units/h, within the rounding of the
80-minute figure). Derived, per run 5.96 (R) and 5.98 (B) units against the 5.7 forecast, +4.6% to +4.9%, and the session 9% over the 11.4 forecast for two runs (setup and sync add the rest). For scale, the B03 re-forecast for a Mac CPU run was 25.6 h (16.4 s per closure
under two-run load), so the A100 is about 41 times faster per run; that Mac figure was itself an extrapolation. B03's Bouchet inference for a GPU run (3.1 to 5.9 h at chunk 2,048, 0.75 to 1.1 h at chunk 32,768) was 5 to 9.5 times and 1.2 to 1.8 times the measured 0.62 h; this run used chunk 65,536 on an A100.

## 11. Structural, empirical and unexplained (Gate B condition 3)

**Structural** (a property of the loss or the model as formulated; replicated on both warps and at 500 and 5,000 iterations; items 1 to 5 now rest on direct tests, section 5 and 8):

1. **The ATM time-value shortfall (the c_b trap).** The model has 8.7% of the label's time value at x = 0 and sits within about 2.5% of c_b (mean |model − c_b| 2.4e-4 to 2.8e-4 against c_b's 0.0106) after 5,000 L-BFGS iterations; the pilot's 500 gave the same shortfall.
   The pointwise residual cannot see the δ(x) source (B03 §8), so c_b is a zero-loss solution. (Qualifier, 2026-12-21: one of many, not the unique minimiser, and only C¹ at the strike; the measured distance to it stands. See [B12](external_trap_check_2026-12-21.md).) Tests: against the r·τ/2 null proxy (c_b beats it 2.3 times at `final`) and by partial correlation given r·τ (0.94 to 0.95 at `final`); the distance to c_b shrank, the distance to the label did not. Also B05M's pilot, where a smooth
   base closes the shortfall. Honest limit: at `adam_end` the proxy is as close as c_b, so "L-BFGS moved the model toward c_b" holds for `final`, not as a description of `adam_end`.
2. **The model is payoff + c_b off x = 0 too.** 280 sampled rows across 7 x bands: mean |R − c_b| 3.1e-4 (corr 0.9996), |B − c_b| 3.2e-4, against |model − label| 4.0e-2.
3. **The forced Delta jump at x = 0 and the Delta band around it.** The A1 jump (J − 1 grows with eps and with the smooth slope; the 0.952 ratio is by construction) and the ±1e-7 errors 0.55 and 0.45 summing to 1.000 are the structural jump. The band (e ≥ 0.05 at every point with x ≠ 0 of |x| ≤ 0.05, decaying on the scale √(ντ); at x = 0 itself
   e(0) ≥ 0.05 on 51.3% of curves, because of the midpoint convention) is the Delta of the missing time value: tested by item 2.
4. **KΓ at the null predictor, 5% worse than it at the money.** Follows from item 2 (the label's KΓ peak lives in the time value the model lacks and c_b has none); the direct KΓ comparison against c_b's is only at the strike (below). The 28% to 36% negative-Gamma frequency is the same effect (KΓ ≈ 0 plus noise; section 8).
5. **The discounted-bound breaches** (a third of rows, up to 0.038): c_b < 1 − e^(−rτ) for x > 0 and c_b breaches on every row for 0 < x ≤ 0.7 (section 5). The spec bound's 0 breaches is structural in the other direction (Softplus ≥ 0).
6. **The large negative KΓ rows** (266 R, 243 B, only at x ∈ {0, 0.04, 0.08}): c_b's second derivative jumps by about −2r/ν at the strike (measured within 19%). That this shares a cause with the ATM loss share (87% R, 76% B of the final loss) is **inference**.

**Empirical** (depends on the run, seed or optimiser path; not a property of the formulation):

7. **The pilot's R-only v097 deep-left-wing overshoot** (0.122 at x = −2). It is absent at full length (0 rows of 53,237 above 0.01 in R and in B). It was a feature of the truncated pilot or of that one path; the cause is not identified (below).
8. **Loss still falling** (3% per 250 iterations at 5,000) with no change in the validation scorecard: empirical, optimiser-limited, irrelevant to the structural failures above.
9. **Production vs pilot: price improved by 2% to 6%** (low-variance, wings): small and empirical.
10. **R vs B negative-Gamma frequency (0.358 against 0.279):** an artefact of counting signs on noise at |x| > 1 (median |KΓ| 1.2e-5); with |KΓ| > 1e-3 it is 0.436 against 0.464. Not a model difference (section 8).

**Unexplained, listed explicitly**

- **Why the v097 overshoot disappeared:** longer L-BFGS, the other platform, or a seed-17 accident of the optimisation path. One pilot and one production run cannot separate them. A rerun of the pilot on the Mac, or a seed-29/43 run, could.
- **How the 30-point Feller-failing price gap (B/R 1.033) arises:** one seed, 30 points of a selected set; probably noise; not tested.
- **Whether the link between c_b's strike kink and the ATM loss share is causal:** inference only.
- **Delta and KΓ at τ < 0.05, and 3,208 of 4,010 slide-8 rows:** the labels are unresolved (Q-A01, Q-B01), so these are unscorable on every slice. That is a gap in the evidence for Gate B condition 2, not an unexplained model error.

## What was ruled out, and by what evidence

- **A defect in the Mac evaluation of CUDA checkpoints:** the checkpoints load with no change; regeneration is exact for scorecards and decoded plots, including from a clean clone; recomputed rows equal the scorecards to 9e-16; and the Adam-phase end state agrees with the pilot's at the metric level
  (A1 `max|J − 1|` at `adam_end` 5.2603e-4 against 5.2603e-4 for B; ATM price MAE 0.0930 and 0.0928; negative-Gamma 0.542 and 0.452). The A1 check at `final` is not part of this evidence: its 0.952 ratio is by construction.
- **Undertraining as the reason for the ATM shortfall:** 5,000 iterations, a 4 to 5 times lower loss, a 2.3 times smaller distance to c_b, and the same shortfall.
- **A warp effect on seed 17:** none is detectable (B/R MAE spans 0.987 to 1.042 over all slices and both stages, 0.996 to 1.007 at `final`; maxima 0.984 to 1.011; paired-row fractions point both ways), and none is expected under Eq. 10, since both warps are pinned to the same zero-loss c_b. This is a statement about
  this evidence, not about the warps in general.
- **The Colab session as a source of difference:** the production and pilot runs have losses within 15% (R) and 1% (B) at iteration 500, and nothing else shows a platform effect. The one place the platform could matter, the v097 rows, is what this cannot separate.
- **Label error as a source of the ATM shortfall:** B02's measured label-error maxima (4.1e-7 price, 2.9e-5 Delta, 5.3e-3 KΓ over its 99 points; about 1e-6 Delta and 6e-4 KΓ as extrapolated gaps) against a 0.09 price error.

## Per-seed template (seeds 29 and 43)

Repeat these steps, with the production directory of the seed and a labelled directory under `data/`; compare each result against the seed-17 numbers above, and keep the PRODUCTION (seed N, CUDA-trained, Mac-evaluated) label.

1. `collect`, `evals` (8 evaluations, `--figure` on `final`), `jumps`, `rows`, `pilot-rows` if a pilot exists, then `extras` and `summarize`, `tables` (the script is seed-agnostic except for its `--prod-dir`; copy it with a new `EVAL`/`EVIDENCE` pair, as this one copied B03's).
2. **Gate B condition 1:** `regen-figure` (the two `final` headline evaluations re-run with `--figure`); compare the scorecards and the decoded pixels, not file bytes; and one clean-clone regeneration at the merge base.
3. **Gate B condition 2:** the B/R table for ATM, short-τ, low-variance, high-variance, wings and headline, the paired-row fractions, and the stress slices: the slide-8 accepted rows (`data/a02_labels/labels/slide8`, 802 of 4,010) for R and B at `final`, plus the B02 audit set, reported as such.
4. **c_b checks:** x = 0 time value against the label, c_b, and the r·τ/2 null proxy with the partial correlation given r·τ, (r·τ)², r·τ², constant; and the 280-row off-x = 0 sample (40 per band, seed 0) with breach rates by band for c_b, R, B and the label.
5. **Bounds and Gamma:** spec and discounted bounds; KΓ against the KΓ ≡ 0 reference; negative-Gamma by |x| band and with |KΓ| > 1e-3; the KΓ < −1 rows with the −2r/ν jump table.
6. **Training and cost:** loss components, segment heads, whether the loss is still falling, closures per iteration, s per closure, copy time, compute units.
7. **Read the unexplained list again** (v097 on seeds 29 and 43; whether any R/B difference shows beyond sign counts on noise).

## Reproduce

```bash
PROD=~/deep-svm-runs/colab/v0.3.0rc3      # baseline_r/ and baseline_b/, read-only (MANIFEST.json verified: 144 files)
PILOT=/path/to/main/data/b01_pilot        # R/ and B/, read-only
for s in collect evals jumps rows; do
    uv run python scripts/probe_production_eval.py $s --prod-dir $PROD
done
uv run python scripts/probe_production_eval.py pilot-rows --pilot-dir $PILOT
uv run python scripts/probe_production_eval.py extras --prod-dir $PROD --pilot-dir $PILOT
uv run python scripts/probe_production_eval.py regen-figure --prod-dir $PROD
uv run python scripts/probe_production_eval.py summarize   # writes B05_evidence.json
uv run python scripts/probe_production_eval.py tables      # the markdown tables used above
```

**Evidence size caveat:** `B05_evidence.json` is 217 KB, over the task's about-200 KB budget; the extra tests (null baselines, off-x = 0 sample, slide-8, regeneration, Gamma by band) added about 11 KB, and the per-x curves at `adam_end` were dropped to limit it. The clean-clone regeneration has no stage in the script: it is the `git clone`, `git checkout 553dda4`, `uv sync --locked`, data copy and the two `eval --figure` commands described in section 2.

Raw outputs are under `data/b05_eval/` (gitignored, about 190 MB: scorecards, figures, per-row parquet). `labels` and `frozen` inputs are copies of `data/a02_labels` and `data/p03_frozen`. `sealed_inputs` was never opened.
