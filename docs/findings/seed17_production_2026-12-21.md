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
   headline scorecards, re-run into a second directory, are identical to the first (largest difference 0.0) for R and
   for B. That is one machine; nothing here compares platforms.
2. **Ten times more L-BFGS lowered the training loss 3.7 to 5.3 times and left the validation scorecard almost
   unchanged.** Whole-pool loss at `final`: R 1.62e-5 (pilot 8.60e-5), B 1.92e-5 (pilot 7.08e-5). Every slice's MAE
   on the headline grid moved to between 0.942 and 1.008 times its pilot value, and the largest move is a 6% fall in
   B's low-variance price MAE (maxima moved more, see section 6). The loss is a poor proxy for accuracy
   here, as it was in the pilot.
3. **The ATM time-value shortfall is unchanged, and the model still sits on c_b.** At x = 0 (3,891 rows, 256 vectors,
   τ > 0.05) the label's time value averages 0.1198 and the model's 0.0104 (R) and 0.0106 (B), the pilot's 0.0103 and
   0.0103. The model is **closer** to the smooth zero-loss solution c_b than the pilot was (mean |model − c_b| 2.8e-4 R
   and 2.4e-4 B against 6.5e-4 and 5.7e-4; correlation 0.9994 and 0.9993 against 0.996 and 0.997) and exactly as far from the label (mean
   |model − label| 0.1093 and 0.1092 against 0.1094 and 0.1095). So full-length L-BFGS refines the wrong solution: it
   does not change the shortfall. That is the structural reading B03 gave, and the one B05M's smooth bases tested.
4. **R and B are indistinguishable at this depth on seed 17.** B/R MAE ratio on the headline grid at `final`: price
   0.998 to 1.007 over the ATM, low-variance, high-variance, wings and short-τ slices, Delta 0.998 to 1.000, KΓ 0.996
   to 1.000. On the 99 B02 stress points: price 1.006, Delta 1.002, KΓ 1.000.
5. **Delta near the strike is a band, not a point, and the A1 jump holds.** Median Delta error is 0.0531 (R) and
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
- That the ATM shortfall is the *only* thing wrong with Eq. 10, or that a smooth base closes it at full length: B05M's
  smooth-base result is a pilot (500 iterations), and its V2-B run is a separate, later full-length job.
- A bit-for-bit link between the CUDA run and the Mac evaluation. The two platforms differ in kernels and reductions,
  so nothing here asserts bit-equality across them. The agreement it does show is at the metric level: the pilot's and
  production's `adam_end` scorecards agree to three or four digits (negative-Gamma frequency 0.542 and 0.452 in both),
  though the Adam phase ran on different hardware.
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
between `adam_end` and `final` is L-BFGS creating a few large negative-curvature rows; the location was not examined.

## 2. Regeneration (Gate B condition 1)

The two `final` headline scorecards (R and B) were re-run from the same checkpoints into `data/b05_eval/regen/`. The JSONs are
**identical** (largest absolute difference 0.0, compared without wall-clock `seconds` and the figure path), for both runs.
This is the same machine only. **Training ran on CUDA (Colab A100, torch 2.16.0+cu132) and evaluation on the Mac CPU (float64);
no claim of bit-equality across those platforms is made or implied.** Checkpoint loading needed no `map_location` or `src/` change.

## 3. A1 unit-Delta jump on trained weights

`run.py jump-check`, five seeds, eps 1e-2 down to 1e-7; tolerance is the A03 mean-value bound (ratio ≤ 1 passes):

| checkpoint | max abs(J − 1), eps 1e-2 | eps 1e-7 | max ratio to tolerance | max abs S' |
|---|---|---|---|---|
| R `adam_end` | 5.82e-4 | 5.82e-9 | 0.952 | 0.029 |
| B `adam_end` | 5.26e-4 | 5.26e-9 | 0.952 | 0.027 |
| R `final` | 2.54e-2 | 3.50e-7 | 0.952 | 2.47 |
| B `final` | 2.34e-2 | 2.61e-7 | 0.952 | 2.37 |

All four are within tolerance. The jump is 1 up to the smooth part's slope, which grew about 85-fold during L-BFGS (0.03 to 2.4) and is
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
3 digits, 0.166 in the last bin), and e ≥ 0.05 holds at every point in every bin. **Answer to the Q-A03 question: the near-strike Delta error
spreads over a band, it is not confined to the x = 0 point.** The two points at ±1e-7 carry the structural jump (the two errors sum to 1.000); the
band is the Delta of the missing time value, scaled by √(ντ). That second step is an inference from the c_b result, not a separate test. Nothing
changed from the pilot, and the w is censored by the window exactly as B03 said.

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
is 0.0099, 0.0096, 0.0098, 0.0099: **about 0.01 everywhere.** Price MAE 0.105 at |x| ≤ 0.01 and 3e-4 at |x| 1 to 2.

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

c_b is 0.0106 on average against a label of 0.1198. Over the full 5,000 iterations the model's distance to c_b fell 2.3 (R) and 2.4 (B) times against the pilot's and 3.5 and 3.9 times
against its own `adam_end`, to about 2.6% (R) and 2.2% (B) of c_b itself; its distance to the label did not move. **The model still sits on c_b**: that is the
zero-loss solution of the loss as formulated (B03 §8, from an independent review). This task measured the agreement, it did not re-derive the mechanism.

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

**Stress.** The scorecard's stress slices (`fails_feller`, `out_of_box`, `expiry`) have 0 requested rows on both grids, so the stress comparison uses what B02 produced:
the 99 stress points (Feller-failing, short-τ near-money and audit non-acceptances), model against the Fourier labels (B02 shows the label error is at most 4e-8 in price, 3e-6 in Delta and 6e-4 in KΓ where measured).
MAE R / B (B/R), `final`:

| group (points) | price | Delta | KΓ |
|---|---|---|---|
| all (99) | 1.415e-2 / 1.424e-2 (1.006) | 0.1784 / 0.1787 (1.002) | 3.082 / 3.082 (1.000) |
| feller_failing (30) | 1.001e-2 / 1.034e-2 (1.033) | 0.1206 / 0.1216 (1.009) | 1.775 / 1.759 (0.991) |
| short_near_money (τ ≤ 0.05, \|x\| ≤ 0.2) (37) | 9.378e-3 / 9.378e-3 (1.000) | 0.1568 / 0.1569 (1.001) | 4.554 / 4.557 (1.001) |
| atm (\|x\| ≤ 0.05) (41) | 2.273e-2 / 2.280e-2 (1.003) | 0.2618 / 0.2619 (1.000) | 5.244 / 5.245 (1.000) |

The pilot's values on these points are within 1.5% of production for price and Delta, and within 1% for KΓ. These 99 points are not a sample (B02 chose them to stress the labels), and Feller-failing
points are partly extrapolation outside the training box; the table says how the models behave there, not how often. A scorecard-grade stress slice (Q-B01) remains open.

**Paired-row fractions** (headline rows matched by key; fraction of rows where B's absolute error is smaller; `final`): price 0.527, Delta 0.550, KΓ 0.560 over all rows; ATM price 0.760, Delta 0.481,
KΓ 0.583; low-variance price 0.608, Delta 0.660, KΓ 0.615; high-variance price 0.466, Delta 0.482, KΓ 0.523; wings price 0.520. Median errors are 2.1e-4 (R) and 2.6e-4 (B) for price over all rows, so these fractions
are about differences of order 1e-4, and the means are within 1% of each other. At `adam_end` the fractions were price 0.624 and Delta 0.528. They point both ways across slices and stages.
**One seed cannot rank the warps, and these numbers do not try.**

The only R-versus-B differences larger than 3% are in the Gamma shape (negative frequency 0.358 R and 0.279 B at `final`, where the pilot gave 0.375 for both) and in the 99-point Feller-failing price MAE (1.033). Both are
unexplained and unreplicated (see the list below).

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
bound is breached on about a third of rows; the labels breach it nowhere (B05M, and checked on these rows). The breaches sit where the bound binds and the model's flat time value of 0.01 falls short of the 1 − e^(−rτ) it needs:
for −rτ < x ≤ 0, 83% (B) and 85% (R) of 4,745 rows, mean 0.010, max 0.038; for x > 0, 70% (B) and 63% (R) of 204,800 rows, mean 1.4e-3 to 1.6e-3; for x ≤ −rτ (bound is 0) none. The pilot's are the same
(83 to 85%; 62% and 69%). This is the c_b trap showing up in a second place; it was not tested separately. The dense-strike grid has the same pattern (0 spec breaches, about 270,000 of 446,464 rows on the discounted bound).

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
The first L-BFGS head (6.10e-4 R, 7.75e-4 B) differs from the `adam_end` loss (6.15e-4, 7.75e-4) by 0.8% and 0.1%; likely the expanded boundary set L-BFGS uses, not checked. The validation residual at the segment heads falls from 5.3e-5 (R), 1.3e-5 (B) to 1.5e-6 (R) and 1.7e-6 (B), with a plateau near 2e-6 from iteration 2,500 to 4,000 for R.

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

**Structural** (a property of the loss or the model as formulated; replicated on both warps and at 500 and 5,000 iterations):

1. **The ATM time-value shortfall (the c_b trap).** The model has 8.7% of the label's time value at x = 0 and sits within about 2.5% of c_b (mean |model − c_b| 2.4e-4 to 2.8e-4 against c_b's 0.0106, correlation 0.999), after 5,000 L-BFGS iterations; the
   pilot's 500 gave the same shortfall. The pointwise residual cannot see the δ(x) source (B03 §8), so c_b is a zero-loss solution. Evidence here: the distance to c_b shrank, the distance to the label did not. Evidence elsewhere: B05M's pilot, where a smooth base (the loss unchanged)
   closes the shortfall. Consequences that share this cause by inference: the ATM price and Delta errors; the largest price errors (ATM, τ about 0.9 to 1, 0.211).
2. **The forced Delta jump at x = 0.** A1 jump holds (ratio 0.952 at all four checkpoints, J = 1 up to the smooth slope), and the two points either side of x = 0 carry 0.55 and 0.45 of error, summing to 1.000. Structural by construction of Eq. 10's payoff base: at τ > 0 the label's Delta is continuous.
3. **The spread of Delta error over a band** (e ≥ 0.05 at every point of |x| ≤ 0.05, decaying on the scale √(ντ)). Structural by inference: it is the Delta of the missing time value. Not tested on its own.
4. **KΓ at the null predictor, and 5% worse than it at the money.** Inference from item 1 (the label's KΓ peak lives in the time value the model lacks); not tested on its own. The negative-Gamma fraction (28 to 36%) is the same effect: with KΓ about 0 the sign is a coin of the model's noise.
5. **Discounted-bound breaches** (a third of rows, up to 0.038), concentrated where 1 − e^(−rτ) exceeds the model's flat 0.01 time value. Inference from item 1; the label breaches none. The spec bound's 0 breaches is structural in the opposite direction (Softplus ≥ 0).

**Empirical** (depends on the run, seed or optimiser path; not a property of the formulation):

6. **The pilot's R-only v097 deep-left-wing overshoot** (0.122 at x = −2). It is absent at full length (0 rows of 53,237 above 0.01 in R and in B). It was a feature of the truncated pilot or of that one path; the cause is not identified (see below).
7. **Loss still falling** (3% per 250 iterations at 5,000) with no change in the validation scorecard: empirical, optimiser-limited, and irrelevant to the structural failures above.
8. **Negative-Gamma frequency differs between R (0.358) and B (0.279)** at `final`, while the pilot had 0.375 for both and `adam_end` differs in both (0.542 and 0.452 in both platforms). One seed; the difference could be seed, warp, or path.
9. **Production vs pilot: price improved by 2% to 6%** (low-variance, wings), also empirical and small.

**Unexplained, listed explicitly**

- **Why the v097 overshoot disappeared:** longer L-BFGS, the other platform, or a seed-17 accident of the optimisation path. One pilot and one production run cannot separate them. A rerun of the pilot on the Mac, or a seed-29/43 run, could.
- **Why R's and B's negative-Gamma frequencies diverge at `final`:** unexplained and unreplicated.
- **The size of the new large negative KΓ rows at `final`** (max −3.36 and −3.33 against −0.03 at `adam_end`): L-BFGS creates them; their location was not examined.
- **Whether the discounted-bound breaches are fully explained by the flat time value:** the pattern fits it, but this was not tested (for example by removing c_b from the model).
- **Delta and KΓ at τ < 0.05:** the labels are unresolved (Q-A01), so these are unscorable on every slice, not unexplained errors.
- **How the 99-point Feller-failing price gap (B/R 1.033) arises:** 30 points, one seed; probably noise, not tested.

## What was ruled out, and by what evidence

- **A defect in the Mac evaluation of CUDA checkpoints:** the checkpoints load with no change, regeneration is exact, A1 holds, recomputed rows equal the scorecards to 9e-16, and the pilot and production `adam_end` states give the same
  scorecards to 3 to 4 digits.
- **Undertraining as the reason for the ATM shortfall:** 5,000 iterations, a 5× lower loss, a 2.3× smaller distance to c_b, and the same shortfall. Not supported.
- **A warp effect at this depth (seed 17):** every B/R MAE ratio is within 0.942 and 1.011 over all scored slices, both grids, both stages; the paired-row fractions point both ways.
- **The Colab session as a source of difference:** the production run at iteration 500 and the pilot at iteration 500 have losses within 15% (R) and 1% (B), and every other number here has no sign of a platform effect. The one place where the platform
  could matter, the v097 rows, is exactly what this cannot separate.
- **Label error as a source of the ATM shortfall:** B02, about 1e-6 in Delta and 6e-4 in KΓ against a 0.09 price error.

## Reproduce

```bash
PROD=~/deep-svm-runs/colab/v0.3.0rc3      # baseline_r/ and baseline_b/, read-only (MANIFEST.json verified: 144 files)
PILOT=/path/to/main/data/b01_pilot        # R/ and B/, read-only
for s in collect evals jumps rows; do
    uv run python scripts/probe_production_eval.py $s --prod-dir $PROD
done
uv run python scripts/probe_production_eval.py pilot-rows --pilot-dir $PILOT
uv run python scripts/probe_production_eval.py extras --prod-dir $PROD --pilot-dir $PILOT
uv run python scripts/probe_production_eval.py summarize   # writes B05_evidence.json
uv run python scripts/probe_production_eval.py tables      # the markdown tables used above
```

Raw outputs are under `data/b05_eval/` (gitignored, about 190 MB: scorecards, figures, per-row parquet). `labels` and `frozen` inputs are copies of `data/a02_labels` and `data/p03_frozen`. `sealed_inputs` was never opened.
