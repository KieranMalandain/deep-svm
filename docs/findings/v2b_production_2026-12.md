# V2-B at full length: does training beat its base? · 2026-12-22

**ONE SEED (17), trained on CUDA, scored on the Mac CPU in float64.** Run `baseline_b_bs` (`v0.3.0rc4`): warp B, the
full recipe, the Black–Scholes base with vol = √ν ("√ν base") plus the signed head τ·(b·t). This is model step v1.3 in
the [roadmap](../ROADMAP.md). The [rules](../campaigns/2026-12-v1y/tasks/C01.md) were committed (`c232688`) before the
run was scored. Numbers: [C01_evidence.json](../campaigns/2026-12-v1y/results/C01_evidence.json), from
`scripts/probe_v2b_production.py`. `sealed_inputs` was not opened.

## Answer

**V2-B passes both rules at `final`.**

| Rule | Trained | Untrained √ν base | Verdict |
| --- | ---: | ---: | --- |
| 1. Headline price MAE | 6.70e-4 | 3.25e-3 | lower |
| 1. Headline Delta MAE | 3.63e-3 | 1.01e-2 | lower |
| 1. Headline KΓ MAE | 0.0582 | 0.0597 | lower, by 2.5% only |
| 2. Time value at x = 0, τ > 0.05, mean model / mean label | 0.998 | (1.069) | inside 0.8 to 1.2 |
| 2. Price MAE, \|x\| ≤ 0.05 | 5.26e-4 | 1.42e-2 | no higher |

Under the rules this sends seeds 29 and 43 to training. Three things limit what it shows.

1. **The KΓ margin is narrow and one seed cannot settle it.** Resampling the 256 parameter vectors gives a
   trained/base ratio of 0.94 to 1.02 (95%), and the model has the lower KΓ error on only 141 of the 256. Price and
   Delta are clear (255 and 249 vectors). Resampling says nothing about another training seed.
2. **"Off the money" has a second reading that fails.** C01 and B10 name the *headline* averages, and that is the
   verdict above. If it meant only rows away from the strike (the `wings` slice, |x| > 0.05), price (6.74e-4 against
   2.91e-3) and Delta (3.60e-3 against 9.74e-3) still pass, but **KΓ fails: 0.0587 against 0.0548.**
3. **Most rows got worse.** The trained model has the smaller error on only 36% of rows in price, 43% in Delta and 44%
   in KΓ (85% to 95% at the money). The averages fall because the large errors near the money shrink a great deal and
   the rows that were already exact pick up small ones.

The other readings of rule 2 all pass: median time-value ratio 0.999; price MAE with τ > 0.05 only, 5.46e-4 against
1.50e-2; dense-strike grid, 5.18e-4 against 1.43e-2.

## Against both untrained bases

Headline validation grid, `final`, MAE. "At the money" is |x| ≤ 0.05. The integrated-variance base is
Black–Scholes at w = θτ + (ν−θ)(1−e^{−κτ})/κ, with no training.

| Model | Price | Delta | KΓ | Price, ATM | Delta, ATM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **V2-B trained** | **6.70e-4** | **3.63e-3** | 0.0582 | **5.26e-4** | **4.50e-3** |
| Untrained √ν base | 3.25e-3 | 1.01e-2 | 0.0597 | 1.42e-2 | 2.24e-2 |
| Untrained integrated-variance base | 1.11e-3 | 4.62e-3 | **0.0331** | 1.86e-3 | 2.35e-2 |
| Run B (Eq. 10, seed 17) | 1.07e-2 | 5.02e-2 | 0.270 | 9.28e-2 | 0.304 |

**Against the integrated-variance base V2-B wins four columns of five and loses KΓ** (1.76 times the base's error).
It is the first trained model here to beat that base on headline price and Delta. It does not beat it in the
low-variance slice (ν ≤ 0.04): price 1.02e-3 against 6.1e-4, Delta 6.5e-3 against 3.8e-3, KΓ 0.116 against 0.041. The
untrained first-order formula of [B13](../ROADMAP.md) (3.3e-4, 1.6e-3, 0.015) is still ahead on all three.

Largest single errors (price, Delta, KΓ): trained 0.014, 0.104, 3.24; √ν base 0.091, 0.319, 5.00; integrated-variance
base 0.028, 0.118, 3.17.

## Where the correction helps and hurts

**Yes, it adds error where the base is already nearly exact.** The model failed no rule, but the question matters for
the next step. Price MAE by moneyness, √ν base → trained:

| x | [−2, −1.5] | (−1.5, −0.7] | (−0.7, −0.3] | (−0.3, −0.05) | \|x\| ≤ 0.05 | (0.05, 0.3] | (0.3, 0.7] | (0.7, 1.5] | (1.5, 2] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Price, base | 8.0e-6 | 6.3e-4 | 6.0e-3 | 1.3e-2 | 1.4e-2 | 1.1e-2 | 5.1e-3 | 8.3e-4 | 6.2e-5 |
| Price, trained | 5.6e-4 | 5.9e-4 | 8.5e-4 | 7.6e-4 | 5.3e-4 | 7.4e-4 | 5.8e-4 | 7.2e-4 | 7.1e-4 |
| Delta, base | 3.0e-4 | 8.2e-3 | 3.3e-2 | 2.8e-2 | 2.2e-2 | 2.4e-2 | 1.1e-2 | 1.4e-3 | 4.5e-5 |
| Delta, trained | 9.4e-3 | 4.9e-3 | 5.7e-3 | 4.8e-3 | 4.5e-3 | 2.5e-3 | 1.5e-3 | 6.2e-4 | 3.7e-4 |
| KΓ, base | 0.0086 | 0.077 | 0.138 | 0.249 | 0.218 | 0.087 | 0.027 | 0.0027 | 0.00004 |
| KΓ, trained | 0.231 | 0.072 | 0.068 | 0.067 | 0.042 | 0.025 | 0.0056 | 0.0009 | 0.00027 |

**The trained price error is nearly flat, 5e-4 to 9e-4, wherever you look.** The base's error runs from 1e-17 to 2e-2.
So the model helps wherever the base was worse than that floor and hurts wherever it was better.

By maturity (all x), √ν base → trained:

| τ | (0, 0.05] | (0.05, 0.25] | (0.25, 0.5] | (0.5, 1] |
| --- | --- | --- | --- | --- |
| Price | 2.3e-5 → 1.4e-4 | 4.2e-4 → 4.3e-4 | 1.8e-3 → 6.2e-4 | 5.4e-3 → 8.4e-4 |
| Delta | unscored | 2.5e-3 → 2.8e-3 | 7.0e-3 → 3.6e-3 | 1.5e-2 → 4.0e-3 |
| KΓ | unscored | 0.025 → 0.039 | 0.048 → 0.055 | 0.079 → 0.068 |

Away from the strike, short maturities get worse: at τ ≤ 0.05 the base is almost exact there and the correction is not.

By variance, price and Delta improve in every ν bin. **KΓ gets worse below ν = 0.14** (0.100 → 0.116 at ν ≤ 0.04,
0.044 → 0.067 up to 0.14) and better above 0.27 (0.071 → 0.048).

By how good the base already was: on the 177,916 rows where its price error is below 1e-5 (43% of rows), the mean error
goes from 8.0e-7 to 5.9e-4 and 0.1% of rows improve. On the 44,474 rows where it is above 0.01, it goes from 2.2e-2 to
7.8e-4 and every row improves. (Sorting rows by the base's own error exaggerates the first effect, so the tables by x
and τ are the fairer evidence.) The evidence file has the crossed x × τ, x × ν and ν × τ tables.

**The narrow KΓ margin is the deep left wing.** At x ≤ −1.5 the model's KΓ error is 0.231 against 0.0086. Without
those rows, headline KΓ would be 0.033 against 0.067 for the √ν base and 0.038 for the integrated-variance base. This
split was chosen after seeing the scores and changes no verdict. K·Γ = e^{−2x}(u_xx − u_x), so at x = −2 any curvature
error is multiplied by about 55, and a price floor that looks harmless becomes a large Gamma error.

## Against run B, seed 17

Same seed, warp, recipe and rows; the base and head differ.

| MAE, V2-B / run B | Price | Delta | KΓ |
| --- | ---: | ---: | ---: |
| Headline | 0.063 | 0.072 | 0.22 |
| At the money | 0.0057 | 0.015 | 0.024 |
| Rows where V2-B is better, headline | 43% | 46% | 48% |
| Rows where V2-B is better, at the money | 99.8% | 98% | 99.98% |

Run B's time value at x = 0 is 0.088 of the label's. In the deep wings (|x| ≥ 1.5) **run B is far better**: price 2.1e-4
against 6.4e-4, Delta 8e-5 against 4.9e-3, KΓ 4e-4 against 0.115.

## `adam_end` against `final`, and the pilot against the full run

| Headline MAE | Price | Delta | KΓ | Price, ATM | Time value ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| `adam_end` (10,000 Adam updates) | 5.67e-3 | 2.81e-2 | 0.210 | 2.49e-3 | 0.992 |
| Pilot `final` (500 L-BFGS) | 4.68e-3 | 2.03e-2 | 0.303 | 1.97e-3 | 0.990 |
| Full `final` (5,000 L-BFGS) | 6.70e-4 | 3.63e-3 | 0.0582 | 5.26e-4 | 0.998 |

**Ten times more L-BFGS helped a lot:** price 7 times lower, Delta 5.6 times, KΓ 5.2 times. The pilot's conclusion that
training makes this model worse than its base off the money was a result of stopping early. This differs from Eq. 10,
where the same extension moved no scorecard average by more than 6%. KΓ rose between `adam_end` and iteration 500
before it fell.

The pilot ran on the Mac CPU and the full run on CUDA. The difference is small here: at Adam end their losses and
headline errors agree to the five digits recorded, and at L-BFGS iteration 500 the losses are 1.054e-3 (CPU) and
1.072e-3 (CUDA).

## Loss

| | Interior | ATM | Boundary | Total | Validation residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| `adam_end` | 2.38e-3 | 1.24e-3 | 1.25e-4 | 3.74e-3 | |
| `final` | 2.13e-5 | 1.73e-5 | 5.1e-7 | 3.91e-5 | 1.73e-5 |
| Run B `final`, for scale | 4.42e-6 | 1.45e-5 | 2.0e-7 | 1.92e-5 | 1.65e-6 |

All 20 L-BFGS segments lowered the loss and it was still falling at 5,000 (6% over the last segment). The total is twice
run B's, while the headline errors are 4.6 to 16 times smaller: the two losses do not rank the models.

## Bounds, Gamma and Delta range

Headline grid, 413,696 rows. The lower bound is max(eˣ − e^{−rτ}, 0), the scorecard's. Counts beyond 1e-12, and in
brackets beyond 1e-3.

| Model | Below lower bound | Negative price | Above eˣ | Delta outside [0, 1] | KΓ < 0 | Lowest KΓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V2-B trained | 136,800 (27,717) | 87,746 (20,324) | 0 | 132,096 | 128,257 | −3.24 |
| V2-B pilot | 155,184 (127,070) | 74,549 (58,241) | 0 | 145,770 | 136,169 | −15.3 |
| Run B | 147,940 (42,698) | 0 | 0 | 145,329 | 115,539 | −3.33 |
| Either untrained base | 0 | 0 | 0 | 0 | 0 (below −1e-9) | 0 |

The worst lower-bound breach and most negative price are about 0.013. **The trained model is not a valid price
surface.** It gives up the bounds, convexity and positivity that its base has for free.

Deep wings and low variance, MAE, `final`:

| Slice | Model | Price | Delta | KΓ |
| --- | --- | ---: | ---: | ---: |
| x ≤ −1.5 | trained / √ν base | 5.6e-4 / 8.0e-6 | 9.4e-3 / 3.0e-4 | 0.231 / 0.0086 |
| x ≥ 1.5 | trained / √ν base | 7.1e-4 / 6.2e-5 | 3.7e-4 / 4.5e-5 | 2.7e-4 / 4.1e-5 |
| ν ≤ 0.04 | trained / √ν base | 1.02e-3 / 2.55e-3 | 6.5e-3 / 1.18e-2 | 0.116 / 0.100 |

Near the strike (dense-strike grid) the median Delta error at x = 0 is 0.0033, against 0.016 for the √ν base and 0.019
for the integrated-variance base. Delta is continuous at x = 0: the jump shrinks in proportion to the step (`jump-check`
cannot fail for a smooth base, so the proportionality is the evidence).

## Limits

- **One seed.** Seeds 29 and 43 are not trained. Run B's errors moved under 0.6% between seeds; nothing says the same
  holds for this base and head, and the KΓ margin is 2.5%.
- Trained on CUDA, scored on the Mac. Nothing here claims equal bits across platforms.
- Delta and KΓ at τ ≤ 0.05 are unscored (no accepted labels). The headline grid has no Feller-failing or out-of-box
  rows. The slide-8 and B02 stress sets were not run.
- The split by region, the vector resampling and the KΓ figure without the left wing are descriptive.

## Checks

- A second route (own forward pass and autograd for the model; textbook Black–Scholes price, Delta and Gamma in NumPy
  for the base) reproduces the verdict numbers to the five digits stored.
- Recomputed rows for run B, the pilot and both untrained bases match the committed B05, B05M and B13 scorecards (30
  comparisons, largest relative gap 4e-5).

## Reproduce

From the repository root with the labels in `data/`, and the runs in `~/deep-svm-runs` (read only). At most 5 threads,
about 3 minutes.

```bash
for s in evals rows summarize verify; do uv run python scripts/probe_v2b_production.py $s; done
```
