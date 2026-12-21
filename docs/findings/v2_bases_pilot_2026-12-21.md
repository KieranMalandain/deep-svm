# V2 base-function pilots (seed 17, warp B) · 2026-12-21

**PILOT.** Everything here comes from four Mac CPU pilots (float64, seed 17, warp B, the full Phase B recipe
except L-BFGS cut at 500 of 5,000 iterations, one run per arm) scored against the Eq. 10 B pilot of
[B03](mac_pilot_2026-12-20.md). It is not the Phase B baseline and it does not rank the bases beyond what one
truncated seed supports. Produced by `scripts/probe_v2_eval.py` (B05M) from `~/deep-svm-runs/b04m_pilot/{ctl,a010,a030,bs}`
(launched from `297b0ee`) and `data/b01_pilot/B` (read only); compact numbers are in
`docs/campaigns/2026-12-phase-b/results/B05M_evidence.json`. The question is Q-B02.

Arms: `eq10` = φ + τ·Softplus(f) (B03's B pilot); `ctl` = φ + τ·f (`payoff_signed`, signed head); `a010`, `a030` = V2-A
`smooth_payoff`, ε = 0.10 and 0.30; `bs` = V2-B `black_scholes`. Each differs from `eq10` only in `model.base` / `model.epsilon`.

## What the pilot shows, and what it cannot show

**It shows**

1. **A smooth base closes the at-the-money shortfall; the signed head alone does not.** At x = 0 (headline grid, τ > 0.05,
   256 vectors, 3,891 rows with accepted labels, `final`) the label's time value averages 0.1198; the models' are
   0.0103 (eq10), 0.0102 (ctl), 0.1142 (a010), 0.1217 (a030), 0.1185 (bs). The median over rows of model/label is 0.069,
   0.072, 0.953, 1.013, 0.991. ATM price MAE (|x| ≤ 0.05) falls from 0.0931 (eq10) and 0.0932 (ctl) to 0.0076 (a010), 0.0035 (a030)
   and 0.0020 (bs): 12×, 26× and 47× lower than eq10. ctl behaves like eq10 (ratio 1.001), so the gain comes from the smooth
   base, not from dropping the Softplus.
2. **The same bases fix near-strike Delta.** ATM Delta MAE 0.305 (eq10) and 0.318 (ctl) against 0.036, 0.017, 0.0168. On the
   dense-strike grid the median Delta error at x = 0 is 0.054 (eq10), 0.088 (ctl), 0.025 (a010), 0.014 (a030), 0.012 (bs), and the
   unit jump is gone: the error at x = ±1e-7 equals the error at 0 for the smooth bases (the two sides sum to 1.0 for eq10, ctl).
3. **The gain is not free.** Relative to eq10, at `final` on the headline grid:
   - bs: price MAE 0.43×, Delta 0.40×, but KΓ MAE **1.12×** (0.303 against 0.2705) and **2.2×** on the low-variance slice;
   - a030: price 0.46×, Delta 0.60×, KΓ **1.99×**; a010: price **1.14×**, Delta 1.06×, KΓ **2.81×**;
   - deep wings (|x| ≥ 1.5): eq10 prices them at ≈ 0 with error ≤ 2e-4 (left) and ≤ 1.1e-2 (right). Every smooth arm,
     and ctl, is worse: left-wing MAE 4.0e-3 (ctl), 1.1e-2 (a010), 5.6e-3 (a030), 4.7e-3 (bs), with maxima 0.020, 0.099, 0.052, 0.047.
     This is a broader noise floor, not B03's R-only v097 overshoot (0.122 on 153 rows), but it is a real cost of a signed head.
   - The scorecard's no-arbitrage lower bound (e^x − e^{−rτ}, clipped at 0) is violated more by the new arms: all 5 arms break
     it (eq10 31% of headline rows, bs 38%, a030 39%, a010 29%, ctl 51%), by up to 0.04–0.12; labels satisfy it to 1e-13.
4. **L-BFGS was still reducing the loss for every arm at iteration 500 except ctl, which stalled.** ctl's loss is at 7.46e-4 and
   falling 0.1% per 50 iterations (e-fold about 30,000 iterations); a010, a030 and bs fall 11%, 9%, 15% per segment.
   So the V2 numbers, like B03's, are not converged, and a010 (loss 0.041) is the furthest from it.

**It cannot show**

- **Anything about the converged model, or a ranking of the bases.** One seed, 10% of L-BFGS, loss still falling in three of four arms. a010 and a030 in particular
  may keep improving.
- **Anything about warp R.** One warp (B).
- **Delta and KΓ at τ < 0.05.** The labels there are unresolved (0 eligible short-τ rows for Delta and KΓ), so V2-A's feared
  1/√τ trouble can be checked only on price. On price, a010 is *worse than a030 and bs* in the shortest-τ ATM rows but not
  broken (below).
- **Whether `bs` helps because of what the network learned or because the base already carries the strike singularity.** The
  base alone has ATM time value ≈ √(ντ/2π) by construction; this pilot does not separate the two.
- **Selection of ε.** Two values only, selected on nothing.

## 1. Five arms at `final`, headline grid (PILOT)

MAE; `ratio` columns are arm / ctl and arm / eq10 (the full tables, with RMSE, p95, max and `adam_end`, are produced by
`probe_v2_eval.py tables`).

| output | slice | eq10 | ctl | a010 | a030 | bs |
|---|---|---|---|---|---|---|
| price | headline | 1.085e-2 | 1.357e-2 | 1.241e-2 | 5.016e-3 | 4.679e-3 |
| price | atm (\|x\|≤0.05) | 9.309e-2 | 9.315e-2 | 7.567e-3 | 3.533e-3 | 1.970e-3 |
| price | wings | 8.329e-3 | 1.114e-2 | 1.256e-2 | 5.061e-3 | 4.762e-3 |
| price | short_positive_time | 6.882e-4 | 9.467e-4 | 1.868e-3 | 9.701e-4 | 4.661e-4 |
| price | low_variance | 4.523e-3 | 8.060e-3 | 1.499e-2 | 6.111e-3 | 6.947e-3 |
| price | high_variance | 1.600e-2 | 1.813e-2 | 1.111e-2 | 4.764e-3 | 4.200e-3 |
| Delta | headline | 5.028e-2 | 6.609e-2 | 5.306e-2 | 3.042e-2 | 2.035e-2 |
| Delta | atm | 3.046e-1 | 3.177e-1 | 3.608e-2 | 1.701e-2 | 1.676e-2 |
| Delta | atm_excl_x0 | 4.293e-1 | 4.321e-1 | 3.796e-2 | 1.748e-2 | 1.696e-2 |
| Delta | wings | 4.250e-2 | 5.839e-2 | 5.358e-2 | 3.083e-2 | 2.046e-2 |
| Delta | low_variance | 2.814e-2 | 4.734e-2 | 5.847e-2 | 4.058e-2 | 3.532e-2 |
| Delta | high_variance | 6.511e-2 | 7.867e-2 | 5.282e-2 | 2.661e-2 | 1.412e-2 |
| KΓ | headline | 2.705e-1 | 5.736e-1 | 7.609e-1 | 5.393e-1 | 3.027e-1 |
| KΓ | atm | 1.745 | 1.685 | 5.577e-1 | 2.037e-1 | 1.432e-1 |
| KΓ | wings | 2.254e-1 | 5.396e-1 | 7.671e-1 | 5.496e-1 | 3.076e-1 |
| KΓ | low_variance | 2.581e-1 | 5.583e-1 | 7.143e-1 | 6.398e-1 | 5.777e-1 |
| KΓ | high_variance | 2.816e-1 | 5.792e-1 | 8.970e-1 | 5.117e-1 | 1.405e-1 |

`short_positive_time` Delta and KΓ: 0 of 20,705 eligible. `fails_feller`, `out_of_box`, `expiry`: 0 requested rows (empty, not dropped).
Ratio to ctl (price, headline / atm): a010 0.914 / 0.081, a030 0.370 / 0.038, bs 0.345 / 0.021. Ratio to eq10 (price, headline / atm):
ctl 1.251 / 1.001, a010 1.144 / 0.081, a030 0.462 / 0.038, bs 0.431 / 0.021. Gamma shape, `final`, headline grid: negative-Γ
frequency 0.375 (eq10), 0.665 (ctl), 0.452 (a010), 0.291 (a030), 0.329 (bs); minimum KΓ −2.21, −0.15, −22.2, −14.0, −15.3.

### ATM by τ band and by ν (`final`, price MAE, rows in brackets; ATM = |x| ≤ 0.05)

ν tercile cuts (headline grid, τ > 0): 0.140 and 0.270.

| band | eq10 | ctl | a010 | a030 | bs |
|---|---|---|---|---|---|
| τ < 0.01 (119) | 5.15e-3 | 5.17e-3 | 1.96e-3 | 1.47e-3 | 7.9e-5 |
| 0.01 ≤ τ < 0.05 (492) | 1.90e-2 | 1.91e-2 | 3.59e-3 | 1.66e-3 | 3.9e-4 |
| τ ≥ 0.05 (11,673) | 9.71e-2 | 9.72e-2 | 7.79e-3 | 3.63e-3 | 2.06e-3 |
| ν ≤ 0.14 (4,094) | 6.57e-2 | 6.61e-2 | 8.70e-3 | 3.37e-3 | 1.88e-3 |
| 0.14 < ν ≤ 0.27 (4,095) | 9.55e-2 | 9.54e-2 | 8.05e-3 | 3.36e-3 | 1.87e-3 |
| ν > 0.27 (4,095) | 1.18e-1 | 1.18e-1 | 5.96e-3 | 3.86e-3 | 2.16e-3 |

Headline grid, price MAE by τ band (eq10 / ctl / a010 / a030 / bs): τ < 0.01 (4,056 rows) 1.64e-4 / 2.18e-4 / 4.66e-4 / 2.74e-4 / 9.1e-5;
0.01 ≤ τ < 0.05 (16,564) 8.2e-4 / 1.13e-3 / 2.21e-3 / 1.14e-3 / 5.6e-4. So V2-A's correction does not blow up on price at short τ, but
a010 is about 2× ctl and 5× bs there. Signed ATM price bias (model − label) for a010: +1.1e-4 (τ < 0.01), +2.4e-3 (0.01–0.05), −5.6e-3 (τ ≥ 0.05);
bs is −2e-5, −9e-5, −1.2e-3. By ν, ATM Delta and KΓ for bs are worst at low ν (Delta 0.027, KΓ 0.33 against 0.010 and 0.044 at high ν): the narrow-transition regime.

### Dense-strike Delta (Q-A03 convention), `final`

e = |Δ_model − Δ_label| over |x| ≤ 0.05, 3,885 complete curves; w is the contamination half-width.

| arm | median e(0) | median e(±1e-7) | frac of curves e(0) ≥ 0.05 | curves with w > 0.05 | median w (finite) |
|---|---|---|---|---|---|
| eq10 | 0.0539 | 0.5535 / 0.4465 | 0.522 | 3885 / 3885 | n/a |
| ctl | 0.0884 | 0.5884 / 0.4116 | 0.879 | 3885 / 3885 | n/a |
| a010 | 0.0253 | 0.0253 / 0.0253 | 0.198 | 1733 / 3885 | 0 |
| a030 | 0.0144 | 0.0144 / 0.0144 | 0.010 | 191 / 3885 | 0 |
| bs | 0.0118 | 0.0118 / 0.0118 | 0.042 | 344 / 3885 | 0 |

For eq10 and ctl the error is the structural jump plus the c_b bias, spread over the whole band (as B03 found). For the smooth bases it is
smaller, has no jump at x = 0 and no spike there (median e at 0 equals that at |x| = 0.05 to within 0.001 for a030 and bs), so the near-strike
error is **no longer confined to a point and no longer large; it is a low, roughly uniform floor** (0.012 to 0.025) that rises where the label's
Delta transition is narrower than the model resolves: by |x|/√(ντ), median e is 0.011–0.012 up to 0.3 and 0.053 at 1–3 for bs (0.147 for a010).

### A1 jump on trained weights

`run.py jump-check` uses target 1 for `eq10` and `payoff_signed` and target 0 for the smooth bases, so the column is max |J − target| (5 seeds of random
rows, not the validation set). All checkpoints sit at 0.952 of the A03 tolerance (limit 1).

| checkpoint | target | max \|J − target\|, eps 1e-2 | eps 1e-7 |
|---|---|---|---|
| eq10 final (B03) | 1 | 1.60e-2 | 1.74e-7 |
| ctl final | 1 | 1.28e-3 | 1.28e-8 |
| a010 final | 0 | 1.13e-1 | 1.18e-6 |
| a030 final | 0 | 9.59e-2 | 9.62e-7 |
| bs final | 0 | 1.20e-1 | 1.21e-6 |

For the smooth bases |J| shrinks linearly with eps (1e-2 → 1e-7 is ×1e-5), i.e. Delta is continuous at x = 0 with slope up to about 6.
The `adam_end` rows are in the evidence file (a010 0.371 at 1e-2).

### Bounds (`final`; count of rows, any amount and, in brackets, by more than 1e-3)

Headline grid, 413,696 rows. **Spec bound** is u < max(eˣ − 1, 0); **disc.** is the scorecard's u < max(eˣ − e^{−rτ}, 0), which is stricter. u > eˣ (upper) never occurs
(0 rows in every arm). τ = 0 rows: none in either grid.

| band | eq10 | ctl | a010 | a030 | bs |
|---|---|---|---|---|---|
| spec lower, all | 0 | 152,418 (123,993) | 85,891 (75,313) | 96,394 (77,159) | 85,492 (66,071) |
| spec lower, τ < 0.01 (4,141 rows) | 0 | 1,562 (0) | 1,794 (277) | 1,590 (18) | 1,159 (0) |
| spec lower, 0.01 ≤ τ < 0.05 (16,564) | 0 | 6,219 (401) | 6,764 (4,570) | 6,347 (2,873) | 4,026 (581) |
| spec lower, τ ≥ 0.05 (392,991) | 0 | 144,637 (123,592) | 77,333 (70,466) | 88,457 (74,268) | 80,307 (65,490) |
| disc. lower, all | 129,893 (62,830) | 211,334 (168,393) | 118,215 (105,041) | 161,772 (133,788) | 155,184 (127,070) |
| KΓ < 0, all | 155,102 | 275,160 | 187,108 | 120,394 | 136,170 |
| KΓ < 0, τ < 0.01 / 0.01–0.05 / ≥ 0.05 | 1,053 / 4,379 / 149,670 | 2,871 / 11,515 / 260,774 | 2,489 / 9,231 / 175,388 | 2,135 / 8,029 / 110,230 | 2,086 / 7,999 / 126,085 |

Fractions are the count over the band's rows (all = 413,696; bands as above). The largest breach of the spec bound is 0.103 (a010), 0.047 (a030), 0.039 (bs), 0.023 (ctl).
The dense-strike grid (446,464 rows) has far fewer: spec-lower 0 / 7,076 / 173 / 46 / 101 and KΓ < 0 of 251,705 / 445,265 / 6,085 / 0 / 66 for eq10 / ctl / a010 / a030 / bs.
**Does V2-A's 1/√τ correction push small-τ rows out of bounds?** In the shortest band, a010 breaches by more than 1e-3 in 277 of 4,141 rows (6.7%), a030 in 18, bs and ctl in none, so mildly
for a010 and not for the others; the larger violation counts are in the τ ≥ 0.05 rows, where all four non-Eq. 10 arms undershoot the payoff (the spec bound is a weak form of the
no-arbitrage lower bound, so this says the models sit below the true price by more than 1 − e^{−rτ} in many wing rows). Eq. 10 cannot breach the spec bound because Softplus ≥ 0.

### Paired rows (headline, `final`; fraction of matched rows where the challenger's absolute error is smaller; rows in the evidence)

| challenger vs | price (all) | price (ATM) | Delta (all) | Delta (ATM) | KΓ (all) | KΓ (ATM) |
|---|---|---|---|---|---|---|
| a010 vs ctl | 0.330 | 0.990 | 0.360 | 0.985 | 0.409 | 0.975 |
| a030 vs ctl | 0.559 | 0.993 | 0.541 | 0.998 | 0.562 | 1.000 |
| bs vs ctl | 0.565 | 0.997 | 0.563 | 1.000 | 0.636 | 0.997 |
| a010 vs eq10 | 0.223 | 0.990 | 0.266 | 0.917 | 0.295 | 0.974 |
| a030 vs eq10 | 0.288 | 0.993 | 0.339 | 0.960 | 0.361 | 1.000 |
| bs vs eq10 | 0.290 | 0.997 | 0.331 | 0.964 | 0.376 | 0.994 |
| ctl vs eq10 | 0.200 | 0.516 | 0.170 | 0.334 | 0.152 | 0.627 |

Over all headline rows eq10 has the smaller absolute error more often than any V2 arm (bs wins 29% of rows) even though bs has the lower MAE: eq10 is
near-exact on the many deep-wing rows where the label is ≈ 0 or ≈ payoff, and the V2 arms win by large margins on the few rows near the money. Read the fractions alongside the MAE.

### Training record

| arm | initial | adam_end | final | final interior / ATM / boundary | val. residual at `final` |
|---|---|---|---|---|---|
| eq10 | 1.253 | 7.745e-4 | 7.076e-5 | 1.48e-5 / 5.52e-5 / 7.7e-7 | 5.66e-6 |
| ctl | 0.264 | 8.017e-4 | 7.457e-4 | 2.61e-4 / 4.78e-4 / 6.8e-6 | 1.58e-4 |
| a010 | 0.925 | 1.454e-1 | 4.052e-2 | 2.42e-2 / 1.60e-2 / 3.4e-4 | 6.08e-3 |
| a030 | 0.306 | 1.466e-2 | 6.148e-3 | 2.28e-3 / 3.81e-3 / 5.8e-5 | 1.20e-3 |
| bs | 0.277 | 3.744e-3 | 1.054e-3 | 6.90e-4 / 3.28e-4 / 3.7e-5 | 4.96e-4 |

(`initial` is Adam update 1 on a minibatch; the others are whole-pool.) L-BFGS loss at segment heads, iteration 0 → 500:
ctl 7.96e-4 → 7.46e-4 (stalled; per-segment drop 0.1–2.7%); a010 0.234 → 0.0405 (per-segment 11–24%, still 12% at the last);
a030 0.0191 → 0.00615 (8–22%); bs 0.00374 → 0.00105 (6–18%, accelerating: 16% and 18% in the last two segments). eq10 is in B03.
No arm had a segment without loss decrease; closures 542–554 for 500 iterations (1.08 to 1.11 per iteration); each run took 4.83–4.89 h (4 runs at once, 2 threads each).

**What dominates a010's loss.** At `final` it is 0.0405: interior (PDE residual) 60% (0.0242), ATM batch 39% (0.0160), boundary 0.8%. The loss is dominated by the PDE residual of
the base itself: B04M measured its base-only residual near x = 0 as |ν − ε²|/(4ε√τ), up to 0.44 at ν = 0.1 for ε = 0.1, so the head must cancel a large source (and the exact correction grows like 1/√τ). At
`initial` the ATM term is 84% of 0.925. The RAR events for a010 select rows at higher ν than the pool (mean ν 0.287 against 0.205 at the first event, converging to 0.232 against 0.234)
and twice the pool's share of τ < 0.01 (0.021 against 0.010); a030 shows the same shift (0.290, 0.018). For bs the selected rows have *fewer* short-τ rows than the pool (0.004 against 0.010, all
events) and, early on, larger |x| (0.74 against 0.63 at step 500; equal later), i.e. the residual left over is not at the strike. RAR candidate mean |e| falls 3.1e-1 → 9.1e-2 (a010), 9.5e-2 → 3.8e-2 (a030), 3.4e-2 → 2.5e-2 (bs), 1.3e-2 → 9.4e-3 (ctl).

## Answer to Q-B02 (PILOT)

**Evidence supports (one seed, B warp, 500 L-BFGS iterations):** a smooth base closes the ATM shortfall. `bs` closes it almost completely (time value ratio 0.99, ATM price MAE 47× lower than Eq. 10), `a030` nearly
(1.01, 26×), `a010` mostly (0.95, 12×, loss still the highest and falling). The signed head alone does not (ctl ≈ eq10 at the money), so the mechanism is the one B03 identified. Near-strike Delta improves by the same
amount. The cost is elsewhere: KΓ is up to 2.8× worse than Eq. 10 over the grid (bs 1.12×, a030 1.99×, a010 2.81×, ctl 2.12×), low-variance slices are worse for every V2 arm than for Eq. 10
(price 1.35–3.3×), the deep wings gain an error floor (MAE ~5e-3 to 1e-2, up to 0.1, where Eq. 10 is exact), and the arms breach the no-arbitrage lower bound more than Eq. 10 does.

**Which arm to carry to a full-length CUDA run, if any (a recommendation, not a decision):** `bs` (V2-B). It is best or equal on price, Delta and ATM KΓ, its loss was falling fastest at 500, it has the smallest
bound breaches among the new bases at short τ, and it has no free parameter. `a030` is the fallback and would need ε selected; `a010` is not supported by this pilot. Carry the Eq. 10 pair as planned
(Gate B scores it); a `bs` run beside it would be the controlled comparison. A decision on `bs` should say whether the KΓ and wing costs are acceptable.

**What a decision needs that this pilot cannot give:** the converged model (all three V2 arms were still improving at 500 of 5,000 iterations, so order among them may change); a second seed (and warp R) to
see whether the ATM gain, the KΓ cost and the wing floor are properties of the base or of seed 17; Delta/KΓ labels at τ < 0.05 (unresolved) to test V2-A's 1/√τ concern where it lives; a check of
whether `bs` is learning the correction or inheriting the strike structure from the base; ε selected on validation; and the KΓ/low-variance cost and bound breaches judged against the Gate B criteria.
Raised as Q-B03 in `docs/campaigns/2026-12-phase-b/QUESTIONS.md`.

## Reproduce

```bash
V2=~/deep-svm-runs/b04m_pilot; EQ=/path/to/main/data/b01_pilot/B   # both read-only
for s in collect evals jumps rows; do
    uv run python scripts/probe_v2_eval.py $s --v2-dir $V2 --eq10-dir $EQ
done
uv run python scripts/probe_v2_eval.py summarize    # writes B05M_evidence.json from data/b05m_eval/
uv run python scripts/probe_v2_eval.py tables       # every table above, plus RMSE/p95/max and adam_end
```

The Eq. 10 arm's per-row predictions are recomputed from its checkpoints; `summarize` checks them against B03's scorecard MAEs (they agree on every checked slice and output).
