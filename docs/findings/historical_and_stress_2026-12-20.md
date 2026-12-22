# Stretched-grid PDE on the stress regimes, and Figure 3 digitization

- **Date** 20 December 2026
- **Scope** B02 (Phase A's optional A05: Q-01 and Q-02), [task](../campaigns/2026-12-phase-b/tasks/B02.md)
- **Status** Evidence only. No label status, floor or gate was changed. Every Figure 3 state is INFERRED.
- **Data** Public validation and diagnostic arrays and the A02 labels only. `sealed_inputs` was not opened.
- **Numbers** [B02_evidence.json](../campaigns/2026-12-phase-b/results/B02_evidence.json), scripts `scripts/probe_stress_pde.py` and `scripts/probe_fig3_fit.py`.

## 1. Stress PDE: label error or PDE error?

**Answer: PDE error. At all 99 points the stretched-grid PDE converges at second order to the Fourier label.** The A02 audit
failures came from the audit's uniform grid (dx 0.0125, dν 0.005, 64 steps), which has about two nodes per kink width at τ = 0.03.

**Headline: the label error where measured.** Per point, the Richardson-extrapolated PDE gap to the label is the best estimate of the label error
and gap + the change between the last two extrapolations is the conservative bound (`label_error_bound` in the evidence).

| Scope | Output | Max extrapolated gap | Max conservative bound | Median detection threshold \|d_last\| | Max detection threshold |
| --- | --- | ---: | ---: | ---: | ---: |
| 46 near-money audit points | u | 5.7e−9 | 1.2e−7 | 4.1e−6 | 1.9e−5 |
| | Delta | 8.1e−7 | 7.4e−6 | 7.5e−5 | 1.4e−4 |
| | KΓ | 2.4e−4 | 2.5e−3 | 1.7e−4 | 5.4e−3 |
| All 99 points | u | 4.3e−8 | 4.1e−7 | 1.5e−6 | 4.2e−5 |
| | Delta | 2.8e−6 | 2.9e−5 | 4.2e−5 | 1.7e−4 |
| | KΓ | 6.0e−4 | 5.3e−3 | 4.5e−4 | 1.5e−2 |

**Limit of the verdict rule.** The `PDE_ERROR` / `LABEL_SUSPECT` rule cannot detect a label error smaller than about |d_last|, the last level's change (the "detection threshold" columns).
A label error below that is hidden by the PDE's own discretisation error. What the data support is therefore "label error ≲ the numbers above where measured", not "no label error".
The rule is: ratio of the last two level changes in [2.5, 6] and |extrapolated gap| ≤ max(|d_last|/3, 1 % of the P02 budget) gives `PDE_ERROR`; same ratio but a larger gap gives `LABEL_SUSPECT`; a ratio outside the range
is `INCONCLUSIVE`. (A first version used 3·|d_last|/3 = |d_last|; re-judging the stored raw results with the tighter rule gives the same counts: 256 `PDE_ERROR`, 41 `INCONCLUSIVE`, 0 `LABEL_SUSPECT` over 297 point-outputs.)

### Method

An independent modified Craig–Sneyd ADI (θ = 1/3, as in P02), written separately from `deep_svm.adi`, with:
sinh-clustered x grid (densest at x = 0) and ν grid (densest at ν = 0); second-order three-point derivatives on the
non-uniform grids; cell-averaged payoff; second-order one-sided drift at ν = 0; domain x ∈ [−1.6, 1.6], ν ∈ [0, 0.8]. The joint ladder is
(n_x, n_ν, steps) = (80, 40, 32)·2^k + (1, 1, 0), k = 0…4. Each axis is also refined alone, with the other two held at k = 3
(641, 321, 256), and the domain is extended to (2.4, 1.2) leaving every inner node untouched. Stretch strength β = 0, 2, 4 is compared
on the named cases. Each point's last-level change ratio and Richardson-extrapolated value against Fourier give a verdict:
The verdict rule is stated in the headline above.

Cases (99): the ten P02 pilot and confirmation points (full ladder to k = 4), `validation-headline-v008-s01-x051` (full), all 46
A02 audit points at |x| ≤ 0.2 in the short-maturity (τ ≤ 0.05) or Feller-failing strata, and all 42 other audit points with a non-accepted audit verdict.
Those 88 audit points use k = 0…3 plus one doubling per axis. The 46 near-money points are 20 short-maturity and 26 Feller-failing, with no overlap. Wall time 2,732 s on 2 workers. The Fourier labels agree with a 4096-cutoff, 262,144-node recomputation to 1.8e−15 at the
near-money points (3.5e−7 at three non-stress points, see evidence).

### The named stress cases

Finest joint level k = 4 (1281 × 641 × 512), signed PDE − Fourier. P02's uniform-grid worst discrepancy is from the convergence findings.

| Case | Output | P02 uniform worst | k = 3 gap | k = 4 gap | Extrapolated gap | Ratio | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| confirm-short (τ = 0.03) | u | accepted | +4.4e−7 | +1.1e−7 | +1.3e−10 | 3.98 | PDE error |
| | Delta | 1.5e−2 | +5.5e−5 | +1.4e−5 | −2.0e−8 | 4.02 | PDE error |
| | KΓ | 9.3e−1 | +3.0e−3 | +7.4e−4 | −1.5e−5 | 3.99 | PDE error |
| confirm-feller (2κθ−σ² = −0.49) | u | 4.0e−4 | +2.4e−6 | +5.6e−7 | −4.1e−8 | 4.00 | PDE error |
| | Delta | 1.6e−3 | +3.3e−5 | +8.1e−6 | −1.9e−7 | 3.96 | PDE error |
| | KΓ | 3.1e−1 | −3.6e−3 | −8.6e−4 | +3.3e−5 | 3.98 | PDE error |
| validation-headline-v008-s01-x051 (τ = 0.036) | u | unresolved | +1.5e−6 | +3.8e−7 | −4.9e−11 | 4.00 | PDE error |
| | Delta | unresolved | +3.2e−5 | +8.0e−6 | +2.7e−8 | 3.97 | PDE error |
| | KΓ | unresolved | −4.5e−4 | −2.7e−4 | −2.1e−4 | 14.6 | inconclusive |

The remaining v008 KΓ gap is 2.7e−4 against a budget of 2.5e−2 and is shrinking, but the last change ratio of 14.6 says the ladder is not
yet asymptotic for that output. Its ν-axis change at the base level is also of order 1e−4, the same size as the gap.

One axis at a time (confirm-short, base 641 × 321 × 256, KΓ gap to the label): n_x 81…1281 gives +1.7e−1, +6.1e−2, +1.5e−2, +3.0e−3, +6.1e−5.
Time steps 32…512 give +2.6e−3 … +3.0e−3 (flat from 128). The ν axis moves by less than 4e−3 and the
domain change is 7e−12. **The x axis (resolution at the kink) dominates, ν is second, time and domain are negligible.** This answers
the question P02 left open when it varied the x and ν intervals together. Stretching matters: at the base node count a uniform
grid leaves KΓ off by 1.2e−2 (confirm-short) and 3.7e−2 (confirm-feller), β = 2 by 3.9e−3 and 1.2e−2, β = 4 by 8.5e−4 and 9.1e−4.

### Over all 99 points

| Group | Points | u worst finest gap | Delta worst | KΓ worst | Within P02 budgets (u / Delta / KΓ) | P02-style would-be accepted | Label suspects |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Near-money short τ and Feller-failing audit points | 46 | 6.2e−6 | 4.8e−5 | 1.8e−3 | 46 / 46 / 46 | 46 / 46 / 46 | 0 |
| Of which short τ ≤ 0.05 (20) | 20 | 5.7e−6 | 3.5e−5 | 1.8e−3 | all | all | 0 |
| Of which Feller-failing (26) | 26 | 6.2e−6 | 4.8e−5 | 1.2e−3 | all | all | 0 |
| **Parameter-based: τ ≤ 0.05 and |x| ≤ 0.2** (20 near-money short-stratum points, 14 other-stratum audit points, v008) | 35 | 5.7e−6 | 5.5e−5 | 4.5e−3 | all | all | 0 |
| Other audit points with a non-accepted audit verdict | 42 | 1.4e−5 | 5.5e−5 | 4.5e−3 | 42 / 42 / 42 | 42 / 42 / 42 | 0 |
| P02 pilot and confirmation | 10 | 2.2e−6 | 1.4e−5 | 2.0e−3 | 10 / 10 / 10 | 10 / 10 / 10 | 0 |

(Budgets are P02's 1e−4, 1e−3 and 2.5e−2. The two "of which" rows split the 46; no point is both short and Feller-failing. The parameter-based row is Q-A01's gate definition (τ), cutting across strata: 14 of its points come from the "other audit non-acceptances" set and overlap that row. Its worst case for Delta and KΓ is dense_strike v135-s09-x030, τ = 0.0069. Its smallest τ is 0.0023. The audit's other short-τ, near-money points that were accepted were not run; the audit drew 20 short-stratum near-money points, and 5 accepted ones from other strata also lie in this parameter region and were not run.)

A02's audit verdicts among the 46 near-money points: 6 u, 13 Delta and 15 KΓ outputs were `unresolved` (short: 1 / 3 / 4, Feller-failing: 5 / 10 / 11). **All of them fall within the P02
budgets on the stretched grid.** Their median uniform-grid KΓ disagreement was 1.8e−2 and the median stretched-grid gap is 1.7e−4. Over the 42 other audit
non-acceptances the numbers are 11, 28 and 33 outputs, again all within budget. The median last-level change ratio is 4.0 for u and Delta and 3.5–4.0 for KΓ,
second-order convergence. Verdict counts over the 297 point-outputs: `PDE_ERROR` 256, `INCONCLUSIVE` 41 (mostly KΓ, ratio outside [2.5, 6], typically
because the coarsest levels are still far from asymptotic), and `LABEL_SUSPECT` 0. A few points (for example Slide 8 case 5 at x = −0.22, a
ρ = −0.95 state) have all three outputs inconclusive: ratios of 13–124 come from sign changes in the already tiny coarse-level
differences; the finest gaps there are 2.2e−10 (u), 3.4e−8 (Delta) and 1.7e−5 (KΓ).

### Bump ladder on the label itself

Centered physical-spot bumps against the analytic Fourier Delta and KΓ, h/S from 4e−3 down to 3.1e−5. For confirm-short the
Delta error falls 1.0e−3, 2.5e−4, 6.4e−5, 1.6e−5, 4.0e−6, 1.0e−6, 2.5e−7, 6.2e−8: a factor 4 per halving, and QuantLib agrees to
the digits shown. KΓ falls the same way (6.1e−3 … 7e−7, with a roundoff floor appearing at h/S ≈ 3e−5). **P02's bump-budget failures at short maturity are finite-difference truncation, not label error:** the analytic label
is the limit of both engines' bump sequences. The same holds at confirm-feller and v008.

A reviewer-measured note: a quintic instead of cubic spline for the Delta/KΓ read-out cuts the k = 4 KΓ gap at confirm-short by about 40 % (7.4e−4 to 4.5e−4), so part of the KΓ "PDE error" is interpolation of the surface rather than the grid.

## 2. What this implies

- **Q-A01 (keep the regime gates).** No label problem was found in either regime, so the near-money failures A02 counted (15–20 % short, 38–42 % Feller-failing) are a statement about the audit's uniform PDE, not about the Fourier/QuantLib labels. Where measured, the label error is ≲ 1e−6 (Delta) and ≲ 6e−4 (KΓ)
  (extrapolated gaps; conservative bounds 3e−5 and 5e−3). The gates are a PDE-confirmation policy, and whether to lift them is Kieran's call.
- **Q-A02 (floors before Phase D).** The Q-02 floors (u 2.62e−5, Delta 4.18e−4, KΓ 1.71e−2) measure the resolution of the P02 uniform PDE, not label error. Two different metrics must not be mixed here: the worst finest-level gap to the label is 1.4e−5 (u), 5.5e−5 (Delta), 4.5e−3 (KΓ), whereas the worst P02-style discrepancy (which adds the refinement changes) is 5.9e−3 for KΓ at pilot-short.
  This is **not** a case for tighter floors yet. Any new floor is a PDE-confirmation policy; it would need stratifying by √(ντ) (the kink width) and a further run. Coverage caveats:
  - 88 of the 99 points stop at k = 3. A reviewer's out-of-sample probes (reviewer-measured, not in this evidence) found k = 3 KΓ errors of 5e−2 (Feller-failing, ν = 0.005, τ = 0.25, x = 0) to 0.46 (τ = 0.001, ν = 0.02, x = 0.005) where the kink is tight. Both still converge to the label under Richardson, to within 7e−4 and 1.35e−2.
  - There is no evidence for 1.2 ≤ |x| ≤ 2, for high ν, or for √(ντ) < 0.0133 and τ < 0.0023. Those regions contain about 1k near-money short validation keys: 840 with √(ντ) below 0.0133 and 1,080 with τ below 0.0023 (reviewer-measured).
  - The "would-be accepted" status uses P02's rule with the stretched grid as the PDE. It ignores the audit's cheap checks and the bulk-observed term (`src/deep_svm/audit.py` lines 162–170). One audited non-acceptance, v146-s13-x060, was a cheap-check failure, not a PDE one. It is an illustration, not a relabel proposal.

## 3. Figure 3 digitization (Q-01)

**Method.** The report's `price_resid_greeks_grid.pdf` is a vector Matplotlib figure. The nine dashed "semi-analytic" curves were read from the page content stream
(never the network curves). Matplotlib simplified each 401-point curve to 32–50 vertices; that bounds the digitization error at 1/9 pt:
0.003 in x, 0.005 in price, 0.0016 in Delta, 0.008 in Gamma. Each panel was calibrated on its own ticks, because Matplotlib autoscaled every panel:

| Calibration | Result |
| --- | --- |
| x | ticks −2…2, exact, 40.909 pt per unit, x = 0 at the axes centre, curve ends at ±2.0000 |
| Price, Delta | first tick is 0 (data minimum 0), steps 1 and 0.5. Delta(−2) = 4e−12 and Delta(+2) = 1 − 1.5e−8 / 7e−7 / 2e−15 are physical anchors that test the Delta scale; price(−2) ≈ 1e−11 |
| Gamma | **step fitted per column from {1, 2, 2.5}**; zero fixed by the Gamma → 0 wings. Column 1 prints labels (step 2). Columns 2 and 3 do not |

(The first version of this file assumed Gamma step 2 for all columns and concluded that column 3 fits no Heston state. That was wrong: column 3's step is 1. Earlier "checks" that the axes span equals 1.1× the plotted maximum and that Gamma's zero lands on a tick hold for any tick value and are not evidence for a step; they are dropped.)

**Gamma step scan** (best single-column fit for each candidate step; mean-squared residual in units of the digitization sigma, about 1 means at the noise):

| Column | Step 1 | Step 2 | Step 2.5 | Chosen |
| --- | ---: | ---: | ---: | --- |
| 1 | 181 | **0.034** | 12.2 | 2 |
| 2 | 196 | **0.015** | 13.4 | 2 |
| 3 | **0.042** | 146 | 228 | 1 |

The wrong step leaves a residual of order 10–200, the right one about 0.02–0.04, so the choice is unambiguous. It also reproduces a reviewer's free-scale test (Gamma scale 0.995, 0.999 and 0.5001).

**Fits** (price = K·u, Gamma = KΓ / K; Fourier at cutoff 2048 / 32,768 nodes; ν ∈ [0.01, 0.4], τ ∈ [0.02, 1], K ∈ [0.25, 40]; grid then least squares). All INFERRED.

| Fit | ν | τ | K | ντ | Mean-sq residual (all / price + Delta / Delta only) |
| --- | ---: | ---: | ---: | ---: | --- |
| Column 1 | 0.0422 | 0.4845 | 0.9996 | 0.0204 | 0.034 / 0.023 / 0.038 |
| Column 2 | 0.0408 | 0.4869 | 1.0002 | 0.0199 | 0.015 / 0.010 / 0.016 |
| Column 3 (Gamma step 1) | 0.0538 | 0.4481 | 1.0009 | 0.0241 | 0.042 / 0.022 / 0.041 |
| Column 3, price + Delta only | 0.0640 | 0.4158 | 1.0006 | 0.0266 | 0.090 / 0.017 / 0.031 |
| Columns 1 and 2 shared | 0.0424 | 0.4822 | 0.9998 | 0.0204 | 0.027 / 0.016 / 0.025 |
| **All three shared** | **0.0421** | **0.4864** | **1.0005** | **0.0205** | **0.069** / 0.025 / 0.046 |
| **A7 fallback (K = 1, ν = 0.04, τ = 0.25)** | 0.04 | 0.25 | 1 | 0.010 | 96 / 171 / 152 (cols 1–3), 140 shared; **Delta only 33 / 54 / 36** |
| Fallback with K free | 0.04 | 0.25 | 1.05–1.11 | | 89–156, K cannot absorb it |

**Reading.** All three columns are reproduced to digitization precision. Columns 1 and 2 give ν ≈ 0.041–0.042, τ ≈ 0.485, K = 1.000. Column 3 alone prefers a larger ν and a shorter τ (ν ≈ 0.054–0.064, τ ≈ 0.42–0.45), but ν and τ trade off:
ντ is 0.024–0.027 against about 0.020 for columns 1 and 2. That ν–τ degeneracy is why column 3's own state is less sharp; a single shared state, ν ≈ 0.042, τ ≈ 0.486, K = 1, still fits all three columns at mean-sq 0.07
(slightly worse than separate fits, mostly column 3's Gamma). INFERRED either way. The Gamma scale confirms K = 1 to within 0.1 % in every fit. The A7 fallback gets ν about right and τ wrong by a factor of two, and does not fit. This is excluded robustly by
Delta alone, which is independent of every Gamma and price calibration choice (Delta-only mean-sq 33–54 at the fallback against 0.01–0.04 at the fits). The fixed A7 fallback is still the right default diagnostic for Gate B; this is a historical reconstruction, and no network was fitted to anything.

**On price(+2).** Deep in the money price(+2) = K(e² − e^{−rτ}) gives τ only to ±0.089 for columns 1 and 2 (r = 0.06) and to ±0.52 for column 3 (r = 0.01), so it cannot discriminate τ in column 3 and is not used as evidence there.

## 4. What was ruled out

| Hypothesis | Evidence against |
| --- | --- |
| Short-maturity and Feller-failing Delta/KΓ are label (Fourier or QuantLib) error where measured | extrapolated gaps ≤ 8.1e−7 (Delta) and 2.4e−4 (KΓ) near the money; second-order convergence; bump ladders fall as h² to the analytic value in both engines. Not a proof below the detection thresholds |
| The ν mesh, the time step or the domain limits the audit | x-axis dominates; ν second; time changes ≤ 7e−6 (Delta) and domain ≤ 5e−7 |
| Uniform clustering is enough at the same node count | at 641 × 321 × 256 the uniform grid leaves KΓ 1.2e−2 / 3.7e−2 off at the two P02 stress cases, β = 4 leaves 8.5e−4 / 9.1e−4 |
| The fallback τ = 0.25 reproduces Figure 3 | Delta-only residual 33–54 against 0.01–0.04 at the inferred states |
| Column 3 fits no Heston state (retracted) | with its own Gamma step (1) it fits at 0.042 |

## 5. Caveats

- `INCONCLUSIVE` means not yet asymptotic at k = 3 (41 output-points), not "wrong": every one of them is still inside the P02 budgets at the finest level.
- The 88 non-named audit points were run to k = 3 (641 × 321 × 256) plus one doubling per axis, not to k = 4. Their extrapolated gap relies on the ratio of the last two levels.
- The sample is the A02 audit set (898 points) plus the ten P02 points. See §2 for the regions with no evidence.
- Figure 3 calibration of columns 2 and 3 is INFERRED from the scan above, not from printed labels; the digitization tolerance is the Matplotlib 1/9 pt simplification bound.
- B02 ran 3 h 40 min against a 3 h budget.

## Reproduction

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
uv run python scripts/probe_stress_pde.py run --out RAW.json --workers 2          # about 46 minutes on a loaded Mac
uv run python scripts/probe_fig3_fit.py --pdf docs/original-paper/Final_Report/Figures/price_resid_greeks_grid.pdf --out FIG3.json
uv run python scripts/probe_stress_pde.py summarize --raw RAW.json --fig3 FIG3.json \
    --out docs/campaigns/2026-12-phase-b/results/B02_evidence.json
```

`B02_evidence.json` is written entirely by `summarize` (no hand-added keys, 6 significant digits, polyline vertices dropped). It needs the raw PDE run, which is not committed (46 minutes); `summarize` re-derives the verdicts, label bounds and detection thresholds from the stored per-level gaps, so a raw file from the first version of the rule gives the same evidence.
