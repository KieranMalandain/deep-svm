# Stretched-grid PDE on the stress regimes, and Figure 3 digitization

- **Date** 20 December 2026
- **Scope** B02 (Phase A's optional A05: Q-01 and Q-02), [task](../campaigns/2026-12-phase-b/tasks/B02.md)
- **Status** Evidence only. No label status, floor or gate was changed. Every Figure 3 state is INFERRED.
- **Data** Public validation and diagnostic arrays and the A02 labels only. `sealed_inputs` was not opened.
- **Numbers** [B02_evidence.json](../campaigns/2026-12-phase-b/results/B02_evidence.json), scripts `scripts/probe_stress_pde.py` and `scripts/probe_fig3_fit.py`.

## 1. Stress PDE: label error or PDE error?

**Answer: PDE error. At all 99 points the stretched-grid PDE converges at second order to the Fourier label.** No point was
flagged as a label suspect. The A02 audit failures came from the audit's uniform grid (dx 0.0125, dν 0.005, 64 steps), which has
about two nodes per kink width at τ = 0.03.

### Method

An independent modified Craig–Sneyd ADI (θ = 1/3, as in P02), written separately from `deep_svm.adi`, with:
sinh-clustered x grid (densest at x = 0) and ν grid (densest at ν = 0); second-order three-point derivatives on the
non-uniform grids; cell-averaged payoff; second-order one-sided drift at ν = 0; domain x ∈ [−1.6, 1.6], ν ∈ [0, 0.8]. The joint ladder is
(n_x, n_ν, steps) = (80, 40, 32)·2^k + (1, 1, 0), k = 0…4. Each axis is also refined alone, with the other two held at k = 3
(641, 321, 256), and the domain is extended to (2.4, 1.2) leaving every inner node untouched. Stretch strength β = 0, 2, 4 is compared
on the named cases. Each point's last-level change ratio and Richardson-extrapolated value against Fourier give a verdict:
`PDE_ERROR` if the ratio lies in [2.5, 6] and the extrapolated gap is within max(3·uncertainty, 1 % of the P02 budget),
`LABEL_SUSPECT` if the ratio is in range but the gap is larger, else `INCONCLUSIVE` (not yet asymptotic).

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
| Other audit points with a non-accepted audit verdict | 42 | 1.4e−5 | 5.5e−5 | 4.5e−3 | 42 / 42 / 42 | 42 / 42 / 42 | 0 |
| P02 pilot and confirmation | 10 | 2.2e−6 | 1.4e−5 | 2.0e−3 | 10 / 10 / 10 | 10 / 10 / 10 | 0 |

(Budgets are P02's 1e−4, 1e−3 and 2.5e−2. The two "of which" rows split the 46; no point is both short and Feller-failing.)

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

## 2. What this implies

- **Q-A01 (keep the regime gates).** The evidence does not show a label problem in either regime, so the near-money failures A02 counted (15–20 % short, 38–42 % Feller-failing)
  are a statement about the audit's uniform PDE, not about the Fourier/QuantLib labels. That bears on the gates, which are Kieran's call: the gates are
  a PDE-confirmation policy, and on 99 points a finer PDE confirms every label. The audit's stratified sample is small and was not extended to 1.2 ≤ |x| ≤ 2 or to
  the 20,705 short-maturity keys. Lifting the gates would be a relabel from `cheap_checks_pass_*` without repricing, as Q-A01 already allows.
- **Q-A02 (revisit floors before Phase D).** On the stretched grid the worst P02-style discrepancy over all 99 points is 1.4e−5 (u), 5.5e−5 (Delta) and 5.9e−3 (KΓ, pilot-short),
  against the Q-02 constants 2.62e−5, 4.18e−4 and 1.71e−2. The Q-02 floors therefore describe the uniform P02 PDE, not label error; a Fourier label that
  agrees with a converged PDE to 1e−5 / 5e−5 / 6e−3 at the hardest sampled points supports tighter floors. Floors computed this way depend on the stretched solver being the reference,
  so a change should go through Kieran. Proposed, not applied.

## 3. Figure 3 digitization (Q-01)

**Method.** The report's `price_resid_greeks_grid.pdf` is a vector Matplotlib figure. The nine dashed "semi-analytic" curves were read from the page content stream
(never the network curves), not from pixels. Matplotlib simplified each 401-point curve to 32–50 vertices; that bounds the digitization error at 1/9 pt:
0.003 in x, 0.005 in price, 0.0016 in Delta, 0.008 in Gamma. Each panel was calibrated on its own ticks, because Matplotlib autoscaled every panel:

| Calibration check | Result |
| --- | --- |
| x ticks −2…2 | exact, 40.909 pt per unit, x = 0 at axes centre, curve ends at ±2.0000 |
| First y tick of price and Delta is 0 | the tick sits 0.05/1.1 of the height above the bottom, to 1e−3 pt; implied axes span / 1.1 equals the plotted price maximum in all three columns |
| Delta anchors | Delta(−2) = 4e−12 and Delta(+2) = 1 − 1.5e−8 (col 1), 1 − 7e−7 (col 2), 1 − 2e−15 (col 3) |
| Price anchors | price(−2) ≈ 1e−11 in every column |
| Gamma | step 2 assumed; zero from the wings, which land on a tick to < 5e−4 pt, both ends agree to 1e−11 |

Only column 1 carries printed tick labels. For columns 2 and 3 the step rules above are INFERRED, supported by the anchors but not printed.

**Reading price(+2).** Deep in the money price = K(e^2 − e^{−rτ}). The three curves end at 6.4180, 6.4176 and 6.3934. With K = 1 and the printed r, that gives
τ = 0.49, 0.48 and 0.43 independently of ν, not the fallback's 0.25 (which would end at 6.4039 and 6.3916).

**Fits** (price = K·u, Gamma = KΓ / K, Fourier at cutoff 2048 / 32,768 nodes, ν ∈ [0.01, 0.4], τ ∈ [0.02, 1], K ∈ [0.25, 40]; grid then least squares; the
mean-squared residual is in units of the per-curve digitization sigma, so about 1 is "at the noise"). All INFERRED.

| Fit | ν | τ | K | Mean-sq residual | RMS price / Delta / Gamma |
| --- | ---: | ---: | ---: | ---: | --- |
| Column 1 alone | 0.0422 | 0.4845 | 0.9996 | 0.034 | 0.0028 / 0.0010 / 0.0050 |
| Column 2 alone | 0.0408 | 0.4869 | 1.0002 | 0.015 | 0.0018 / 0.0007 / 0.0031 |
| **Columns 1 and 2 shared** | **0.0424** | **0.4822** | **0.9998** | **0.027** | 0.0027, 0.0024 / 0.0010, 0.0006 / 0.0053, 0.0035 |
| Column 3 alone | 0.0100 (on the bound) | 0.480 | 0.839 | 146 | 0.32 / 0.017 / 0.49 |
| Column 3, ν allowed down to 0.001 | 0.001 | 0.52 | 0.839 | 146 | no better |
| Shared, all three columns | 0.0478 | 0.4326 | 0.960 | 63 | price rms 0.08 |
| **A7 fallback (K = 1, ν = 0.04, τ = 0.25)** | 0.04 | 0.25 | 1 | 96 / 171 / 184 (cols 1–3), 150 shared | far outside tolerance |
| Fallback with K free | 0.04 | 0.25 | 1.05–1.08 | 89–163 | K cannot absorb the misfit |

**Reading.** Columns 1 and 2 are reproduced to digitization precision by one common state, **ν ≈ 0.042, τ ≈ 0.48, K = 1.000**; the Gamma scale puts K within 0.03 % of 1. The A7 fallback
gets ν right but τ wrong by a factor of two, and does not fit. Only two or six grid cells lie within 1.5× of the best fit for columns 1 and 2, so the state is not degenerate. **Column 3 is not reproduced
by any Heston state with its printed κ, θ, σ, ρ, r**: it reaches price(+2) with τ ≈ 0.48 but its Gamma peak (5.1) and Delta transition are inconsistent, so a three-column shared state does not exist. Possible causes
(not tested): a printed parameter that differs from the one plotted, or a different payoff or normalization in that column. The fixed A7 fallback is still the correct diagnostic default for Gate B; this fit is a historical
reconstruction, INFERRED, and no network was fitted to anything.

## 4. What was ruled out

| Hypothesis | Evidence against |
| --- | --- |
| Short-maturity and Feller-failing Delta/KΓ are label (Fourier or QuantLib) error | 0 of 99 points show a gap that survives refinement; second-order convergence to the label; bump ladders fall as h² to the analytic value in both engines |
| The ν mesh, the time step or the domain limits the audit | x-axis dominates; ν second; time changes ≤ 7e−6 (Delta) and domain ≤ 5e−7 |
| Uniform clustering is enough at the same node count | at 641 × 321 × 256 the uniform grid leaves KΓ 1.2e−2 / 3.7e−2 off at the two P02 stress cases, β = 4 leaves 8.5e−4 / 9.1e−4 |
| The fallback τ = 0.25 reproduces Figure 3 | price(+2) alone implies τ ≈ 0.48 for K = 1; residual 96–184 against 0.015–0.03 for the inferred fit |
| Column 3 fits if ν may leave Table I's range | ν down to 0.001 leaves the residual at 146 |

## 5. Caveats

- `INCONCLUSIVE` means not yet asymptotic at k = 3 (41 output-points), not "wrong": every one of them is still inside the P02 budgets at the finest level.
- The 88 non-named audit points were run to k = 3 (641 × 321 × 256) plus one doubling per axis, not to k = 4. Their extrapolated gap relies on the ratio of the last two levels.
- "Would-be status" uses P02's rule with the stretched grid as the PDE. It is an illustration of what a relabel would show, not a proposal to change any status.
- The sample is the A02 audit set (898 points) plus the ten P02 points. 1.2 ≤ |x| ≤ 2 and the high-ν edge have no PDE evidence, as before.
- Figure 3 calibration for columns 2 and 3 uses the autoscale step rules, verified by anchors but not by printed labels; the digitization tolerance is the Matplotlib 1/9 pt simplification bound.

## Reproduction

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
uv run python scripts/probe_stress_pde.py run --out RAW.json --workers 2          # about 46 minutes on a loaded Mac
uv run python scripts/probe_fig3_fit.py --pdf docs/original-paper/Final_Report/Figures/price_resid_greeks_grid.pdf --out FIG3.json
uv run python scripts/probe_stress_pde.py summarize --raw RAW.json --fig3 FIG3.json --out SUMMARY.json
```
