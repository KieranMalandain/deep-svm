# Roadmap: v1.0.0 to v2.0.0

21 December 2026. **Proposed** by B13; Kieran decides section 6. Order of work (Kieran): rebuild v1.0.0
faithfully, errors included; diagnose those errors in v1.y.z; then improve the architecture in v2.y.z.
These are model versions, not repository tags. Sources: [findings](findings/),
[related work](findings/related_work_2026-12.md), and
[B13 evidence](campaigns/2026-12-phase-b/results/B13_evidence.json).

**In brief**

- v1.0.0 prices the wrong problem at the money. Its loss cannot see part of the equation.
- The first repair is the fixed base function, not the network.
- A closed formula with **no training** already beats every model we have scored so far on headline price,
  Delta and KΓ. From now on, every model must beat it.

**Still pending:** B11 (fidelity to the original figures), B12 (does our explanation predict BeTINN's
DeepSVM errors), the full-length V2-B run, and seeds 29 and 43. Nothing below assumes their results.

## 1. v1.0.0: the paper, rebuilt with its errors

**What it is.** Run R: five parameters into a branch network, (x, ν, τ) into a trunk, price = payoff +
τ·Softplus(b·t), trained on the Heston equation with no prices. B11 decides whether it is faithful.

**What it gets wrong** (seed 17, full length)

- At the strike it keeps about 9% of the true time value: 0.0104 against 0.1198.
- Delta jumps by exactly 1 at the strike, for any weights.
- KΓ is barely better than predicting zero.
- Training longer does not help: loss fell 4–5 times and no slice's average error moved by more than 6%.

**Why.** The payoff's kink puts a point source, (ν/2)δ(x), into the equation. Automatic differentiation
never sees it, so the loss has a smooth zero-error solution that is the wrong price. The trained model
sits on that solution. The paper's sampling formula also thins points near the strike instead of
concentrating them, but on seed 17 that made no measurable difference.

**What the paper never specified:** width, latent size, skip layout, initialization, batch sizes, seeds,
precision, line search, how ν and τ were sampled, and the states behind Figure 3. Our values are
reconstruction choices.

## 2. The untrained base: the bar every model must clear

Heston with zero vol-of-vol is Black–Scholes with total variance w = θτ + (ν−θ)(1−e^{−κτ})/κ. We checked
three things, without training.

**Its residual is only the correlation and vol-of-vol terms.** At 20,000 random points,
u_τ − N[u] = −ρσν·u_xν − (σ²ν/2)·u_νν to 1.4e-15. The strike source is fully inside the base. The √ν base
used by V2-B also contains the source, but leaves one extra mean-reversion term.

**It is well behaved near expiry.** The vol-of-vol term fades like √τ. The correlation term stays bounded:
0.051 at the test state from τ = 1e-3 to 1e-6. It lives in a strip of width √(ντ), so an additive
correction has ever finer structure in x as expiry nears.

**It is accurate.** MAE on the headline validation grid, labels from A02:

| Model | Trained? | Price | Delta | KΓ | Price, \|x\| ≤ 0.05 | Delta, \|x\| ≤ 0.05 |
|---|---|---|---|---|---|---|
| v1.0.0 (R, full length) | yes | 1.07e-2 | 5.02e-2 | 0.270 | 9.30e-2 | 0.304 |
| Smoothed payoff ε = 0.3 (pilot) | yes | 5.02e-3 | 3.04e-2 | 0.539 | 3.53e-3 | 1.70e-2 |
| V2-B, √ν base (pilot) | yes | 4.68e-3 | 2.04e-2 | 0.303 | 1.97e-3 | **1.68e-2** |
| Bare payoff | no | 2.04e-2 | 5.16e-2 | 0.275 | 0.103 | 0.325 |
| Bare √ν base | no | 3.25e-3 | 1.01e-2 | 0.060 | 1.42e-2 | 2.24e-2 |
| **Bare integrated-variance base** | no | **1.11e-3** | **4.62e-3** | **0.033** | **1.86e-3** | 2.35e-2 |
| Same, plus first-order term in σ | no | 3.3e-4 | 1.6e-3 | 0.015 | 1.2e-3 | 1.2e-3 |

The base respects both price bounds and has no negative Gamma on this grid. Trained models still win in
two places: at-the-money Delta (it has no skew) and, for Eq. 10, the deep left wing, where both errors are
below 1e-6. The last row repairs the skew with one more closed-form term, but breaks the lower
bound by more than 1e-3 on 4,379 of 413,696 rows and gives negative Gamma on 77,544.

**What this implies.** So far the networks have added nothing a formula does not give more cheaply. For
European Heston, Fourier pricing is also fast and near exact. Its value to this project is as a **testbed
with known answers**. A learned operator earns its place only by adding accuracy beyond the closed
forms, or by moving to models without them. The base itself is published ([PIRanNN](https://arxiv.org/abs/2611.19792)),
so it is a baseline, not a contribution.

## 3. v1.y.z: a ladder that changes one thing per step

**Proposed boundary.** v1.y changes what surrounds the learned map: sampling, fixed base, loss, optimizer.
v2 changes the learned map: its inputs, output head or internal structure.

**Rules**

- Same data, seeds, budget and evaluation as the parent.
- Screen on seed 17. Run seeds 29 and 43 only if it passes. A pass needs all three seeds.
- Cost: about 6 Colab units per full run.
- Criteria are fixed here, before the runs they judge. Two are not blind: v1.1's was written after seed 17
  and v1.2's after its pilot. Time-value ratio is mean model over mean label at x = 0, τ > 0.05.

| Step | Hypothesis | Single change | Compare with | Pass | Units |
|---|---|---|---|---|---|
| **v1.1** sampling | The misprinted warp causes the errors | R's warp → B's | v1.0.0 | ATM price MAE at least 10% lower. Seed 17: 0.2% lower, so a fail; repeats pending | under way |
| **v1.2** signed output | Softplus causes the errors | Softplus → signed | v1.1 | Ratio 0.8–1.2. We expect a fail: the pilot matched Eq. 10 | 6 |
| **D1** ansatz test | The hard payoff causes them, not the DeepONet, optimizer or points | See below | See below | See below | 6–24, plus cells c and d |
| **v1.3** √ν base | A smooth base restores the strike source | Payoff → Black–Scholes, √ν | v1.2 | B10's criterion: beat its own bare base on headline price, Delta and KΓ, and stay accurate at the money | pending, then 12 |
| **v1.4** integrated-variance base | A better base leaves an easier problem | √ν → w | v1.3 **and** its bare base | Below the bare base on all five columns of section 2 | 6, then 12 |
| **v1.5** optimizer | Training noise, not the model, spoils the wings | L-BFGS → SOAP, same wall time | v1.4 | Headline price, Delta and KΓ each at least 25% lower | 6, then 12 |
| **v1.6** derivative loss (V2-D) | Penalizing the residual's slope improves Greeks | Add one loss term | best so far | KΓ MAE at least 25% lower; price no more than 5% worse | above 6, then above 12 |

Refinement quotas (V2-C) wait until a model beats its base. Skip v1.5 if v1.4 already beats its base
everywhere. If v1.4 and v1.5 both fail against the bare base, stop the ladder and go to v2: the additive
output is then the likely problem.

**D1, the clean ansatz test.** BeTINN's plain DeepONet beat its DeepSVM rebuild 13 times on price, but
the two setups differed in many ways. D1 uses our domain, labels and grid throughout, and signed outputs.

| Cell | Terminal condition | Setup |
|---|---|---|
| a | Hard payoff | Ours: 133k parameters, refined points, Adam + L-BFGS (this is v1.2) |
| b | Soft: no payoff in the formula, a loss at τ = 0 instead | Same as a |
| c | Hard payoff | BeTINN-like: about 3.5k parameters, 15,000 uniform points, Levenberg–Marquardt |
| d | Soft | Same as c |

- **a against b, and c against d, isolate the ansatz.** Our explanation predicts a ratio below 0.2 in a
  and c, and 0.8–1.2 in b and d. If a or c escapes, or b stays trapped, it is wrong or incomplete.
- **b against d measures everything else together.** If d's price MAE is under half of b's, separate the
  causes one at a time from b: network size, then points, then optimizer (at small size). Up to 6 units each.
- Cell d is also the plain physics-informed baseline that v2 must beat.
- Cells c and d need new code for Levenberg–Marquardt. Their cost is unmeasured.

## 4. v2.0.0: what would justify the number

A changed learned map that, on all three seeds, beats **each** of these on headline price, Delta and KΓ:

1. v1.0.0
2. the best v1.y
3. a plain physics-informed network of similar size
4. the **untrained** integrated-variance base, by at least half: price 5.6e-4, Delta 2.3e-3, KΓ 0.017

It must also break no price bound by more than 1e-6. If nothing qualifies, we publish that result.

**Candidates, in order**

1. **Learn the variance, not the price.** Put the network inside the formula: Black–Scholes at variance
   w·exp(f). Both price bounds then hold automatically, and there is no kink. To first order the exact f is
   *linear* in x, and it stays smooth and finite as τ → 0, so the network fits an easy function. Two warnings from our
   check:
   - Do not switch f off near expiry. At τ = 0.01, x = ±0.1, the exact f is −0.47 and +0.41.
   - f must be bounded. With the unbounded first-order f, 1,911 low-variance rows in the right wing
     collapse to the spot price.

   Convexity is still not guaranteed. The supervised precedent is [Sakuma](https://arxiv.org/abs/2603.07600).
2. **Give the trunk the scaled coordinate** (x + rτ)/√w, keeping an additive correction. This targets the
   narrow strip near expiry.
3. **Let time and parameters modulate the weights** (TINN, BeTINN). Reported gains over a plain PINN are
   small: 13% on price.
4. **Solve the last layer by least squares** (PIRanNN). Useful for fast refits.

Not recommended: a weak-form loss on Eq. 10. The formula cannot remove its own Delta jump. A lower bound
imposed by a hard maximum would also bring a kink back.

## 5. Usefulness: a separate and harder test

Passing section 4 makes a better model, not a useful one. Proposed targets:

- **Accuracy.** Beat the first-order formula on the headline grid: price 3.3e-4, Delta 1.6e-3, KΓ 0.015.
  Report worst cases and slices too. Delta and KΓ labels at τ ≤ 0.05 are unresolved, so make no claim there.
- **No arbitrage.** Price between max(eˣ − e^{−rτ}, 0) and eˣ, Delta in [0, 1], Gamma ≥ 0, and prices that rise with
  maturity, checked on a grid with counts and sizes.
- **Speed.** Compare at equal accuracy with a tuned, batched Fourier pricer. A rough check on a busy Mac gave
  0.23 ms for one QuantLib price and 0.011 ms per point for our network in batches of 10,000. That is
  not a fair race: a Fourier pricer can share work across strikes.
- **Hedging and calibration.** Better Greeks did not reliably improve hedging in
  [Loh and Joshi](findings/related_work_2026-12.md#the-two-papers-that-motivated-this-work). Claim neither
  without a direct test. Calibration must recover parameters, not only fit quotes.
- **Where a formula stops.** If the aim is usefulness, follow v2.0.0 with a model that has no fast exact
  pricer, such as rough or local-stochastic volatility.

Keep `sealed_inputs` closed until the candidates are frozen.

## 6. Decisions for Kieran

| # | Question | Recommendation |
|---|---|---|
| 1 | Is a new **base function** v1.y or v2? The plan says v2 | **v1.y.** It repairs a diagnosed error, adds no trainable parameters, and leaves the network alone. The case for v2 is that it changes the published formula |
| 2 | Make the untrained integrated-variance base a mandatory baseline? | **Yes**, in every table from now on |
| 3 | Run D1? | **Yes: cell b first** (6 units, small code change), with v1.2 as its partner. Build c and d after seeing b |
| 4 | Go straight to v1.4 if V2-B fails its criterion? | **Yes.** Do not repeat V2-B on more seeds unless it passes |
| 5 | What is the project's claim? | **European Heston as a testbed**: why physics losses miss a kink, and what repairs it. Drop speed and calibration claims until tested |
| 6 | Where do labels belong? | **A separate track** (V2-E), never mixed with physics-only results |

## 7. Where each plan item went

| [Research plan](deepsvm-research-plan.md) | Here |
|---|---|
| R | v1.0.0 |
| B, "v1.1" | v1.1 |
| Signed-head control | v1.2 |
| V2-A, smoothed payoff | v1.y, not scheduled: the base alone is far worse and ε needs tuning |
| V2-B, Black–Scholes base | v1.3, then v1.4 (decision 1) |
| V2-C, refinement quotas | v1.y, after a model beats its base |
| V2-D, derivative loss | v1.6 |
| V2-E, labelled anchors | Separate supervised track |
| Bound, Delta and convexity penalties | v1.y if used as losses; v2 if built into the output |
| Report's Gamma penalty, quartic, refinement and at-the-money ablations (A9) | Optional v1.0.0 history; none addresses the missing source |
| Extended L-BFGS (A9) | Not planned: ten times more iterations moved no average by more than 6% |
| Phase D and calibration | Section 5, after v2.0.0 candidates are frozen |
