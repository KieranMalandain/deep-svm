# Roadmap: v1.0.0 to v2.0.0

21 December 2026. Order of work (Kieran): rebuild v1.0.0 faithfully, errors included; diagnose those
errors in v1.y.z; then improve the architecture in v2.y.z. Kieran **accepted** all seven
recommendations in section 6 on 2026-12-21, so the steps, the v1/v2 boundary and the v2.0.0 bar are agreed. These are model versions; the
[changelog header](../CHANGELOG.md) says how they relate to tags.
Sources: [findings](findings/), [related work](findings/related_work_2026-12.md) and [B13 evidence](campaigns/2026-12-phase-b/results/B13_evidence.json).

**In brief**

- v1.0.0 prices at the money wrongly. Its loss cannot see part of the equation.
- First repair to test: the fixed base function, not the network.
- **V2-B at full length (v1.3) passes the seed-17 screen; seeds 29 and 43 decide** (scored 22 December). It beats the
  **untrained integrated-variance base** on price and Delta, not on KΓ. We keep that base as the bar.

**Next for V2-B:** [its result](findings/v2b_production_2026-12.md) sends seeds 29 and 43 to training. One seed, a
KΓ margin over its own base of 2.5%, and that margin exists only at the last checkpoint: rule 1 fails on KΓ at all
20 saved before it.
[Seeds 29 and 43 of v1.0.0 and v1.1](findings/seeds_2026-12.md) are scored: seed 17 is typical. B12 is done: an
independent rebuild's average errors are
[consistent with](findings/external_trap_check_2026-12-21.md) the explanation in section 1, but do not prove it.

## 1. v1.0.0: the paper, rebuilt with its errors

**What it is.** Run R: five parameters into a branch, (x, ν, τ) into a trunk, price = payoff +
τ·Softplus(b·t), trained on the Heston equation with no prices. B11 found it
[faithful with listed exceptions](findings/v1_fidelity_2026-12-21.md) on all three seeds; Gamma next to the strike is the main one.

**What it gets wrong** (seed 17, full length; seeds 29 and 43 agree)

- At the strike it keeps about 9% of the true time value: 0.0104 against 0.1198.
- Delta jumps by exactly 1 at the strike, for any weights.
- KΓ barely beats predicting zero, and is 5% worse than it at the money.
- Ten times more L-BFGS cut the loss 3.7–5.3 times and moved no slice's average error by more than 6%
  (seed 17 only).

**Why.** The payoff's kink puts a point source, (ν/2)δ(x), into the equation. Automatic differentiation
never sees it, so the loss admits smooth, wrong, near-zero-loss solutions. The trained models sit close to
one of them: mean distance about 3e-4 in price. The paper's sampling formula also thins points near the
strike, but on three seeds that made no difference that matters.

**What the paper never specified:** width, latent size, skip layout, initialization, batch sizes, seeds,
precision, line search, how ν and τ were sampled, and Figure 3's states. We chose our own values.

## 2. The untrained base: the bar every model must clear

Heston with zero vol-of-vol is Black–Scholes with total variance w = θτ + (ν−θ)(1−e^{−κτ})/κ.

**Its residual is only the correlation and vol-of-vol terms.** At 20,000 random points,
u_τ − N[u] = −ρσν·u_xν − (σ²ν/2)·u_νν to 1.4e-15. The strike source is fully inside the base. V2-B's √ν
base also contains the source, but leaves one extra mean-reversion term.

**It is well behaved near expiry.** The vol-of-vol term fades like √τ. The correlation term stays bounded:
0.051 at the test state from τ = 1e-3 to 1e-6. It lives in a strip of width √(ντ), so an additive
correction gets ever finer in x.

**It is accurate.** MAE on the headline validation grid, all seed 17. R is full length with warp R. The pilots used
warp B and only 500 of 5,000 L-BFGS iterations. The full-length V2-B run is one seed, warp B, trained on CUDA.

| Model | Trained? | Price | Delta | KΓ | Price, \|x\| ≤ 0.05 | Delta, \|x\| ≤ 0.05 |
|---|---|---|---|---|---|---|
| v1.0.0 (R, full length) | yes | 1.07e-2 | 5.02e-2 | 0.270 | 9.30e-2 | 0.304 |
| Smoothed payoff ε = 0.3 (pilot) | yes | 5.02e-3 | 3.04e-2 | 0.539 | 3.53e-3 | 1.70e-2 |
| V2-B, √ν base (pilot) | yes | 4.68e-3 | 2.04e-2 | 0.303 | 1.97e-3 | 1.68e-2 |
| V2-B, √ν base (full length) | yes | **6.70e-4** | **3.63e-3** | 0.058 | **5.26e-4** | **4.50e-3** |
| Bare payoff | no | 2.04e-2 | 5.16e-2 | 0.275 | 0.103 | 0.325 |
| Bare √ν base | no | 3.25e-3 | 1.01e-2 | 0.060 | 1.42e-2 | 2.24e-2 |
| **Bare integrated-variance base** | no | 1.11e-3 | 4.62e-3 | **0.033** | 1.86e-3 | 2.35e-2 |
| Same, plus first-order term in σ | no | 3.3e-4 | 1.6e-3 | 0.015 | 1.2e-3 | 1.2e-3 |

The base respects both price bounds and has no negative Gamma on this grid. Full-length V2-B beats it on four
columns and loses KΓ. Shorter pilots beat it on at-the-money Delta (it has no skew), and Eq. 10 on deep left-wing
price, where both price errors are below 1e-6. The last row repairs the skew with one more closed-form term, at a cost (section 4).

**What this implies.** On these averages one network, full-length V2-B, adds to the formula in price and Delta
(one seed). It still loses in KΓ and the low-variance slice, to the first-order formula on four of the five columns, and breaks the
price bounds. European Heston also has fast, near-exact Fourier pricing, so here it is a **testbed with known answers**. A learned operator must add accuracy beyond the closed forms, or move to models without them. The
base is published ([PIRanNN](https://arxiv.org/abs/2611.19792)): a baseline, not a contribution.

## 3. v1.y.z: a ladder that changes one thing per step

**Boundary (agreed).** v1.y changes what surrounds the learned map: sampling, fixed base, loss, optimizer.
v2 changes the learned map: its inputs, output head or internal structure.

**Rules**

- Same data, seeds, budget and evaluation as the parent. v1.1 stays the parent even if it fails: it corrects
  a misprint.
- From v1.4 on, each step gets two verdicts: **improves on parent** and **beats bare base** (lower on all five
  columns of section 2). **The bare-base verdict controls the stop.**
- Screen on seed 17; run 29 and 43 only if it passes the controlling test. A pass needs all three.
- A full run costs about 6 units. A parent that failed has no seeds 29 and 43, so a three-seed parent verdict
  costs about 12 more ("+12 parent"). The bare-base verdict needs no parent runs.
- The 10% and 25% margins are proposals. On seeds 17, 29 and 43 the parents' headline and at-the-money errors moved
  by at most 0.6%, so both margins are far above seed spread for Eq. 10. v1.1's test was written after seed 17, and
  v1.2's after its pilot.

"Ratio" is mean model over mean label time value at x = 0, τ > 0.05.

| Step, parent | Hypothesis | Single change | Proposed test | Units |
|---|---|---|---|---|
| **v1.1**, v1.0.0 | The misprinted warp causes the errors | Warp R → B | ATM price MAE 10% lower at all three seeds. **Fail:** 0.2% and 0.1% lower, then 0.1% higher | done |
| **v1.2**, v1.1 | Softplus causes them | Softplus → signed | Ratio 0.8–1.2. The pilot failed | 6, with D1 |
| **v1.3**, v1.2 | A smooth base restores the source | Payoff → √ν base | B10's: beat its bare base on headline price, Delta, KΓ; accurate at the money. **Passes the seed-17 screen; seeds 29 and 43 decide** (KΓ passes at the last checkpoint only) | seeds 29, 43: 12 |
| **v1.4**, v1.3 | A better base leaves an easier problem | √ν → w | Parent: headline price, Delta, KΓ 25% lower. Base: rule above | 6 + 12 (+12 parent) |
| **v1.5**, v1.4 | Poor optimization spoils the wings | SOAP replaces the L-BFGS phase: same Adam phase, frozen points and wall time | As v1.4 | 6 + 12 (+12 parent) |
| **v1.6**, best | A derivative loss (V2-D) improves Greeks | Add mean (∂ₓ residual)² | Parent: KΓ 25% lower, price at most 5% worse. Base: rule above | above 6 + 12 |

**Stop rule.** If v1.4 beats the bare base, v1.5 is optional. If both fail against it, go to v2, even if they
improved on their parents. v1.6 and refinement quotas (V2-C) need a parent that beats its base.

**v1.6's weight** makes the new term equal the interior loss at the parent's final seed-17 checkpoint, so
neither dominates there. It is kept for all seeds. Failure rules out only that weight.

**D1, after v1.4.** B05M is already the tighter test of the kink: with network, sampler, optimizer and τ factor
unchanged, time value was 0.010 with the kinked base and 0.114–0.122 with smooth ones (label 0.120). D1 asks
why BeTINN's plain DeepONet beat its DeepSVM rebuild 13 times on price, and gives v2 its plain baseline.

| Cell | Model | Setup |
|---|---|---|
| a | Payoff + τ·(b·t), as v1.2 | Ours |
| b | b·t, with a payoff loss at τ = 0 | Ours |
| d | Same as b | BeTINN-like: about 3.5k parameters, 15,000 uniform points, Levenberg–Marquardt |

- **Fixed beforehand:** b and d use 100,000 points at τ = 0 with weight 1 (BeTINN uses 100,000 for each
  initial and boundary condition). All cells use our domain, labels and grid.
- **a against b is not a pure ansatz test.** It also drops the τ factor and adds a loss term. We expect a ratio
  below 0.2 in a and 0.8–1.2 in b. Between 0.2 and 0.8 is inconclusive, and so is b if its payoff RMSE at
  τ = 0 exceeds 0.01: a badly balanced loss refutes nothing. Below 0.2 with a good fit counts against it.
- **b against d:** if d's price MAE is under half of b's, change size, points and optimizer one at a time.
- **Cost:** 6 each for a and b, up to 18 for that follow-up. Cell d needs new code; its cost is unmeasured.

## 4. v2.0.0: what would justify the number

Agreed (decision 7): a changed learned map that beats **each** of these on headline price, Delta and KΓ, on
all three seeds:

1. v1.0.0
2. the best v1.y
3. a plain physics-informed network of similar size
4. the **untrained** integrated-variance base, by at least half: price 5.6e-4, Delta 2.3e-3, KΓ 0.017
5. the **untrained** first-order formula: price 3.3e-4, Delta 1.6e-3, KΓ 0.015

Item 5 is the stricter, but not a valid price surface: it breaks the lower bound by more than 1e-3 on 4,379
rows and has negative Gamma on 77,544.

v2.0.0 must break neither bound, max(eˣ − e^{−rτ}, 0) or eˣ, by more than 1e-6. If nothing qualifies, publish that.

**Candidates, in order**

1. **Learn the variance, not the price.** Put the network inside the formula: Black–Scholes at variance
   w·exp(f). Both price bounds then hold automatically, and there is no kink. To first order the exact f is
   linear in x and finite as τ → 0. That it is easier to fit is a **hypothesis**. Risks:
   - Its slope in x tends to −ρσ/(2ν), up to 47.5 at ν = 0.01.
   - Price barely depends on f where time value is tiny: below 1e-7 on 35% of headline rows.
   - f must be bounded. The unbounded first-order f gives price errors above 0.05 on 1,911 right-wing rows.
   - f must not be switched off near expiry. At τ = 0.01, x = ±0.1, the exact f is −0.47 and +0.41.

   Convexity is not guaranteed. The supervised precedent is [Sakuma](https://arxiv.org/abs/2603.07600).
2. **Give the trunk the scaled coordinate** (x + rτ)/√w, with an additive correction, for the strip near expiry.
3. **Let time and parameters modulate the weights** (TINN, BeTINN). Price gain over a plain PINN: 13%.
4. **Solve the last layer by least squares** (PIRanNN). For fast refits.

Not recommended: a weak-form loss on Eq. 10, which cannot remove its own Delta jump, or a lower bound imposed
by a hard maximum, which brings a kink back.

## 5. Usefulness: a separate and harder test

Proposed targets, beyond section 4:

- **Accuracy.** Beat the first-order formula in every slice, not only on average, and report worst cases. Delta
  and KΓ labels at τ ≤ 0.05 are unresolved, so claim nothing there.
- **No arbitrage.** Price bounds, Delta in [0, 1], Gamma ≥ 0 and prices rising with maturity, checked on a grid.
- **Speed.** Compare at equal accuracy with a tuned, batched Fourier pricer. Not measured yet.
- **Hedging and calibration.** Claim neither without a direct test: better Greeks did not reliably improve
  hedging in [Loh and Joshi](findings/related_work_2026-12.md#the-two-papers-that-motivated-this-work).
- **Next problem.** Follow v2.0.0 with one that has no fast exact pricer, is solved many times, and takes a curve or
  surface as input. To be scoped after the v1.0.0 release (Kieran, 2026-12-21), before any training. First candidate:
  American options on futures or spreads with seasonal stochastic volatility; then storage and swing contracts. The
  scoping must check prior work, set the baselines (simulation, grid solver, a network trained on solver prices) and
  say what result would rule the idea out. Public data and models only.

Keep `sealed_inputs` closed until candidates are frozen.

## 6. Decisions (Kieran accepted every recommendation, 2026-12-21)

| # | Question | Recommendation |
|---|---|---|
| 1 | Is a new **base function** v1.y or v2? The plan says v2 | **v1.y.** It repairs a diagnosed error and leaves the network alone. Against: it changes the published formula |
| 2 | Make the untrained integrated-variance base a mandatory baseline? | **Yes**, in every table |
| 3 | Run D1? | **Yes, after v1.4.** Aim it at b against d and v2's plain baseline. v1.4 needs a small `src/` change, as its own task |
| 4 | Go straight to v1.4 if V2-B fails its criterion? | **Yes.** No more V2-B seeds unless it passes |
| 5 | What is the project's claim? | **European Heston as a testbed**: why physics losses miss a kink, and what repairs it. Claim no speed or calibration gain until tested |
| 6 | Where do labels belong? | **A separate track** (V2-E), never mixed with physics-only results |
| 7 | How high is the v2.0.0 bar? | **Beat both untrained formulas**, the integrated-variance base by half. Easier option: that base alone |

## 7. Where each plan item went

| [Research plan](deepsvm-research-plan.md) | Here |
|---|---|
| R; B; signed-head control | v1.0.0; v1.1; v1.2 |
| V2-A, smoothed payoff | v1.y, not scheduled: weaker base, and ε needs tuning |
| V2-B, Black–Scholes base | v1.3, then v1.4 (decision 1) |
| V2-C, quotas; V2-D, derivative loss | v1.y, after a model beats its base; v1.6 |
| V2-E, labelled anchors | Separate supervised track |
| Bound, Delta and convexity penalties | v1.y if used as losses; v2 if built into the output |
| A9 ablations, extended L-BFGS | Optional history; none addresses the missing source |
| Phase D and calibration | Section 5, after candidates are frozen |
