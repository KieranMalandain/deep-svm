# Which problem comes after Heston? · 22 December 2026

Task C03. Reading only: no training, no model code. Sources and how far each was read are in the
[result file](../campaigns/2026-12-v1y/results/C03_result.md). **Source** marks what a paper says; **inference**
marks our reading of it. "Scratch check" marks two small timings and one tree calculation we ran, not repo code.

## Answer

**Stop the physics-only pricing line at the diagnosis.** Finish v1.y, and v2 only as Heston testbed work, then publish
why the loss misses a kink and what repairs it. We found no candidate where training on the equation alone has a shown
advantage over the best alternative. Confidence: high for the low-dimensional problems, moderate overall.

If a useful product matters more than the physics loss, the one problem worth a further test is **storage and swing
valuation across forward curves**. It would be a different method: a learned exercise policy, not a learned equation.

**The first candidate should be dropped for futures options.** Early exercise there is worth too little.

## Ranking

| Rank | Candidate | No fast pricer? | Solved often? | Curve or surface input? | Gap in prior work? | Physics-only beats solver labels? |
|---|---|---|---|---|---|---|
| 1 | **Stop at the diagnosis** | – | – | – | The missing-source explanation is ours to publish; others are close | Not needed |
| 2 | Storage and swing, across curves | Only with 3+ price factors | Plausible, no public count found | **Yes** | **Yes, as far as we found** | No. A policy objective needs no labels either |
| 3 | American options on many assets, across parameters | **Yes**, 4+ state variables | Yes, for structured products | Not naturally | Partly | **Unproven; the best case for it** |
| 4 | American equity options from a whole volatility surface | No: one grid solve is milliseconds | **Yes** | **Yes** | No: done with labels in 2025 | No |
| 5 | Local-stochastic volatility calibration and autocallables | Partly | **Yes** | **Yes** | No: done with labels in 2026 | No, but it helps as an extra term |
| 6 | American options on futures or spreads, seasonal stochastic volatility | No for futures; spreads unclear | **Yes** | Yes | Narrow | No |

## Does physics-only training beat a network trained on solver prices?

Three facts decide most cases.

1. **One grid solve is thousands of labels.** It returns the price at every spot, variance and time. A 2026
   parameterized physics network for American options took 65 to 71 minutes to train. Its own Table 4 times a
   200×200 finite-difference solve at 3.0 ms (source). So 65 minutes buys about 1.3 million solves (inference).
   Its put version also used solver values on a boundary, so it was not label-free.
2. **Labels need not be accurate prices.** One simulated payoff per input is an unbiased label, and a whole training
   set costs about as much as one Monte Carlo price (Huge and Savine, section 1). This removes the usual high-dimensional
   argument for European-style payoffs. It does **not** carry over directly to early exercise, which first needs an
   exercise rule.
3. **The best evidence for physics comes from other fields.** Chen et al. (2026) found physics-only training matched
   or beat data on Burgers and shallow water, up to 1,024 and about 512 solved examples. With one scalar input, 8
   examples were already competitive. They do not report the cost of making the data. Pricing models usually
   have few parameters, which is the case that favours labels (inference).

The one finance comparison we found, a preprint on a two-asset option with a known formula, is weak evidence for labels:
similar RMSE (0.0022 against 0.0025), but 233 seconds of training against 19,262, before a 9,738-second search for settings.

| Candidate | Verdict | Why |
|---|---|---|
| Storage, swing | **No** (high confidence for 1–2 factors) | Backward induction gives exact labels cheaply. The rival is a policy trained on simulated value, which needs no labels and gives a lower bound |
| Many-asset American | **Possible** (low confidence) | No grid, and labels need an exercise rule. But stopping and BSDE networks also need no solver labels, so they are the rival to beat |
| Equity American | **No** (high) | One space dimension |
| Local-stochastic volatility | **No** alone (moderate) | Residual terms helped a labelled network: no arbitrage violations seen, against 2.9% without them |
| Futures, spreads | **No** for futures (high); unclear for spreads | Two state variables, or three to five for spreads |

## The candidates

### 6. American options on futures or spreads

- **Who and how often.** Exchange-listed: ICE's WTI option is American with a futures underlying. CME reports
  record WTI option volume of 320,000 contracts a day in Q1 2026 (search excerpt; page did not load).
- **Standard method.** Fourier pricing for the European option, plus a constant-volatility estimate of the
  early-exercise premium. Seasonal Heston keeps that Fourier formula (Arismendi et al.).
- **Why it falls.** In their data the average premium was **0.28% of option value for natural gas and 0.26% for corn**
  (2007–2010, up to one year, strikes within 10%). Our scratch tree gives 0.05% to 1.26% for calls at rates of 2% and
  4.5%. The network would only improve the *stochastic-volatility part* of that premium. Seasonal variance itself cut
  out-of-sample implied-volatility error by 3.1% for gas and 5.2% for corn.
- **Spreads.** European spreads have Fourier methods under these models. We found no American version with seasonal
  stochastic volatility, but also no evidence that its premium matters.
- **Prior work.** A 2026 physics network handles American Heston, for one parameter set and with no timings.

### 4. American equity options from a volatility surface

This turns listed American prices into European ones, for every name, before calibration. Lind and Gatheral
(*Quantitative Finance*, 2025) already do it with a network that takes the surface's shape. Ding et al. (2025) price
American puts from surface parameters with 5,000 finite-difference labels: 1.7% price error, poor Gamma where it jumps.
There is room for better accuracy, but a careful supervised paper would fill it.

### 5. Local-stochastic volatility and autocallables

Wang et al. (2026) calibrate in 0.6 ms against 98.5 ms for a particle method, on synthetic data. A 512 ms exotic solve
then limits the whole workflow to a 1.15–2.53 times speedup. Numerix (2026) prices autocallables from 96 volatilities,
or 480 for five stocks, claiming 1,000–10,000 times faster than simulation. Both train on solver or simulation output. A small public project
would be late here.

### 3. American options on many assets

- **Standard method.** Regression on simulated paths, or a stopping network trained per contract. A 2026 method,
  CARLOS, takes 9 to 451 seconds per contract, matching grid prices within 0.5% in one and two dimensions.
  A 2025 BSDE thesis takes 820–1,660 seconds each for up to 100 assets, on geometric baskets.
- **Gap.** Glau and Wunderlich trained one physics network across parameters in 59 minutes for eight assets, European
  only: 0.41% error on their benchmark. We found no verified American version. One public code repository claims it for
  50 assets, unreviewed; we did not test it.
- **Fit.** A payoff kink in several dimensions is where our diagnosis would matter. But the input is a parameter list,
  not a curve, and accuracy is hard to check without tight upper and lower bounds.

### 2. Storage and swing contracts

- **Who.** Gas storage operators, utilities and traders. The forward curve, its volatility and the physical limits
  drive value (Boogert). We found no public count of how often contracts are revalued; daily is our assumption.
- **Standard method.** Regression on simulated paths. Lemaire, Pagès and Yeo report about 4 minutes for it on a small
  swing contract, against 21 seconds for their trained policy.
- **The gap.** Their policy is retrained when the market moves: 85 seconds plus 77 to value, for a daily one-year
  contract. Reusing the old one after a 10% curve move loses about 1.1% of value for one design and 0.5% for the other (our
  arithmetic, their Tables 8 and 9). We found no policy or operator trained once across forward curves.
- **What undermines it.** Scratch check on two CPU threads of a laptop, simple storage, 365 days: one-factor
  backward induction took **85 ms per curve at 0.1% error**, and two-factor about **3 seconds**. Neither needs a
  network. Boogert's three-factor study found that more factors widen the spread of outcomes but do
  not really change expected value, although the exercise rule must see all of them.
- **A warning.** Warin found one network per date matches dynamic programming, while one shared network lost
  about a quarter of the value (3,702 against 4,938).

## Baselines, data and cost

Unit costs are our estimates; one full training run here is about 6 Colab units.

| Candidate | Must beat | Public data and models | Mac | Colab A100 |
|---|---|---|---|---|
| Storage, swing | Batched backward induction; regression; a policy retrained per curve; rolling intrinsic | Seasonal multi-factor model. EIA futures: four contracts only, ending April 2024, so curves must be partly synthetic | Labels and gate | 10–30 units |
| Many-asset American | Regression with dual bounds; stopping network; BSDE | Black–Scholes or Heston baskets | Too slow | 30+ units |
| Equity American | Grid solver; network on its labels | Surface parameters; no free full quote history confirmed | Enough | Under 6 units |
| Local-stochastic volatility | Particle method; Wang et al. | Synthetic | Partly | 20+ units |
| Futures, spreads | Fourier plus constant-volatility premium; 2-D grid | Published seasonal parameters | Enough | Under 6 units |

## The cheapest experiment that could rule each out

| Candidate | Experiment | Ruled out if |
|---|---|---|
| **Stop** (the recommendation) | On Heston, same network and integrated-variance base, seed 17: physics-only against price labels, equal total time **including label generation**. One extra run after v1.4, about 6 units | Physics-only is no worse on headline price **and** KΓ. If it is over twice as bad on both, stopping is confirmed for low dimensions. Between: inconclusive |
| Storage, swing | **No network.** Batched three-factor backward induction, 100 seasonal curves | It reaches 0.1% of value in 1 second or less per curve on the A100. **We expect this is close** |
| Many-asset American | Five assets, 100 parameter sets: physics-only against one stopping policy trained across them, equal time | Physics-only is not closer to the midpoint of the dual bounds, or the bounds are wider than 0.5% |
| Equity American | Time 100,000 grid solves on the Mac | Under one hour: labels win |
| Local-stochastic volatility | Residual-only version on synthetic surfaces | Leverage error above 0.0735, a single particle run's error in Wang et al. |
| Futures | 200 parameter sets: American grid price against Fourier plus constant-volatility premium | Gap under 0.1% of price on 95% of cases |
| Spreads | The same, with simulation bounds | Gap under 0.5% on 95% of cases |

## What carries over

| Piece | Carries to |
|---|---|
| Kink diagnosis | Any pointwise residual loss. Early exercise adds a **jump** in Gamma, not a point source, at a moving boundary |
| Base function | European price as base for American options. Little use for storage, whose value is not a payoff smoothed by diffusion |
| Evaluation: bounds, untrained baselines, regional errors, sealed cases | **Everything**, including storage |

## The strongest case against stopping

The low-dimensional verdicts say nothing about early exercise with five or more state variables. There a grid is out of
reach, labels need an exercise rule, and Chen et al. show physics-only training can win outside finance. Nobody we found has
run that comparison fairly, so stopping leaves a real question open. We still advise it: the rival there is a
stopping network, not a solver, and there is no curve input or known-answer testbed to protect us from fooling ourselves.

## What would change this

1. Physics-only wins the Heston test above. Then go to many-asset American options.
2. The three-factor storage gate fails to rule the problem out, **and** a public three-factor calibration changes contract
   value by more than 1% against two factors. Then scope a policy trained across curves.
3. A published test shows label-free training beating stopping networks at equal cost.

A standing caution: 60 of 76 papers claiming machine learning beats a standard solver on fluid equations used a weak
baseline (McGreivy and Hakim). Our own untrained formula beating every trained model is the same lesson.
