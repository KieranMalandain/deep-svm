# Which problem comes after Heston? · 22 December 2026

Task C03, revised after independent review. Reading only: no training, no model code. Sources and how far each was read are
in the [result file](../campaigns/2026-12-v1y/results/C03_result.md). **Source** marks what a paper says; **inference** marks our
reading. "Scratch check" marks small calculations we ran outside the repo.

## Answer

**Do not start another physics-only pricing campaign now.** Finish v1.y and publish the diagnosis: why the loss misses a
kink, and what repairs it.

- **One or two state variables:** labels are cheap enough that we see no reason to expect physics-only training to win. High confidence.
- **Five or more assets with early exercise: open, not ruled out.** We advise against it now because it is costly, the rivals are
  strong and the input is not a curve. Reopen it only if the break-even test below favours physics.
- **Storage and swing across forward curves** is a separate project with a different method, a learned exercise policy. It
  starts only if it passes its solver gate.

We found no fair test showing an advantage for physics-only training in these problems. That is **absence of evidence**, not
evidence that none exists. It also concerns physics **alone**. As an extra term beside labels, physics has positive evidence
(Wang et al., below).

**Drop the first candidate for futures options:** little is left there for a network to learn.

## Ranking

| Rank | Candidate | No fast pricer? | Solved often? | Curve or surface input? | Gap in prior work? | Physics-only beats its best rival? |
|---|---|---|---|---|---|---|
| 1 | **Stop at the diagnosis** | – | – | – | The missing-source explanation is ours to publish; others are close | Not needed |
| 2 | Storage and swing, across curves | Only with 3+ price factors | Assumed; no public count found | **Yes** | **Yes, as far as we found** | Not expected. A policy objective needs no labels either |
| 3 | American options on many assets, across parameters | **Yes**, from about 4 state variables | Assumed, for structured products | No | Partly | **Open; the best case for it** |
| 4 | American equity options from a whole volatility surface | No: one space dimension | **Yes** | **Yes** | No: done with labels in 2025 | Not expected |
| 5 | Local-stochastic volatility calibration, autocallables | Partly | **Yes** | **Yes** | No: done with labels in 2026 | Alone, not expected; as an extra term it helps |
| 6 | American options on futures or spreads, seasonal stochastic volatility | No for futures; spreads unclear | **Yes** | Yes | Narrow | Not expected for futures |

## What do labels cost?

This decides the low-dimensional cases. Ahmad and Khan (2026) took about 65 minutes to train one physics network for American
options across strikes, rates and volatilities. What that time buys in labels depends on the problem:

| Problem | Time per solve (source) | Solves in 65 minutes, no training time (inference) |
|---|---|---|
| One asset, constant volatility, 200×200 grid | 3.0 ms (Ahmad and Khan, Table 4) | About 1.3 million |
| One asset, volatility surface, 200×200 grid | 1.2 s per option, on a laptop CPU (Ding et al., Table IV) | About 3,300 |
| Two state variables, local-stochastic volatility | 512 ms (Wang et al., Table 3) | About 7,600 |

The labelled network must train inside the same budget, so halve these for an equal split. Each solve still gives prices
over a whole grid of states, and Ding et al. needed only 5,000 labels for 1.7% price error. The 400-fold gap between the
first two rows looks like implementation, not mathematics (inference).

**Labels can also be noisy.** One simulated payoff per input is an unbiased label, and a whole training set costs about as
much as one Monte Carlo price (Huge and Savine). This weakens the high-dimensional argument for European-style payoffs. It does
**not** carry over directly to early exercise, which first needs an exercise rule.

**Evidence for physics.** Chen et al. (2026) found physics-only training matched or beat data on Burgers and shallow water, up
to 1,024 and about 512 solved examples. With one scalar input, 8 examples were already competitive. They compare at set
training steps, not equal time, and do not report the cost of making the data.

**The one finance comparison** we found is a preprint on a two-asset option with a known formula: similar RMSE, 0.0022 with labels
and 0.0025 without, but 233 seconds of training against 19,262, before a 9,738-second search for settings. Weak evidence.

## The candidates

### 6. American options on futures or spreads

- **Who.** Exchange-listed: ICE's WTI option is American on a future. CME reports record WTI option volume of 320,000
  contracts a day in Q1 2026 (search excerpt; page did not load).
- **Standard method.** Fourier pricing for the European part, which seasonal Heston keeps (Arismendi et al.), plus a
  constant-volatility estimate of the early-exercise premium.
- **Why it falls.** Those two pieces are cheap, so a network has only the **stochastic-volatility part of the premium** left to
  learn, and two state variables suit a grid. That this part is small is our **untested inference**.
- **How big is the whole premium?** Near the money and up to a year, small: 0.28% of option value for gas and
  0.26% for corn. These are Barone-Adesi–Whaley **model estimates**, for strikes within 10% and 15 to 365 days, not observed
  prices. It is **not** small elsewhere. Our scratch tree at a 4.5% rate gives about 1% at the money at one year, 4% at three years,
  and 12% to 25% at five years with the forward at twice the strike.
- **Spreads.** European spreads have Fourier methods. We found no American version with seasonal stochastic volatility, and no
  measure of its premium.

### 4. American equity options from a volatility surface

This turns listed American prices into European ones before calibration. Lind and Gatheral (2025) already do it with a network
that takes the surface's shape, and Ding et al. (2025) price American puts from surface parameters, with poor Gamma where it
jumps. Better accuracy is possible, but a careful supervised paper would supply it.

### 5. Local-stochastic volatility and autocallables

Wang et al. (2026) calibrate in 0.6 ms against 98.5 ms for a particle method. With residual terms beside labels
they saw no arbitrage violations, against 2.9% without: **positive evidence for physics as an extra term**, though on synthetic
data with 12 test surfaces in the main suite. Numerix (2026) prices autocallables from up to 480 volatilities. A small public project would be late.

### 3. American options on many assets

- **Label-free pricing works, one contract at a time.** Deep Galerkin priced geometric-basket Americans in 3 to 200
  dimensions within 0.22%. Time Deep Gradient Flow handles up to five assets, Heston included, in 1.3 to 3.6 hours of training.
- **Across parameters, the record is thin.** Gatta et al. (2023) did it for one asset only. With three and four assets at fixed
  parameters, some of their seeds failed badly. Glau and Wunderlich did it for European baskets: 59 minutes for eight assets, 0.41%
  error on their benchmark. A public repository, Deep-EEP-PINN, reports 50 assets, unreviewed, with fixed parameters listed per benchmark.
- **Rivals need no solver labels either.** The CARLOS stopping network takes 9 to 451 seconds per contract. BSDE methods reach 100
  assets (Starr, 820–1,660 seconds each) and whole Bermudan portfolios (Negyesi and Oosterlee).
- **It can be checked.** Under Black–Scholes a geometric basket reduces to one dimension, which a grid solves. So
  the case against is cost, rivals and the lack of a curve input, not a missing reference.

### 2. Storage and swing contracts

- **Who.** Gas storage operators, utilities and traders. Daily revaluation is our assumption.
- **Standard method.** Regression on simulated paths: about 4 minutes on a small swing contract, against 21 seconds
  for the trained policy of Lemaire, Pagès and Yeo.
- **The gap.** Their policy is retrained when the market moves: 85 seconds, plus 77 to value, for a daily one-year contract. Reusing
  the old one after a flat curve shifted up 10% lost about 1.1% of value for one design and 0.5% for the other. That was a
  **parallel** shift; a change of shape is untested. We found no policy trained once across forward curves.
- **What undermines it.** Scratch check, two laptop threads, simple storage: one-factor backward induction took
  **85 ms per curve at 0.1% error**, two-factor about **3 seconds**.
- **Do more factors matter? Sources disagree.** Boogert's slides say extra factors barely change expected value. Bjerksund,
  Stensland and Vagstad (2011) report that six factors with a simple rule capture much more flexibility value than one
  factor solved optimally. If they are right, small models are not enough and this candidate is stronger.
- **A warning.** Warin found one network per date matches dynamic programming, while one shared network lost about a quarter
  of the value.

## The break-even test, after v1.4

A plain physics-against-labels race on Heston would settle little: its labels are almost free, so a loss for physics is
expected. Ask instead **how expensive a solve must be before physics-only pays**.

- **Physics arm:** reuse the v1.4 run, seed 17. Its time is T_phys, about 44 minutes if like V2-B.
- **Label arms:** same network and integrated-variance base, prices only, at N = 64, 256, 1,024 and 4,096 parameter sets. The four
  arms **share** one run's budget. T_label is one arm's training time.
- **N\*** is the smallest N within 10% of physics on headline price **and** KΓ.
- **Report c\* = (T_phys − T_label) / N\***, the cost per solve above which physics-only pays.

| Result | Meaning |
|---|---|
| Neither side beats the untrained base on both price and KΓ | Void. A real risk: V2-B missed that base on KΓ |
| c\* above about 10 s | Stopping confirmed for low dimensions |
| c\* below about 0.5 s, or no N matches | Reopen many-asset American options |
| Between | Run a second seed |

With an equal split, N\* = 64, 256, 1,024 and 4,096 give c\* of about 31, 8, 2 and 0.5 seconds, so only four answers are
possible. Giving each label arm a quarter of the time, and scoring KΓ with price labels only, both favour physics.

**Rules.** This is labelled training, so it belongs on the separate supervised track (roadmap decision 6) and **needs Kieran's
agreement**. Generate fresh training labels, disjoint from validation. Validation labels stay on the Mac; `sealed_inputs` stays
closed. Cost: about 6 units.

**It guides the many-asset case; it does not prove it.** The direct test is a five-asset geometric American basket across
parameters: physics-only against one stopping policy at equal time, both scored against the one-dimensional grid. It needs new code,
and costs more than 6 units, unmeasured.

## The cheapest test that could rule each out

| Candidate | Experiment | Ruled out if |
|---|---|---|
| Storage, swing | **No network.** Batched three-factor backward induction, 100 seasonal curves | 0.1% of value in 1 s or less per curve on the A100 |
| Many-asset American | The direct test above | Physics-only is less accurate than the stopping policy |
| Equity American | Time 100,000 grid solves on the Mac, batched | Under one hour |
| Local-stochastic volatility | Residual-only version, synthetic surfaces | Leverage error above 0.0735, a single particle run's in Wang et al. |
| Futures | 200 parameter sets, **including five-year maturities, high rates and deep in-the-money strikes**: American grid against Fourier plus constant-volatility premium | Gap under 0.1% of price on 95% of cases |
| Spreads | The same, with simulation bounds | Gap under 0.5% on 95% of cases |

**Why 1 second for storage.** A policy pays only after (training time ÷ solver time per curve) curves. At 1 second, a
44-minute policy needs about 2,600 curves to break even; at 10 seconds, about 260.

## Data and cost

Units are guesses, except that one full run here is about 6 Colab units.

| Candidate | Must also beat | Public data and models | Mac | Colab A100 |
|---|---|---|---|---|
| Storage, swing | Regression; a policy retrained per curve; rolling intrinsic | Seasonal multi-factor model. EIA futures cover four contracts and end in April 2024, so curves are partly synthetic | Labels and gate | 10–30 |
| Many-asset American | Regression with bounds; stopping and BSDE networks | Black–Scholes or Heston baskets | Reference only | 30+ |
| Equity American | Network on grid prices | Surface parameters; no free full quote history confirmed | Enough | Under 6 |
| Local-stochastic volatility | Particle method; Wang et al. | Synthetic | Partly | 20+ |
| Futures, spreads | Two-dimensional grid | Published seasonal parameters | Enough | Under 6 |

## What carries over

| Piece | Carries to |
|---|---|
| Kink diagnosis | Any pointwise residual loss. Early exercise adds a **jump** in Gamma at a moving boundary, not a point source |
| Base function | European price as base for American options. Little use for storage |
| Evaluation: bounds, untrained baselines, regional errors, sealed cases | **Everything** |

## The strongest case against this advice

The many-asset question is open, label-free pricing already works there per contract, and a geometric basket gives a known answer.
Nobody we found has fairly tested it across parameters. Waiting may let someone else do so.

## What would change it

1. The break-even test favours physics: scope many-asset American options.
2. The three-factor storage solver is too slow **and** a third factor changes contract value by over 1%: scope a policy across curves.
3. A published test shows label-free training beating stopping networks at equal cost.

A standing caution: 60 of 76 papers claiming machine learning beats a standard solver on fluid equations used a weak baseline
(McGreivy and Hakim). Here, full-length V2-B ([C01](v2b_production_2026-12.md), seed 17) beats our untrained integrated-variance
formula on headline price and Delta but not KΓ, and the untrained first-order formula still beats it on all three.
