# Independent reference convergence

- **Date** 18 December 2026
- **Scope** P02 discovery, [acceptance contract](../campaigns/2026-12-phase0/01_TARGET_STATE.md), based on P01 merge 57bda77
- **Status** Ordinary checks passed. Five stress outputs remain unresolved.

## Protocol frozen before confirmation

The point arrays, schedules and tolerances were committed at `9ea6b86` before
the first confirmation. The pilot IDs are
`pilot-atm`, `pilot-wing`, `pilot-short` and `pilot-feller`. The confirmation
IDs are `confirm-atm`, `confirm-wing`, `confirm-itm`, `confirm-high-var`,
`confirm-short` and `confirm-feller`. The first four confirmation IDs are
ordinary. The last two remain separate stress diagnostics. The probe rejects
duplicate IDs and exact physical inputs across the three loaded arrays including
P01. The saved P01 points remain prior discovery controls. Its
`feller-fail` input uses the proposed Figure 3 fallback K=1, ν=0.04 and τ=0.25
with rounded paper column 1 parameters. These state values were assumed in A7.
[Frozen settings](../../config/convergence.yaml)

Engine comparisons require matching suite and point keys and identical
physical inputs. The price and Greek units are u = V/K, Delta = ∂V/∂S and
KΓ = K ∂²V/∂S². All tolerances are absolute in those units.

| Check | u | Delta | KΓ |
| --- | ---: | ---: | ---: |
| Fourier cutoff and node changes and independent analytic price | 1e−8 | 5e−6 | 5e−4 |
| Centered spot bump change and final discrepancy in each price engine | — | 5e−6 | 5e−4 |
| PDE space, time and domain changes and final discrepancy | 1e−4 | 1e−3 | 2.5e−2 |
| Provisional smallest effect of interest | 1e−3 | 1e−2 | 1e−1 |

The price criterion in the first row also applies to the final QuantLib order
change. The Greek columns in that row apply to Fourier refinements. The
coarser PDE budget supplies independent consistency evidence and contributes
to the overall empirical floor. It cannot establish price precision of 1e−8.
The effect sizes are working P02 discovery assumptions under Q-02. An
evaluation designed to resolve smaller effects needs measurably tighter
floors.

The ordinary pilot disagreements maximized over the required PDE checks were
2.0013e−5, 1.9018e−4 and 7.0596e−3 respectively. The rounded budgets leave
approximately 5, 5 and 3.5 times those measurements and use 10%, 10% and 25% of
the proposed effect sizes. The largest Greek final bump changes across the
four pilot points were 4.11e−7 and 2.82e−4. The allocated bump budgets round
these upward without using confirmation. The stress pilot showed a KΓ
discrepancy of 0.2832 in the short case and 0.1384 in the non-Feller case.
The ordinary precision targets still apply when a stress result is assessed.

## Methods and stopping

- **Fourier:** Binary64 half-shift midpoint integration at zero dividend yield.
  For z=1/2+it, q=1/4+t², b=κ−ρσz, d=√(b²+σ²q) on the principal branch and
  h=−q/(b+d), set a=−expm1(−dτ), w=ha/(2d), v=σ²w and
  C=κθ(hτ−2 log(1+v)/σ²), D=−qa/[2d(1+v)]. The moment is
  exp(z(x+rτ)+C+νD). Evaluate the principal log using log1p for magnitude
  and atan2 for phase. At σ=0 use w as the limiting log quotient. Integrate
  Re(moment)/q and differentiate under the integral for Delta and KΓ.
  Use cutoffs 512, 1024, 2048 with nodes fixed at 32768 and node counts
  8192, 16384, 32768 at cutoff 2048.
- **Analytic engine:** QuantLib 1.44.1 Gatheral log and Gauss–Laguerre orders
  96, 144 and 192. Use a separately priced put for parity. For dates with
  rounding, rescale the clock to the declared τ. If a=τ/(days/365), the
  engine receives (aκ,aθ,aσ,ρ,ar) and initial variance aν. This follows
  from time-changing S and using variance process aν(at), so it preserves
  both integrated variance and the discount exponent. The price, spot and
  strike are physical currency amounts in this engine.
  [QuantLib 1.44 engine source](https://github.com/lballabio/QuantLib/blob/v1.44/ql/pricingengines/vanilla/analytichestonengine.hpp)
- **Centered physical spot bumps:** Each engine calls its own price at
  S−h, S and S+h with h/S in {0.001, 0.0005, 0.00025}. Store all prices,
  differences and the ULP-based KΓ subtraction proxy. The proxy describes
  arithmetic cancellation and omits underlying price integration error.
- **PDE:** Solve the spec §2 operator directly on a uniform log-spot and
  variance grid with modified Craig–Sneyd ADI (θ=1/3). Center interior
  derivatives, retain κθ∂νu at variance zero with a forward stencil, and
  use a backward derivative and zero variance curvature at the high
  variance cap. Apply call asymptotes at the log-spot endpoints. Cell
  average at the payoff kink, then obtain u and x derivatives from a cubic
  spline and apply the physical units. Refine the (Δx,Δν) mesh intervals,
  the time step count and both domain extents in separate sweeps. Domain
  sweeps add grid intervals at fixed spacing.

Run each declared level. Apply every final two-level change and final
cross-engine discrepancy to its own budget, per point. Report a failed or
unresolved quantity with its evidence and withhold its floor. Record the
largest discrepancy among required converged checks as the empirical floor
for a passing quantity. This is an observed discrepancy, with no rigorous
error guarantee. Price bounds, Delta range and convexity use 1e−8 slack.
Expiry and strike scaling use 1e−8. At σ=0, require 1e−10 agreement with
Black–Scholes under deterministic integrated variance for both constant and
mean-reverting variance. Repeat with σ decreasing from 1e−3 to zero and
require the three differences to shrink. Reject an injected failure in which
physical V substitutes for normalized u in the scaled-strike control.

No tolerances will be relaxed after confirmation. A failed ordinary quantity
prevents a proceed decision. No fit, sealed outcomes or production labels
enter this experiment.

## Confirmation evidence

The independent analytic price test, put-call parity and all per-output
ordinary checks passed. The full signed differences, levels, engine and suite
hashes, statuses and slice counts appear in the [confirmation JSON](../campaigns/2026-12-phase0/results/P02_confirmation.json).
The [pilot JSON](../campaigns/2026-12-phase0/results/P02_pilot.json)
records the disjoint calibration for the tolerances.

| Quantity | Ordinary scored / eligible | Mean absolute discrepancy | RMSE | p95 / max with ID | Maximum empirical floor with ID |
| --- | ---: | ---: | ---: | --- | --- |
| u, independent analytic | 4 / 4 | 1.128e−16 | 1.182e−16 | 1.457e−16 · confirm-wing | 2.624e−5 · confirm-wing |
| Delta, independent PDE | 4 / 4 | 4.581e−5 | 6.469e−5 | 1.207e−4 · confirm-atm | 4.181e−4 · confirm-atm |
| KΓ, independent PDE | 4 / 4 | 1.171e−3 | 1.981e−3 | 3.921e−3 · confirm-atm | 1.707e−2 · confirm-atm |

Ordinary price changed by at most 1.111e−16 on the final cutoff comparison,
2.719e−11 on nodes, and 5.552e−17 on QuantLib order. Ordinary put-call parity
agreed within 1.666e−16. All six Fourier queries met the declared price and
Greek bounds. The seven physical spot samples per query had zero decreasing
or nonconvex segments in both price engines.

| Maximum ordinary PDE difference | u | Delta | KΓ |
| --- | ---: | ---: | ---: |
| Final space refinement | 2.624e−5 | 4.181e−4 | 1.707e−2 |
| Final time refinement | 9.005e−7 | 2.774e−6 | 7.132e−5 |
| Final domain expansion | 4.942e−12 | 7.318e−11 | 5.581e−10 |
| Finest PDE vs Fourier | 8.571e−6 | 1.208e−4 | 3.922e−3 |

| h/S | Max ordinary Fourier Delta bump discrepancy | Max ordinary QuantLib Delta bump discrepancy | Max ordinary Fourier KΓ bump discrepancy | Max ordinary QuantLib KΓ bump discrepancy | Max ordinary Γ subtraction proxy in KΓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.001 | 1.369e−6 | 1.369e−6 | 1.329e−5 | 1.329e−5 | 1.571e−10 |
| 0.0005 | 3.424e−7 | 3.424e−7 | 3.321e−6 | 3.323e−6 | 6.283e−10 |
| 0.00025 | 8.559e−8 | 8.559e−8 | 8.233e−7 | 8.289e−7 | 2.513e−9 |

The bump discrepancies shrank approximately quadratically for ordinary
cases while the subtraction proxy quadrupled as the bump halved. Measured
step error remained larger than this proxy at the tested steps. At the
short-maturity query the final Delta bump change in both engines was 1.195e−5,
above its 5e−6 budget.

| Stress point | u | Delta | KΓ |
| --- | --- | --- | --- |
| confirm-short | Accepted, floor 4.810e−5 | Unresolved, worst 1.498e−2 | Unresolved, worst 9.305e−1 |
| confirm-feller | Unresolved, worst 3.970e−4 | Unresolved, worst 1.635e−3 | Unresolved, worst 3.098e−1 |

Both stress points met the analytic price tolerance. Their unresolved
outputs have null floors because at least one required comparison exceeded
its budget. Space refinement dominated the stress PDE discrepancies while
holding time steps and computational domain fixed. The experiment varied
the x and variance mesh intervals together, so it does not establish which
axis dominates. Neither tighter cutoff nor the modest time/domain changes
can account for the observed space differences.

The independent limit controls approached Black–Scholes as σ decreased.
At σ=0, the greatest difference in either control was 8.882e−16. At the
expiry strike the price was zero and both Greeks were undefined. At the
positive-moneyness expiry point Delta was one and KΓ was zero. Scaling
physical spot and strike jointly by seven changed u, Delta and KΓ by
1.111e−16, 1.482e−13 and 4.156e−9 in QuantLib. Substituting physical V
for u created a discrepancy of 1.754 and failed the same scale check.

Across the saved P01 points the refined Fourier u differed by at most
2.998e−15, Delta by 9.859e−14 and KΓ by 1.920e−10. The P01 fixture
retains the original levels and numerical values. Only its engine and
lockfile fingerprints changed when the final probe moved to direct pinned
runtime dependencies. Replay the pre-P02 dependency identity at 57bda77.

## What this rules out

| Hypothesis | Evidence against |
| --- | --- |
| A stable analytic price establishes converged Greeks | The short-maturity analytic prices agreed while both Greeks failed independent spatial checks. |
| Enlarging the finite domain explains the observed ordinary PDE floors | The final domain changes were at least five orders of magnitude below the largest space changes. |
| A missing strike normalization goes undetected | The sevenfold rescaling failed when the test substituted currency V for u. |
| Shorter bump always improves sensitivity estimates without cost | The Gamma roundoff proxy quadrupled with every halving of the spot step. |

## Reproduction and open precision work

Use a clean checkout and the locked runtime environment. P01 replay and
importing all 11 production modules were verified with this environment.
The local gate and branch CI are reported in the [task result](../campaigns/2026-12-phase0/results/P02_result.md).

```bash
uv sync --locked --no-dev
uv run --locked --no-dev python scripts/probe_reference.py --replay
uv run --locked --no-dev python scripts/probe_convergence.py --stage pilot --replay docs/campaigns/2026-12-phase0/results/P02_pilot.json
uv run --locked --no-dev python scripts/probe_convergence.py --stage confirmation --replay docs/campaigns/2026-12-phase0/results/P02_confirmation.json
```

These schedules are starting levels for later discovery. The discrepancies
were measured on six confirmation queries in the recorded environment.
Before using
new reference values, rerun per-output refinement and independent
comparisons and retain unresolved cases with null floors. For the two
stress regimes, refine the x and variance intervals independently while
keeping the domain and time steps fixed. For the short-maturity Delta,
extend the spot-bump ladder toward smaller h/S and track the cancellation
proxy. Record that experiment separately so these frozen thresholds remain
auditable. The replay compares exact canonical numeric JSON. Other CPU or
library builds may yield a different hash and require a separately recorded
portability comparison.
