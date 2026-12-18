# Independent reference convergence

- **Date** 18 December 2026
- **Scope** P02 discovery, [acceptance contract](../campaigns/2026-12-phase0/01_TARGET_STATE.md), based on P01 merge 57bda77
- **Status** Confirmation pending when this protocol was frozen

## Protocol frozen before confirmation

The point arrays and schedules are in [convergence.yaml](../../config/convergence.yaml). The pilot IDs are
`pilot-atm`, `pilot-wing`, `pilot-short` and `pilot-feller`. The confirmation
IDs are `confirm-atm`, `confirm-wing`, `confirm-itm`, `confirm-high-var`,
`confirm-short` and `confirm-feller`. The first four confirmation IDs are
ordinary. The last two remain separate stress diagnostics. The probe rejects
duplicate IDs and exact physical inputs across the three loaded arrays including
P01. The saved P01 points remain prior discovery controls. Its
`feller-fail` input uses the proposed Figure 3 fallback K=1, ν=0.04 and τ=0.25
with rounded paper column 1 parameters. These state values were assumed in A7.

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
