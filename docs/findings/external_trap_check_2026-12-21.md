# Does the c_b trap predict an independent group's DeepSVM errors? (B12, 21 December 2026)

**Verdict under the criteria fixed in the task file: Supported.** The function payoff + c_b, with no network and
no fitted number, has price and Delta MAE within 1.2% of those reported for an independent DeepSVM reimplementation
(the limit was 10%). K*Gamma and u_nu, which do not decide the verdict, are within 3.2%.

Sources: the external numbers are Table 18 of Lara Rangel and Vazquez Mendoza, "Beyond Time Induction"
(arXiv 2610.19254v1), Appendix E.6, with the domain of Appendix C.1. Ours come from
`scripts/probe_external_trap.py`; all are in
[B12_evidence.json](../campaigns/2026-12-phase-b/results/B12_evidence.json). No model was trained or loaded.

## What was scored

- **Trap:** u = max(e^x - 1, 0) + c_b, with c_b = r int_0^tau (u_x - u) ds on the true Heston solution. It solves
  c_tau - N[c] = r 1{x > 0}, c(0) = 0: the equation the pointwise residual poses, which lacks the strike source
  (nu/2) delta(x) ([B03](mac_pilot_2026-12-20.md) section 8, [B05](seed17_production_2026-12-21.md)).
- **Bare payoff:** the same with c_b = 0, the null "the network added nothing".
- **Domain:** tau [0, 5], x [-2, 2], nu [0.1, 1], r [0, 0.2], rho [-0.9, 0.1], kappa [0.5, 3], theta [0.01, 1],
  sigma [0.1, 1], independent uniform. Feller-failing draws (12.6%) are kept. Their frozen panel is not published,
  so five panels of 10,000 points (seeds 0 to 4) stand in for it.

## Result

MAE, mean ± standard deviation across our five panels. The external ± is across their training seeds.

| quantity | Table 18 | trap | trap / Table 18 | bare payoff | payoff / Table 18 | trap panel range |
|---|---|---|---|---|---|---|
| price | 0.1258 ± 0.0004 | 0.1244 ± 0.0012 | 0.989 | 0.2182 ± 0.0024 | 1.735 | 0.1232 to 0.1263 |
| Delta | 0.2073 ± 0.0003 | 0.2054 ± 0.0009 | 0.991 | 0.2319 ± 0.0013 | 1.119 | 0.2040 to 0.2063 |
| K*Gamma | 0.376 ± 0.002 | 0.388 ± 0.003 | 1.032 | 0.449 ± 0.006 | 1.194 | 0.382 to 0.391 |
| u_nu | 0.0567 ± 0.0004 | 0.0580 ± 0.0006 | 1.024 | 0.0476 ± 0.0005 | 0.839 | 0.0572 to 0.0589 |

All five panels pass the 10% test on all four quantities. The bare payoff fails it on all four.

The gap to Table 18, in units of our panel-to-panel standard deviation, is about 1.2 (price), 2 (Delta), 4 (K*Gamma)
and 2 (u_nu). So price is within panel sampling and K*Gamma is probably not: their network is near the trap on these
averages, not shown to be equal to it.

At the money (|x| <= 0.05, 2.5% of points) the trap's MAE is 0.338 (price), 0.496 (Delta), 0.625 (K*Gamma) and 0.115
(u_nu), against 0.124, 0.205, 0.388 and 0.058 overall. The paper says its DeepSVM errors concentrate there but gives no
at-the-money number for that model in Table 18, so this agrees in direction only.

## Why this could be coincidence, and what it is not

- **Only aggregates are compared.** Four averages over a wide domain, not pointwise predictions. Their weights and
  predictions are not available. A different failure with similar average size would pass.
- **Delta discriminates weakly.** The bare payoff is only 12% above Table 18, 2 points outside the limit. Price is the
  test that separates the trap (0.99) from "nothing learned" (1.73).
- **u_nu favours neither cleanly.** The bare payoff has a smaller u_nu error than the trap, so a low u_nu MAE is not by
  itself a sign of accuracy. The reported value is close to the trap's, not the payoff's.
- **The trap is not exactly zero loss on their problem.** Their boundary terms ask for u = 0 at x = -2 and
  u_x = e^2 at x = 2. On 1,000 points the trap misses these by 1.5e-3 and 1.1e-2 on average. The true solution misses
  them by more (1.0e-2 and 3.9e-2), so those terms pull toward the trap more than toward the truth, but the minimiser of
  their loss need not be c_b. Their R^4 term, strike sampling and refinement are not modelled here.
- **Cause is not isolated.** The paper attributes part of the at-the-money Delta error to the payoff kink, which is
  compatible: payoff + c_b keeps a unit Delta jump at the strike. It does not mention the missing source. Testing the
  cause needs a retrain with a smooth base on their domain, which is outside this task.
- **One external implementation**, built by a group that reports it as an adapted version of DeepSVM.

## Checks

- **c_b solves its equation.** By central differences of c_b itself at 12 points (x in ±0.1, ±0.4, ±1.2),
  c_tau - N[c] equals r for x > 0 and 0 for x < 0 to within 2.8e-7; c at tau = 1e-8 is r*1e-8 or 0.
- **A second quadrature.** B05's s = tau t^2 rule (96 nodes) on `reference.fourier` gives the same c_b to 4.0e-10.
  Trap Delta, K*Gamma and u_nu agree with finite differences to 1.7e-6.
- **Trap quadrature** (450 points, 100 nearest the strike): more s nodes change nothing above 2.6e-8. Moving the
  short-time hand-over from s = 2e-4 to 2e-5 changes price by at most 3.0e-8, Delta 1.0e-5, u_nu 7.1e-8 and K*Gamma
  2.1e-3 (median 5e-16).
- **Reference on this domain** (1,000 random points, the 200 with smallest tau*nu, 256 corners with tau = 1e-3 for 0):
  against cutoff 8192 and 262,144 nodes, price and Delta agree to 8.9e-16 and K*Gamma to 1.8e-13; price agrees with
  QuantLib to 9.8e-11; u_nu agrees with finite differences of the pricer to 8.5e-9.
- **Oracle against theirs.** The true solution's boundary mismatch here is 9.96e-3 at x = -2 and 5.2e-3 in Delta at
  x = 2; the paper reports 9.9e-3 and 5.0e-3.

## Method note

The s integral uses Gauss-Legendre nodes in log s. B05's rule is accurate for the price but its integrand for K*Gamma
peaks at s ~ x^2/(3 nu), which it cannot resolve at small nonzero |x|. Below s = 2e-4, u_x - u is replaced by its
Black-Scholes short-time limit.
