# Does the c_b trap predict an independent group's DeepSVM errors? (B12, 21 December 2026)

**Headline.** The four average errors are within about 3% of those of payoff + c_b, which is consistent with that
network having learned a smooth correction that omits most of the strike time value, but does not show that it learned c_b itself
or that the missing source is the cause. (c_b is not zero at the strike: it holds about 22% of the true time value at
|x| <= 0.05.)

**Verdict under the criteria fixed in the task file: Supported.** Price and Delta MAE are within 1.2% of the reported
values (the limit was 10%). K*Gamma and u_nu, which do not decide the verdict, are within 3.2%. Other wrong functions
also pass the same rule (post hoc table below).

Sources: the external numbers are Table 18 of Lara Rangel and Vazquez Mendoza, "Beyond Time Induction"
(arXiv 2610.19254v1), Appendix E.6, with the domain of Appendix C.1. Ours come from
`scripts/probe_external_trap.py`; all are in
[B12_evidence.json](../campaigns/2026-12-phase-b/results/B12_evidence.json). No model was trained or loaded.

## What was scored

- **Trap:** u = max(e^x - 1, 0) + c_b, with c_b = r int_0^tau (u_x - u) ds on the true Heston solution. It is the
  full-space solution of c_tau - N[c] = r 1{x > 0}, c(0) = 0: what the pointwise residual asks of the correction,
  since it lacks the strike source (nu/2) delta(x) ([B03](mac_pilot_2026-12-20.md) section 8,
  [B05](seed17_production_2026-12-21.md)). **It is not the only near-zero-loss solution** (see "What this cannot
  identify").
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

**The gaps taken together.** Theirs minus ours is +0.0014 in price and -0.0013 in u_nu. The per-point absolute errors in
these two are positively correlated (0.43), so panel sampling would tend to move them the same way, and they moved
opposite ways. If the trap were their error function, with their panel an independent draw like ours, chi-square would
be 10.0 on 2 degrees of freedom for price and u_nu (p about 0.007) and 20.0 on 4 for all four quantities
(p about 0.0005). Each gap alone is 1.0, 0.8, 2.6 and 2.3 standard deviations. This suggests a small real departure of their
network from c_b.

At the money (|x| <= 0.05, 2.5% of points) the trap's MAE is 0.338 (price), 0.496 (Delta), 0.625 (K*Gamma) and 0.115
(u_nu), against 0.124, 0.205, 0.388 and 0.058 overall. The paper says its DeepSVM errors concentrate there but gives no
at-the-money number for that model in Table 18, so this agrees in direction only.

## What this cannot identify

### c_b is not unique

On a finite domain with nonzero nu-diffusion at the nu edges and no condition there, c_b is one of infinitely many
near-zero-loss solutions: any h with h_tau = N[h], h(0) = 0, matching the x-edge data and with c_b + h >= 0 can be added.
c_b is also only C1 at the strike (c_xx jumps by -2r/nu), so a smooth network approaches it and never attains it. The
reviewer's finite-difference examples, not reproduced here: c_nu = 0 at the nu edges gives price and Delta ratios to
Table 18 of 0.965 and 0.949 (passes); c = 0 at the nu edges gives 1.32 and 1.02 (fails).

### Other wrong functions (post hoc)

**Chosen after the verdict was known**, on the same five panels, with the same rule. A "ramp" is
payoff + (1 - e^(-r tau)) N(z): z is d2 of Black-Scholes with the point's nu held constant, or x/w.

| function (MAE / Table 18) | price | Delta | K*Gamma | u_nu | price and Delta rule (panels) |
|---|---|---|---|---|---|
| *payoff + c_b, for comparison* | 0.989 | 0.991 | 1.032 | 1.024 | passes (5/5) |
| 0.9 c_b | 1.063 | 1.004 | 1.048 | 1.005 | passes (5/5) |
| 1.1 c_b | 0.927 | 0.978 | 1.016 | 1.042 | passes (5/5) |
| c_b + 5% of the missing time value | 0.939 | 0.941 | 0.980 | 0.972 | passes (5/5) |
| discounted intrinsic | 0.849 | 0.941 | 1.194 | 0.839 | fails (0/5) |
| payoff + 0.1 of the true time value | 1.561 | 1.007 | 1.074 | 0.755 | fails (0/5) |
| payoff + 0.2 of the true time value | 1.388 | 0.895 | 0.955 | 0.671 | fails (0/5) |
| payoff + 0.43 of the true time value | 0.989 | 0.638 | 0.680 | 0.478 | fails (0/5) |
| ramp N(d2), constant-nu Black-Scholes | 1.073 | 0.986 | 1.172 | 1.956 | passes (5/5) |
| ramp N(x/0.1) | 0.925 | 1.143 | 2.146 | 0.839 | fails (0/5) |
| ramp N(x/0.2) | 0.926 | 1.081 | 1.522 | 0.839 | passes (5/5) |
| ramp N(x/0.3) | 0.926 | 1.058 | 1.283 | 0.839 | passes (5/5) |
| ramp N(x/0.4) | 0.926 | 1.036 | 1.146 | 0.839 | passes (5/5) |
| ramp N(x/0.5) | 0.927 | 1.013 | 1.051 | 0.839 | passes (5/5) |
| ramp N(x/0.6) | 0.927 | 0.990 | 0.991 | 0.839 | passes (5/5) |
| ramp N(x/0.8) | 0.931 | 0.953 | 0.998 | 0.839 | passes (5/5) |
| ramp N(x/1.0) | 0.939 | 0.937 | 1.116 | 0.839 | passes (5/5) |
| ramp N(x/1.5) | 0.978 | 0.949 | 1.421 | 0.839 | passes (5/5) |

- **Price and Delta identify a class, not c_b:** a smooth ramp from 0 to about 1 - e^(-r tau) with only a small part of
  the strike time value. c_b scaled by 0.9 or 1.1, c_b plus 5% of the missing time value, the constant-nu ramp and the
  N(x/w) ramps with w from 0.2 to 1.5 all pass. w = 0.1 fails on Delta.
- **u_nu separates c_b from the ramps** (about 2 times Table 18 for the constant-nu ramp, 0.84 for N(x/w), which does
  not depend on nu), but it was non-deciding by design, and it does not separate c_b from its near neighbours. K*Gamma
  does not separate them either: ramps with w from 0.5 to 0.8 match it.
- **The match does count against a uniformly undertrained network.** The bare payoff fails on price (1.73). Payoff plus
  a fraction a of the true time value fails for every a: its errors are (1 - a) times the payoff's, and no a puts both
  price and Delta within 10%. Discounted intrinsic value fails on price.

### Other limits

- **Only aggregates are compared.** Their weights, predictions and panel are not available.
- **Their boundary condition is unspecified.** E.6 mentions boundary points but states no condition. Mean absolute
  misses on 1,000 points, for the form of their controlled benchmark (u = 0 at x = -2, u_x = e^2 at x = 2) and for this
  repo's Dirichlet form (`pde.boundary_target`: u = e^2 - e^(-r tau) at x = 2):

  | | u at x = -2 | u_x - e^2 at x = 2 | u - Dirichlet target at x = 2 |
  |---|---|---|---|
  | trap | 1.5e-03 | 1.1e-02 | 9.4e-03 |
  | true solution | 1.0e-02 | 3.9e-02 | 4.2e-02 |

  Under either form the trap misses by less than the truth, but it is not exactly a zero-loss solution. Their R^4 term,
  strike sampling and refinement are not modelled.
- **Cause is not isolated.** The paper attributes part of the at-the-money Delta error to the payoff kink, which is
  compatible, and does not mention the missing source. A retrain with a smooth base on their domain would test it.
- **One external implementation**, described by its authors as an adapted version of DeepSVM.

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
