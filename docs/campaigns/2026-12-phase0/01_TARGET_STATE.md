# Reference acceptance contract

## Price

Start with double-precision Fourier inversion at q=0. Document the characteristic
function, complex log convention, quadrature and stopping rule. Vary cutoff
and node count independently through at least three levels each. Compare
with a separately implemented analytic engine on the same declared ordinary
cases. Require both final refinement changes and cross-engine |Δu| ≤ 1e−8
per ordinary case. This is the plan's proposed target. It has not been met yet.
Check expiry, bounds, scale invariance, independently evaluated put-call
parity and the deterministic variance limit in plan A7.

## Greeks

Check Delta and KΓ separately against independent values and centered physical
spot differences at h/S = 0.001, 0.0005, 0.00025. Report each step, including
cancellation. For selected ordinary and stress cases independently refine
finite-difference PDE space, time and domain extent. Distinguish this solver
from bumping spot in a price engine. Record the variance-zero treatment.

Before confirmatory comparisons freeze per-output tolerances from a disjoint
pilot, intended effect size and measured floors. Record the maximum absolute
discrepancy across required converged checks as an empirical floor, never a
rigorous bound. Keep failed convergence unresolved. No passing by averaging
or relaxing thresholds after inspection.

## Evidence

Use [spec §§4–5](../../SPEC.md) for record shapes, error definitions and slices.
Reconcile every attempted ID. Archive configuration, arrays, hashes, code
revision, environment, precision, hardware, timings and the worst cases.
Keep diagnostic grids apart from headline scores. A clean replay must recover
the frozen manifests and validation metrics without opening sealed outcomes.
