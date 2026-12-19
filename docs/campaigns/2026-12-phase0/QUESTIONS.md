# Open decisions

Append new IDs. Record answers in place.

## Q-01 · Figure 3 state

Raised by P00, 2026-12-18. Exact panel replication is blocked by missing K,
ν and τ. Default to the labelled A7 fallback and keep all three rounded cases
as diagnostics. No blocker for reference discovery.

**Answer (Kieran, 2026-12-19):** Lock the A7 fallback (`K=1, nu=0.04, tau=0.25`,
plus `K=7` scaling) for now so Gate A and Gate B are not blocked. Schedule an
optional non-blocking follow-up (digitizing Figure 3's dashed reference curves
and fitting `nu, tau, K` against the verified Fourier pricer) for historical
accuracy later.

## Q-02 · Precision needed for Greeks

Raised by P00, 2026-12-18. Blocks acceptance of Greek labels. Default to P02
measuring a disjoint pilot, then documenting and freezing separate Delta and
KΓ budgets before confirmation. Leave labels unresolved if the intended
effect cannot be distinguished. Price tolerance cannot stand in for either.

**Answer (Kieran, 2026-12-19):** Hybrid approach:
1. Accept P02's provisional ordinary floors for Phase A/B and decouple fast bulk
   Fourier + QuantLib validation labeling from stratified PDE spot-checks.
2. Revisit and tighten floors if needed once Phase B/C validation error scales
   are observed, before opening the Phase D sealed test.
3. Plan a non-blocking stretched-grid PDE follow-up for short-maturity and
   Feller-failing stress regimes for completeness.

