# Open decisions · Phase A

Append new IDs as `Q-A01`, `Q-A02`, etc. State what each blocks and propose a
default. Record answers in place.

*(Carried-forward Phase 0 decisions `Q-01` and `Q-02` are answered in
`docs/campaigns/2026-12-phase0/QUESTIONS.md` and summarized in `00_CONTEXT.md`.)*

## Q-A01 · Keep the P02 regime gates for short maturity and strict-Feller failures?

Raised by A02, 2026-12-19. Blocks how many bulk labels are *scoreable*, not the
labels themselves. P02 left Delta and KΓ unresolved at `confirm-short`
(τ = 0.03) and all three outputs unresolved at `confirm-feller`, each on **one**
case. A02's stratified PDE audit (900 points, full P02 comparison set) measured
those regimes directly:

| Audited regime | Points | Pass every P02 check (u / Delta / KΓ) |
| --- | ---: | --- |
| Short maturity, τ ≤ 0.05 | 120 | 117 / 113 / 112 |
| Strict-Feller failing (Slide 8 and Fig. 3 states) | 120 | 117 / 112 / 112 |
| Ordinary window | 120 | 119 / 117 / 115 |

Ordinary points fail at a similar rate (up to 4 %). Over all 900 audited points
12 of 13 `u`, 33 of 34 Delta and 42 of 43 KΓ non-acceptances are PDE budget
exceedances rather than Fourier or QuantLib disagreement. The validation grids contain no Feller-failing keys.
Short maturity is 5.0 % of both validation grids. The Slide 8 and Fig. 3
diagnostics are 80 % Feller-failing.

**Applied default:** keep both gates. Those outputs stay `unresolved` with
finite raw estimates and null floors, so nothing is promoted without a
decision. Each label row stores `cheap_checks_pass_*`, the result of every
non-PDE P02 comparison before any gate, so lifting a gate later is a pure
relabel with no repricing.
**Alternative for Kieran:** lift the gates for rows whose cheap checks pass and
accept an audit-estimated 3–7 % PDE-inconsistent rate in those regimes, or
fund the stretched-grid PDE refinement (optional A05) first.

## Q-A02 · Are the P02 ordinary floors adequate for bulk labels?

Raised by A02, 2026-12-19. Blocks nothing in Phase B/C. Q-02 accepted the P02
provisional floors (u 2.62e-5, Delta 4.18e-4, KΓ 1.71e-2, the largest empirical
floors over four ordinary cases). Over 900 audited points, the full-P02-rule
empirical floor of accepted rows exceeded those constants in 67 of 887 (u),
39 of 866 (Delta) and 14 of 857 (KΓ) rows. The maxima were 9.94e-5, 9.35e-4 and
2.48e-2, i.e. 3.8, 2.2 and 1.5 times the constants.

**Applied default:** unaudited accepted rows carry the Q-02 constants. Audited
accepted rows carry the larger of the constant and their own observed floor.
Revisit the floors (for example, a stratum-level 95th percentile) before the
Phase D sealed test, as Q-02 already requires.
