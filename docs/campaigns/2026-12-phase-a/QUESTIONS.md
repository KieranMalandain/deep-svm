# Open decisions · Phase A

Append new IDs as `Q-A01`, `Q-A02`, etc. State what each blocks and propose a
default. Record answers in place.

*(Carried-forward Phase 0 decisions `Q-01` and `Q-02` are answered in
`docs/campaigns/2026-12-phase0/QUESTIONS.md` and summarized in `00_CONTEXT.md`.)*

## Q-A01 · Keep the P02 regime gates for short maturity and strict-Feller failures?

Raised by A02, 2026-12-19. P02 left Delta and KΓ unresolved at `confirm-short`
(τ = 0.03) and all three outputs unresolved at `confirm-feller`, each on **one**
case. A02's stratified PDE audit (898 points, the full P02 comparison set, seed
20261219) measured those regimes. The strata are dominated by far wings, so the
audit is split at |x| = 0.2. Points passing every P02 check (u / Delta / KΓ):

| Audited regime | |x| ≤ 0.2 | |x| > 0.2 |
| --- | --- | --- |
| Short maturity, τ ≤ 0.05 | 19 / 17 / 16 of 20 | 99 / 99 / 99 of 100 |
| Strict-Feller failing (Slide 8, Fig. 3) | 21 / 16 / 15 of 26 | 94 / 92 / 92 of 94 |
| Ordinary window, for comparison (all |x| ≤ 0.2) | 119 / 114 / 117 of 120 | none sampled |
| ATM, for comparison (all |x| ≤ 0.05) | 117 / 114 / 111 of 120 | none sampled |

Near the money, 15–20 % of short-maturity and 38–42 % of Feller-failing audited
points fail a Delta or KΓ check, against about 2–7 % for the ordinary window. The
samples are small (20 and 26 points), so these rates are rough. The apparent
93–98 % pass rate over the whole strata comes from far wings, where values are tiny
and the PDE budgets are easy to meet. **Lifting the gates would accept a
PDE-inconsistent rate of roughly 15–40 % near the money in those regimes.** The
validation grids contain no Feller-failing keys. Short maturity is 5.0 % of both
validation grids. Slide 8 and Fig. 3 are 80 % and 67 % Feller-failing.

**Answer (Kieran, 2026-12-19):** Keep both regime gates. Short-maturity (τ ≤ 0.05) Delta/KΓ and all strict-Feller-failing outputs stay `unresolved` with finite raw estimates and null floors. Revisit after Phase B or the optional A05 stress refinement; `cheap_checks_pass_*` keeps lifting a gate a relabel without repricing.

## Q-A02 · Are the P02 ordinary floors adequate for bulk labels?

Raised by A02, 2026-12-19. Blocks nothing in Phase B/C. Q-02 accepted the P02
provisional floors (u 2.62e-5, Delta 4.18e-4, KΓ 1.71e-2, the largest empirical
floors over four ordinary cases). Those floors measure how finely the PDE can
confirm a value, not the label error: the Fourier and QuantLib values agree to
about 1e-8, and audit non-acceptances are mostly PDE non-convergence (findings).
Over 898 audited points the observed floor of passing points exceeded the constants
in 84 of 881 (u), 50 of 857 (Delta) and 10 of 850 (KΓ), at most 3.7, 2.4 and 1.5 times.

Short-maturity `u` is accepted with the ordinary floor, below P02's own
`confirm-short` `u` floor of 4.810e-5, and the audit reached 8.33e-5 there. Q-02
covered ordinary floors only.

**Applied (direct use of a documented P02 number):** `u` at τ ≤ 0.05 carries
`max(ordinary, confirm-short) = 4.809776437251709e-05`. No other floor changed. Floors
are the same for every row, audited or not. **Still open for Phase D:** revisit the
floors, for example with a stratum-level 95th percentile, as Q-02 already requires.

## Q-A03 · How should Delta and KΓ at exactly x = 0 be scored?

Raised by A04, 2026-12-19. Blocks nothing for Gate A. Matters before Phase B scoring and Phase D.

Both validation grids contain x = 0 exactly (4,096 rows each: 256 vectors × 16 states). The A02 label
there is the true smooth Heston Greek (τ > 0). The network's pointwise autodiff at x = 0 takes the
payoff derivative from the zero branch (`model.payoff`, `torch.where(x > 0, ...)`), so Delta
omits the +1 jump's share and KΓ omits the kink, whatever the weights. A03 already says the kink
is "excluded from smooth-derivative metrics" for the jump test, but `scorecard.py` does not exclude
x = 0 rows from Greek errors. On the A04 smoke model (headline grid, accepted rows) the mean |Delta
error| is 0.609 at x = 0 against 0.053 elsewhere, and the max is 0.788 at x = 0 against 0.687. The
smoke model is untrained, so only the ratio is informative: after training, every x = 0 row will
still carry a Greek error of the order of the missing half-jump, and the ATM slice (|x| ≤ 0.05,
which contains these rows) will be dominated by it. This is separate from, and in addition to, the
A1 property that Eq. 10's Delta jumps by exactly 1 across x = 0 at every τ > 0 while the reference
Delta is continuous there: that is a floor on Greek error in a neighbourhood of the strike which
Phase B measures; the x = 0 row problem is only about which value autodiff reports AT the point.

**Proposed default (applied nowhere yet; A04 only reports the split in `kink_rows`):** keep the
scorecard unchanged, but score the network's Greeks at x = 0 as the mean of the two one-sided
limits (x = ±1e-9), or equivalently report every Greek slice both with and without the x = 0 rows,
and state which one is the Phase B selection metric before any R-vs-B comparison. Price (u) is
unaffected.

**Correction (orchestrator, 2026-12-20):** only Delta is affected. KΓ is continuous at
x = 0: the payoff contributes e^{-2x}(u_xx − u_x) = 0 on both sides (its Gamma is a
point mass the network never represents), and the tie convention also gives 0 at x = 0.
Measured on a random network at τ = 0.25: KΓ is +0.001009 at x = −1e−6, 0 and +1e−6,
while Delta is −0.001668, −0.001668 and +0.998332. Model Delta = 1{x>0} + S(x) with S
smooth, so autodiff at x = 0 returns the left limit S(0). A trained model that cancels
the jump has S(0) ≈ Δ_true − 1/2, so the current convention charges about 0.5 at every
x = 0 row whatever the model quality. On the headline grid x = 0 is 4,096 of the 12,288
near-strike rows. The dense-strike grid (109 points in |x| ≤ 0.05, down to ±1e−7) measures
the genuine structural cost of the jump.

**Answer (Kieran, 2026-12-20):** Midpoint + report both. Score model Delta at x = 0
as the mean of its one-sided limits (Δ(0⁻) + Δ(0⁺))/2 = S(0) + 1/2, and report every
Delta slice both with and without the x = 0 rows. KΓ and price scoring are unchanged.
Implemented in A06 before any R-vs-B comparison.

