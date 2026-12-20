# Validation reference labels and stratified PDE audit

- **Date** 19 December 2026
- **Scope** A02, [task](../campaigns/2026-12-phase-a/tasks/A02.md), reworked after orchestrator review
- **Status** Every frozen validation and diagnostic key is labeled and reconciled. Zero failures.
  Short-maturity Delta/KΓ and strict-Feller outputs stay `unresolved` by rule. Kieran decided to keep
  those gates ([Q-A01](../campaigns/2026-12-phase-a/QUESTIONS.md)). Floors are provisional
  ([Q-A02](../campaigns/2026-12-phase-a/QUESTIONS.md)).

Only public validation and diagnostic arrays were read. `sealed_inputs` was not opened, priced
or copied. The manifest (SHA-256 of every output file) and the reconciliation are in
[A02_summary.json](../campaigns/2026-12-phase-a/results/A02_summary.json). The arrays live under
ignored `data/a02_labels/`. This document replaces the first A02 run, whose labels depended on whether
a row had been audited. That design was removed.

## What was run

| Piece | Setting |
| --- | --- |
| Engine | A01 Fourier (cutoff 2048, 32,768 nodes), vectorized in `deep_svm.batch`, matching the scalar engine to 1.4e−16 on 300 real validation points (unit tests assert ≤ 1e−14) |
| Independent engine | QuantLib 1.44.1 Gatheral log, order 192, with order 144, a put and four centered spot bumps per query |
| Keys | headline 413,696, dense strike 446,464, `slide8` 4,010, `slide8_strike_offsets` 120, `figure3` 1,203, `figure3_strike_offsets` 36, `figure3_scale` 9, `expiry` 3. Total 865,541 |
| Chunks | 138, four branch vectors each. Resumable, atomic writes, deterministic bytes |
| Engine hash | `bece31df1b4f96d8071df8b265baea8c9eb7282348d1e1035cefbd94b253b05d` |
| Manifest hash | `d2af7b8798bd631648a7ddb1044bed38b16ab416b0abb2938c14ed854532026a` over 213 files |

The engine hash covers the engines and rule, the P02 budgets and floors, the sources of `batch`,
`labels`, `labeling`, `audit` and `adi`, the audit settings, and a digest of the audit output files.
A chunk is reused only if its stored engine hash is current. The run resumed after a pause: it skipped exactly the 9
chunks already written under the current hash and computed the other 129.

## Status rule

Q-02 accepted the P02 provisional ordinary floors and decoupled the PDE from bulk labeling.
The rule uses only values frozen at P02 (`config/convergence.yaml`, [convergence findings](convergence_2026-12-18.md)).
`tests/test_labels.py` asserts the budgets, floors and ladders equal those files.
**The published `*_status` and `*_floor` columns come from one rule applied identically to every row.
They never depend on whether a row was audited.** Audit verdicts are separate columns
(`audit_status_*`, `audit_floor_*`, `audit_strata`), null for unaudited rows.

For each positive-time query and output, `accepted` requires **all** of:

1. Fourier convergence: cutoff 1024 vs 2048 and 16,384 vs 32,768 nodes agree within the budget.
2. `u`: QuantLib order 192 price, order 144 vs 192, and put-call parity agree within 1e−8.
3. Delta and KΓ: centered physical-spot bumps at h/S = 0.0005 and 0.00025 in **both** engines change by
   ≤ 5e−6 (Delta) and ≤ 5e−4 (KΓ), and the finest bump agrees with the analytic Fourier value within the same budget.
4. Value shape (1e−8 slack): lower ≤ u ≤ S/K, 0 ≤ Delta ≤ 1, KΓ ≥ 0. A violation demotes all three outputs, as in P02.
5. No P02-unresolved regime gate: Delta and KΓ at τ ≤ 0.05, and all three outputs when 2κθ ≤ σ².

An accepted output's floor is the Q-02 constant (u 2.624e−5, Delta 4.181e−4, KΓ 1.707e−2). `u` at τ ≤ 0.05
uses 4.810e−5, P02's own `confirm-short` `u` floor, because Q-02 covered ordinary cases only. Anything else
with a finite estimate is `unresolved` with a null floor and a reason naming the failing check.
A non-finite or crashed engine is `failed` with typed nulls (none occurred). At τ = 0 the payoff is exact:
u, and Delta and KΓ off the strike, are `accepted` with floor 0. Delta and KΓ at the expiry strike are
`undefined`. σ = 0 would be `failed` with a reason; no Phase A grid uses it. The gates stay `unresolved`
with finite estimates and null floors. `cheap_checks_pass_*` stores the result of rules 1–4 so a later decision
on the gates is a relabel without repricing.

**What "accepted" means.** The value converged in Fourier cutoff and nodes, QuantLib agrees with it to
1e−8 (largest accepted disagreement 7.1e−9 headline, 3.5e−9 dense strike), bump derivatives agree in
both engines, and it is outside the P02 unresolved regimes. It does **not** say the PDE confirmed the row: the PDE
is run only on the audit sample. On that sample the PDE confirmed 882, 858 and 851 of 898
points for u, Delta and KΓ within the P02 PDE budgets. The floor constants measure how finely the PDE could
confirm a value in P02, not the error of the Fourier label.

## Timings

| Stage | Rows or points | Wall | CPU |
| --- | ---: | ---: | ---: |
| Pilot, 18 vectors, 9 workers | 30,240 | 63.0 s (480 rows/s) | 540 s |
| Forecast of the full bulk run from that pilot | 865,541 | 0.50 h | |
| **Bulk run, resumed call, 9 workers** | **807,365 (129 chunks; 9 chunks were already current)** | **1,520 s (531 rows/s)** | all 138 chunks, both calls: 14,924 s |
| PDE audit | 898 points | 620 s | 5,275 s |

The machine was shared with other agents (load average 30–70 on 10 cores). The first call of the bulk run was killed on a campaign
pause after 9 chunks. The 4-hour stop threshold was never approached.

## Reconciliation

Every requested key appears exactly once, in frozen order, with coordinates equal to the frozen array, one engine hash, and one status per output.
Counts sum to the requested total in all 24 grid-output pairs.

| Grid | Output | accepted | unresolved | undefined | failed | Sum | Requested |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| headline | u | 413,611 | 85 | 0 | 0 | 413,696 | 413,696 |
| headline | delta | 392,988 | 20,708 | 0 | 0 | 413,696 | 413,696 |
| headline | k_gamma | 392,991 | 20,705 | 0 | 0 | 413,696 | 413,696 |
| dense_strike | u | 446,304 | 160 | 0 | 0 | 446,464 | 446,464 |
| dense_strike | delta | 424,025 | 22,439 | 0 | 0 | 446,464 | 446,464 |
| dense_strike | k_gamma | 424,117 | 22,347 | 0 | 0 | 446,464 | 446,464 |
| slide8 | u | 802 | 3,208 | 0 | 0 | 4,010 | 4,010 |
| slide8 | delta | 802 | 3,208 | 0 | 0 | 4,010 | 4,010 |
| slide8 | k_gamma | 802 | 3,208 | 0 | 0 | 4,010 | 4,010 |
| slide8_strike_offsets | u | 24 | 96 | 0 | 0 | 120 | 120 |
| slide8_strike_offsets | delta | 24 | 96 | 0 | 0 | 120 | 120 |
| slide8_strike_offsets | k_gamma | 24 | 96 | 0 | 0 | 120 | 120 |
| figure3 | u | 401 | 802 | 0 | 0 | 1,203 | 1,203 |
| figure3 | delta | 401 | 802 | 0 | 0 | 1,203 | 1,203 |
| figure3 | k_gamma | 401 | 802 | 0 | 0 | 1,203 | 1,203 |
| figure3_strike_offsets | u | 12 | 24 | 0 | 0 | 36 | 36 |
| figure3_strike_offsets | delta | 12 | 24 | 0 | 0 | 36 | 36 |
| figure3_strike_offsets | k_gamma | 12 | 24 | 0 | 0 | 36 | 36 |
| figure3_scale | u | 3 | 6 | 0 | 0 | 9 | 9 |
| figure3_scale | delta | 3 | 6 | 0 | 0 | 9 | 9 |
| figure3_scale | k_gamma | 3 | 6 | 0 | 0 | 9 | 9 |
| expiry | u | 3 | 0 | 0 | 0 | 3 | 3 |
| expiry | delta | 2 | 0 | 1 | 0 | 3 | 3 |
| expiry | k_gamma | 2 | 0 | 1 | 0 | 3 | 3 |

### Per SPEC §5 slice, headline

| Slice | Requested | u (acc / unres / undef / fail) | Delta | KΓ |
| --- | ---: | --- | --- | --- |
| atm | 12,288 | 12,284 / 4 / 0 / 0 | 11,670 / 618 / 0 / 0 | 11,673 / 615 / 0 / 0 |
| headline | 413,696 | 413,611 / 85 / 0 / 0 | 392,988 / 20,708 / 0 / 0 | 392,991 / 20,705 / 0 / 0 |
| high_variance | 106,050 | 106,044 / 6 / 0 / 0 | 100,596 / 5,454 / 0 / 0 | 100,596 / 5,454 / 0 / 0 |
| in_box | 413,696 | 413,611 / 85 / 0 / 0 | 392,988 / 20,708 / 0 / 0 | 392,991 / 20,705 / 0 / 0 |
| low_variance | 31,815 | 31,814 / 1 / 0 / 0 | 30,196 / 1,619 / 0 / 0 | 30,199 / 1,616 / 0 / 0 |
| passes_feller | 413,696 | 413,611 / 85 / 0 / 0 | 392,988 / 20,708 / 0 / 0 | 392,991 / 20,705 / 0 / 0 |
| short_positive_time | 20,705 | 20,620 / 85 / 0 / 0 | 0 / 20,705 / 0 / 0 | 0 / 20,705 / 0 / 0 |
| wings | 401,408 | 401,327 / 81 / 0 / 0 | 381,318 / 20,090 / 0 / 0 | 381,318 / 20,090 / 0 / 0 |

### Per SPEC §5 slice, dense strike

| Slice | Requested | u (acc / unres / undef / fail) | Delta | KΓ |
| --- | ---: | --- | --- | --- |
| atm | 446,464 | 446,304 / 160 / 0 / 0 | 424,025 / 22,439 / 0 / 0 | 424,117 / 22,347 / 0 / 0 |
| headline | 446,464 | 446,304 / 160 / 0 / 0 | 424,025 / 22,439 / 0 / 0 | 424,117 / 22,347 / 0 / 0 |
| high_variance | 114,450 | 114,450 / 0 / 0 / 0 | 108,564 / 5,886 / 0 / 0 | 108,564 / 5,886 / 0 / 0 |
| in_box | 446,464 | 446,304 / 160 / 0 / 0 | 424,025 / 22,439 / 0 / 0 | 424,117 / 22,347 / 0 / 0 |
| low_variance | 34,335 | 34,282 / 53 / 0 / 0 | 32,497 / 1,838 / 0 / 0 | 32,589 / 1,746 / 0 / 0 |
| passes_feller | 446,464 | 446,304 / 160 / 0 / 0 | 424,025 / 22,439 / 0 / 0 | 424,117 / 22,347 / 0 / 0 |
| short_positive_time | 22,345 | 22,185 / 160 / 0 / 0 | 0 / 22,345 / 0 / 0 | 0 / 22,345 / 0 / 0 |

Slices overlap, as in the scorecard. Outside the τ ≤ 0.05 slice, 0 / 3 / 0 headline and 0 / 94 / 2
dense-strike rows (u / Delta / KΓ) are unresolved. The dense-strike Delta cases are bump-refinement failures near the strike.
`u` failures at short maturity are mostly the cutoff-1024 comparison, as P02 anticipated for small τ.
Diagnostics: `slide8` and `figure3` are 80 % and 67 % strict-Feller failing, so most of their keys are unresolved by the gate. `expiry` is exact.

## Stratified PDE audit

898 distinct points: 718 headline, 60 dense strike, 106 `slide8`, 14 `figure3`. Eight input-only strata, seeded draws
(seed 20261219), 120 each except dense ATM (60). A point drawn by two strata is audited once. The ordinary window uses
`config/evaluation.yaml`'s ν and τ windows and |x| ≤ 0.2. Each point received every cheap check plus the P02 PDE
comparison: last two space, time and domain levels, PDE vs Fourier, at the P02 PDE budgets (1e−4, 1e−3, 2.5e−2).
Eligibility is |x| < 1.2 (clear of the 1.6 domain edge of the previous level) and τ > 0.

| Stratum | Pts | Output | Audit pass | Audit unresolved | Bulk-accepted, audit not | Audit-pass, bulk gated | Max PDE discrepancy | Max audit floor | Floors above Q-02 constant |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| atm | 120 | delta | 114 | 6 | 2 | 5 | 2.91e-03 | 8.91e-04 | 7 |
| atm | 120 | k_gamma | 111 | 9 | 4 | 4 | 5.40e-01 | 2.04e-02 | 1 |
| atm | 120 | u | 117 | 3 | 3 | 0 | 2.31e-04 | 8.19e-05 | 6 |
| dense_atm | 60 | delta | 53 | 7 | 3 | 3 | 1.26e-02 | 9.34e-04 | 8 |
| dense_atm | 60 | k_gamma | 52 | 8 | 3 | 2 | 1.85e+00 | 2.48e-02 | 4 |
| dense_atm | 60 | u | 59 | 1 | 1 | 0 | 2.83e-04 | 5.01e-05 | 4 |
| feller_failing | 120 | delta | 108 | 12 | 0 | 108 | 5.35e-03 | 8.66e-04 | 6 |
| feller_failing | 120 | k_gamma | 107 | 13 | 0 | 107 | 1.35e-01 | 1.93e-02 | 2 |
| feller_failing | 120 | u | 115 | 5 | 0 | 115 | 2.00e-04 | 9.70e-05 | 11 |
| high_variance | 120 | delta | 120 | 0 | 0 | 5 | 3.48e-04 | 3.48e-04 | 0 |
| high_variance | 120 | k_gamma | 119 | 1 | 0 | 4 | 2.01e-01 | 2.18e-03 | 0 |
| high_variance | 120 | u | 120 | 0 | 0 | 0 | 3.85e-05 | 3.85e-05 | 2 |
| low_variance | 120 | delta | 114 | 6 | 5 | 7 | 8.16e-03 | 9.99e-04 | 10 |
| low_variance | 120 | k_gamma | 112 | 8 | 7 | 7 | 1.49e-01 | 1.79e-02 | 1 |
| low_variance | 120 | u | 116 | 4 | 4 | 0 | 2.04e-04 | 7.60e-05 | 17 |
| ordinary | 120 | delta | 114 | 6 | 6 | 0 | 3.31e-03 | 9.83e-04 | 8 |
| ordinary | 120 | k_gamma | 117 | 3 | 3 | 0 | 7.19e-02 | 1.72e-02 | 1 |
| ordinary | 120 | u | 119 | 1 | 1 | 0 | 1.44e-04 | 7.09e-05 | 23 |
| short_maturity | 120 | delta | 116 | 4 | 0 | 116 | 3.07e-03 | 9.53e-04 | 8 |
| short_maturity | 120 | k_gamma | 115 | 5 | 0 | 115 | 5.04e-01 | 1.72e-02 | 1 |
| short_maturity | 120 | u | 118 | 2 | 1 | 0 | 1.14e-04 | 8.33e-05 | 11 |
| wings | 120 | delta | 120 | 0 | 0 | 3 | 8.46e-04 | 8.46e-04 | 3 |
| wings | 120 | k_gamma | 119 | 1 | 1 | 3 | 8.61e-02 | 9.08e-03 | 0 |
| wings | 120 | u | 119 | 1 | 1 | 0 | 1.62e-04 | 5.42e-05 | 10 |

Strata overlap, so rows are not additive. Split by moneyness, because the short-maturity and Feller strata are mostly far wings
(points passing u / Delta / KΓ):

| Stratum | Region | Points | u pass | Delta pass | KΓ pass |
| --- | --- | ---: | ---: | ---: | ---: |
| atm | |x| ≤ 0.2 | 120 | 117 | 114 | 111 |
| dense_atm | |x| ≤ 0.2 | 60 | 59 | 53 | 52 |
| feller_failing | |x| ≤ 0.2 | 26 | 21 | 16 | 15 |
| feller_failing | |x| > 0.2 | 94 | 94 | 92 | 92 |
| high_variance | |x| ≤ 0.2 | 27 | 27 | 27 | 26 |
| high_variance | |x| > 0.2 | 93 | 93 | 93 | 93 |
| low_variance | |x| ≤ 0.2 | 32 | 28 | 26 | 24 |
| low_variance | |x| > 0.2 | 88 | 88 | 88 | 88 |
| ordinary | |x| ≤ 0.2 | 120 | 119 | 114 | 117 |
| short_maturity | |x| ≤ 0.2 | 20 | 19 | 17 | 16 |
| short_maturity | |x| > 0.2 | 100 | 99 | 99 | 99 |
| wings | |x| ≤ 0.2 | 18 | 18 | 18 | 18 |
| wings | |x| > 0.2 | 102 | 101 | 102 | 101 |

Near the money, 15–20 % of short-maturity audited points and 38–42 % of Feller-failing audited points fail a Delta or KΓ
check, against 2–7 % in the ordinary window (samples of 20 and 26 points, so rates are rough). The high pass rate over the whole
strata comes from far wings. **Lifting the gates would accept a PDE-inconsistent rate of about 15–40 % near the money.**

### Are the PDE misses label error? Richardson check

Almost every audit non-acceptance is a PDE budget exceedance (16 of 17 `u`, 40 of 41 Delta, 47 of 48 KΓ), not a Fourier or QuantLib
disagreement. If the PDE converges at second order, final + (final − previous space level)/3 should land on the Fourier
value. Recomputed from the stored space changes of all 898 audited points:

| Output | Audited | Final PDE within budget | PDE budget exceeded | Extrapolated PDE within budget (of exceeded) | Median space change / agreement (exceeded) | Extrapolated within budget (all audited) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| delta | 898 | 858 | 40 | 38 | 3.11 | 896 |
| k_gamma | 898 | 851 | 47 | 29 | 3.54 | 880 |
| u | 898 | 882 | 16 | 16 | 3.06 | 898 |

The median ratio of the space change to the final disagreement is near 3, as second-order convergence predicts. Extrapolation recovers
all `u` misses and 38 of 40 Delta misses. It recovers only 29 of 47 KΓ misses, so KΓ near the strike is not fully explained
by space error. Space is the only axis extrapolated. The misses are consistent with PDE error, not with label error, but
KΓ is not proven.

Other facts:

- Observed floors of audited passing points exceeded the Q-02 constants in 84 of 881 (u), 50 of 857 (Delta) and 10 of 850 (KΓ) cases
  (at most 3.7, 2.4 and 1.5 times). For `u` at τ ≤ 0.05 the audit reached 8.33e−5, above even the short-maturity floor in 3 of 118 cases.
- Coverage limits: 1.2 ≤ |x| ≤ 2 has no PDE evidence (bulk checks only). Strata of 120 resolve rates to about ±3 %. The sample is not weighted to the population.

## What this rules out

| Hypothesis | Evidence against |
| --- | --- |
| Bulk Fourier + QuantLib labeling is too slow for a laptop | 865,541 keys, 138 chunks, about 0.4–0.5 h of wall clock for the work on a loaded 10-core Mac |
| Vectorization changes the A01 numbers | Fourier batch vs scalar 1.4e−16 on 300 real points, QuantLib evidence vs scalar 0 on 100 points. Block size does not change bits (test) |
| The P02 stress regimes are fine to accept because the audit passes ~93–98 % | That rate is dominated by far wings. Near the money, 15–20 % (τ ≤ 0.05) and 38–42 % (Feller-failing) of audited points fail a Delta or KΓ check. Gates kept |
| Failures are Fourier or QuantLib disagreement | 16 / 40 / 47 of the 17 / 41 / 48 audit non-acceptances are PDE budget exceedances; Richardson extrapolation recovers 16 / 38 / 29 of them |
| Four ordinary cases fix the floors | Audited floors exceed the constants in 1–10 % of audited passing points, and P02's own short-maturity `u` floor was larger than the ordinary one |
| A label depends on whether the row was sampled | Statuses and floors come from one row-wise rule. A test attaches a failing audit verdict and shows every bulk column unchanged |
| A stale chunk can survive a code or audit change | The stored engine hash must match the current one or the chunk is recomputed (tests for label and audit chunks) |
| Labels depend on worker count or order | Chunks computed in parallel, one of them from a killed earlier call, replayed serially have equal SHA-256 (three replays, below) |
| Pricing can silently drop hard rows | 24 of 24 grid-output counts equal the requested totals, no failures, every unresolved row has a reason |

## Reproduction

```bash
uv run python run.py audit-pde        # 898 points, ~10 min on 9 workers
uv run python run.py label-bulk       # ~25 min on 9 workers, resumable
uv run python run.py label-pilot --vectors 9
uv run python run.py label-manifest   # hashes, reconciliation, A02_summary.json
uv run python run.py label-verify --chunk headline:0
```

Replays of `headline:0` (contains audited row `headline` index 780, written by the killed first call), `dense_strike:2` and `slide8:0` (both
contain audited rows) reproduced the stored SHA-256 exactly: `a2fd82a0…`, `6b953e6b…`, `69685180…`. The audit runs before the bulk run because the
published audit columns and the engine hash depend on it; its selection uses only inputs. Another CPU or library build may change bytes and require a
portability comparison, as for P02.

**Platform note.** Chunk SHA-256 hashes and `label-verify --chunk` replays are platform-specific: byte-equal on macOS arm64, but a Linux or Bouchet replay may differ in the last ulp (GitHub CI's Linux x86_64 ADI solve differs from the macOS-recorded P02 value by 3e-17). A cross-platform check must compare values with a tolerance, not hashes. The stored labels are unchanged.
