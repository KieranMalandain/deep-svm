# Validation reference labels and stratified PDE audit

- **Date** 19 December 2026
- **Scope** A02, [task](../campaigns/2026-12-phase-a/tasks/A02.md), based on `d67a5cf`
- **Status** Every frozen validation and diagnostic key is labeled and reconciled. Zero
  failures. Short-maturity Delta/KΓ and strict-Feller outputs stay `unresolved` by rule
  ([Q-A01](../campaigns/2026-12-phase-a/QUESTIONS.md)). The P02 floors look optimistic for a
  minority of points ([Q-A02](../campaigns/2026-12-phase-a/QUESTIONS.md)).

Only public validation and diagnostic arrays were read. `sealed_inputs` was not opened, priced
or copied. The label manifest, SHA-256 of every output file and the full reconciliation are in
[A02_summary.json](../campaigns/2026-12-phase-a/results/A02_summary.json). The arrays live under
ignored `data/a02_labels/`.

## What was run

| Piece | Setting |
| --- | --- |
| Engine | A01 Fourier (cutoff 2048, 32,768 nodes), vectorized in `deep_svm.batch`, matching the scalar engine to 1.4e−16 on 300 real validation points (unit tests assert ≤ 1e−14) |
| Independent engine | QuantLib 1.44.1 Gatheral log, order 192, with order 144, a put and four centered spot bumps per query |
| Keys | headline 413,696, dense strike 446,464, `slide8` 4,010, `slide8_strike_offsets` 120, `figure3` 1,203, `figure3_strike_offsets` 36, `figure3_scale` 9, `expiry` 3. Total 865,541 |
| Chunks | 138, four branch vectors each. Resumable, atomic writes, deterministic bytes |
| Engine hash | `560d0b36e2588a9a159dd9c8e820b9906b857e299a62c841c55d5222ae121dde` (binds code, budgets, versions) |
| Manifest hash | `9e0fe9bbea27bfe1a9651cb32f55cfc57bd93db1b18a1c832bee77910839ace3` over 213 files |

## Status rule

Q-02 accepted the P02 provisional ordinary floors and decoupled the PDE from bulk labeling.
The rule uses only values frozen at P02 (`config/convergence.yaml`, [convergence findings](convergence_2026-12-18.md)).
`tests/test_labels.py` asserts the budgets and floors equal those files.

For each positive-time query and output, `accepted` requires **all** of:

1. Fourier convergence: cutoff 1024 vs 2048 and 16,384 vs 32,768 nodes agree within the budget.
2. `u`: QuantLib order 192 price, order 144 vs 192, and put-call parity agree within 1e−8.
3. Delta and KΓ: centered physical-spot bumps at h/S = 0.0005 and 0.00025 in **both** engines
   change by ≤ 5e−6 (Delta) and ≤ 5e−4 (KΓ), and the finest bump agrees with the analytic
   Fourier Delta and KΓ within the same budget.
4. Value shape (1e−8 slack): lower ≤ u ≤ S/K, 0 ≤ Delta ≤ 1, KΓ ≥ 0. A violation demotes all three outputs, as in P02.
5. No P02-unresolved regime gate: Delta and KΓ at τ ≤ 0.05, and all three outputs when
   2κθ ≤ σ² (strict Feller fails).
6. If the row was audited, the full P02 PDE evidence also passed (see below).

An accepted output's floor is the Q-02 constant (u 2.62e−5, Delta 4.18e−4, KΓ 1.71e−2). An audited
accepted row reports the larger of the constant and its own largest observed discrepancy.
Anything else with a finite estimate is `unresolved` with a null floor and a reason naming the failing
check. A non-finite or crashed engine is `failed` with typed nulls (none occurred). At τ = 0 the
payoff is exact: u, and Delta and KΓ off the strike, are `accepted` with floor 0. Delta and
KΓ at the expiry strike are `undefined`. σ = 0 would be `failed` with a reason; no Phase A grid uses it.

The bulk rule is the P02 comparison set minus the PDE. The audit adds the PDE.
Nothing is promoted by the audit.

## Timings

| Stage | Rows or points | Wall | CPU |
| --- | ---: | ---: | ---: |
| Pilot, 18 vectors | 30,240 | 96.0 s (315 rows/s) | 811 s |
| Forecast of the full bulk run from that pilot | 865,541 | 0.76 h | |
| **Full bulk run, 9 worker processes** | **865,541** | **1,435 s (0.40 h), 603 rows/s** | **13,387 s** |
| PDE audit, 900 points | 900 | 704 s | 6,018 s (6.7 s per point) |

The machine was shared with another agent (load average 30–70 on 10 cores), so the pilot forecast
was conservative. An earlier 4-vector pilot (6,720 rows, 20.6 s) used fewer jobs than workers and is
not representative. The stop threshold of 4 hours was never approached.

## Reconciliation

Every requested key appears exactly once, in frozen order, with coordinates equal to the frozen
array and one status per output. Counts sum to the requested total in all 24 grid-output pairs.

| Grid | Output | accepted | unresolved | undefined | failed | Sum | Requested |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| headline | u | 413,603 | 93 | 0 | 0 | 413,696 | 413,696 |
| headline | delta | 392,980 | 20,716 | 0 | 0 | 413,696 | 413,696 |
| headline | k_gamma | 392,977 | 20,719 | 0 | 0 | 413,696 | 413,696 |
| dense_strike | u | 446,303 | 161 | 0 | 0 | 446,464 | 446,464 |
| dense_strike | delta | 424,022 | 22,442 | 0 | 0 | 446,464 | 446,464 |
| dense_strike | k_gamma | 424,114 | 22,350 | 0 | 0 | 446,464 | 446,464 |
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
| atm | 12,288 | 12,279 / 9 / 0 / 0 | 11,668 / 620 / 0 / 0 | 11,669 / 619 / 0 / 0 |
| headline | 413,696 | 413,603 / 93 / 0 / 0 | 392,980 / 20,716 / 0 / 0 | 392,977 / 20,719 / 0 / 0 |
| high_variance | 106,050 | 106,043 / 7 / 0 / 0 | 100,596 / 5,454 / 0 / 0 | 100,596 / 5,454 / 0 / 0 |
| in_box | 413,696 | 413,603 / 93 / 0 / 0 | 392,980 / 20,716 / 0 / 0 | 392,977 / 20,719 / 0 / 0 |
| low_variance | 31,815 | 31,812 / 3 / 0 / 0 | 30,192 / 1,623 / 0 / 0 | 30,192 / 1,623 / 0 / 0 |
| passes_feller | 413,696 | 413,603 / 93 / 0 / 0 | 392,980 / 20,716 / 0 / 0 | 392,977 / 20,719 / 0 / 0 |
| short_positive_time | 20,705 | 20,617 / 88 / 0 / 0 | 0 / 20,705 / 0 / 0 | 0 / 20,705 / 0 / 0 |
| wings | 401,408 | 401,324 / 84 / 0 / 0 | 381,312 / 20,096 / 0 / 0 | 381,308 / 20,100 / 0 / 0 |

### Per SPEC §5 slice, dense strike

| Slice | Requested | u (acc / unres / undef / fail) | Delta | KΓ |
| --- | ---: | --- | --- | --- |
| atm | 446,464 | 446,303 / 161 / 0 / 0 | 424,022 / 22,442 / 0 / 0 | 424,114 / 22,350 / 0 / 0 |
| headline | 446,464 | 446,303 / 161 / 0 / 0 | 424,022 / 22,442 / 0 / 0 | 424,114 / 22,350 / 0 / 0 |
| high_variance | 114,450 | 114,450 / 0 / 0 / 0 | 108,564 / 5,886 / 0 / 0 | 108,564 / 5,886 / 0 / 0 |
| in_box | 446,464 | 446,303 / 161 / 0 / 0 | 424,022 / 22,442 / 0 / 0 | 424,114 / 22,350 / 0 / 0 |
| low_variance | 34,335 | 34,282 / 53 / 0 / 0 | 32,496 / 1,839 / 0 / 0 | 32,587 / 1,748 / 0 / 0 |
| passes_feller | 446,464 | 446,303 / 161 / 0 / 0 | 424,022 / 22,442 / 0 / 0 | 424,114 / 22,350 / 0 / 0 |
| short_positive_time | 22,345 | 22,184 / 161 / 0 / 0 | 0 / 22,345 / 0 / 0 | 0 / 22,345 / 0 / 0 |

Slices overlap, as in the scorecard. Outside the τ ≤ 0.05 slice only 5 / 11 / 14 headline and 0 / 97 / 5
dense-strike rows (u / Delta / KΓ) are unresolved. The dense-strike Delta cases are
bump-refinement failures near the strike at τ just above 0.05. The `u` failures at short
maturity are mostly the cutoff-1024 comparison, as P02 anticipated for small τ.

Diagnostics: `slide8` and `figure3` are 80 % and 67 % strict-Feller failing, so most of their
keys are unresolved by the gate. Their cheap checks pass on 4,010/4,008/4,010 and 1,203/1,203/1,203 rows
(u / Delta / KΓ). `expiry` is exact: u accepted, one undefined Delta and KΓ pair at the strike.

## Stratified PDE audit

900 distinct points: 720 headline, 60 dense strike, 105 `slide8`, 15 `figure3`. Eight input-only
strata, seeded draws (seed 20261219), 120 each except dense ATM (60). A point drawn by two strata
is audited once. Each point received the P02 comparison set with its PDE: last two space, time and
domain levels (`config/settings.yaml`), PDE vs Fourier, plus every cheap check. Budgets are the P02
PDE budgets (1e−4, 1e−3, 2.5e−2). Eligibility is |x| < 1.6 and τ > 0.

| Stratum | Pts | Output | Audit pass | Audit unresolved | Bulk-accepted, audit not | Audit-pass, bulk gated | Max PDE discrepancy | Max audit floor | Floors above P02 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| atm | 120 | delta | 114 | 6 | 2 | 5 | 2.91e-03 | 8.91e-04 | 7 |
| atm | 120 | k_gamma | 111 | 9 | 4 | 4 | 5.40e-01 | 2.04e-02 | 1 |
| atm | 120 | u | 117 | 3 | 3 | 0 | 2.31e-04 | 8.19e-05 | 6 |
| dense_atm | 60 | delta | 53 | 7 | 3 | 3 | 1.26e-02 | 9.34e-04 | 8 |
| dense_atm | 60 | k_gamma | 52 | 8 | 3 | 2 | 1.85e+00 | 2.48e-02 | 4 |
| dense_atm | 60 | u | 59 | 1 | 1 | 0 | 2.83e-04 | 5.01e-05 | 4 |
| feller_failing | 120 | delta | 112 | 8 | 0 | 112 | 7.43e-03 | 5.39e-04 | 2 |
| feller_failing | 120 | k_gamma | 112 | 8 | 0 | 112 | 3.37e-01 | 1.74e-02 | 1 |
| feller_failing | 120 | u | 117 | 3 | 0 | 117 | 1.13e-04 | 5.48e-05 | 6 |
| high_variance | 120 | delta | 120 | 0 | 0 | 5 | 3.10e-04 | 3.10e-04 | 0 |
| high_variance | 120 | k_gamma | 120 | 0 | 0 | 5 | 5.12e-03 | 5.12e-03 | 0 |
| high_variance | 120 | u | 119 | 1 | 1 | 0 | 1.23e-04 | 9.92e-05 | 6 |
| low_variance | 120 | delta | 118 | 2 | 2 | 8 | 4.45e-03 | 9.35e-04 | 8 |
| low_variance | 120 | k_gamma | 116 | 4 | 4 | 8 | 8.79e-02 | 2.34e-02 | 2 |
| low_variance | 120 | u | 120 | 0 | 0 | 0 | 9.94e-05 | 9.94e-05 | 11 |
| ordinary | 120 | delta | 117 | 3 | 3 | 0 | 2.37e-03 | 8.36e-04 | 9 |
| ordinary | 120 | k_gamma | 115 | 5 | 5 | 0 | 6.19e-02 | 1.84e-02 | 2 |
| ordinary | 120 | u | 119 | 1 | 1 | 0 | 1.44e-04 | 9.12e-05 | 19 |
| short_maturity | 120 | delta | 113 | 7 | 0 | 113 | 1.27e-02 | 8.47e-04 | 4 |
| short_maturity | 120 | k_gamma | 112 | 8 | 0 | 112 | 6.02e-01 | 2.24e-02 | 3 |
| short_maturity | 120 | u | 117 | 3 | 2 | 0 | 2.06e-04 | 8.47e-05 | 12 |
| wings | 120 | delta | 119 | 1 | 1 | 3 | 2.65e-03 | 4.45e-04 | 1 |
| wings | 120 | k_gamma | 119 | 1 | 1 | 3 | 2.57e-02 | 1.82e-02 | 1 |
| wings | 120 | u | 119 | 1 | 1 | 0 | 1.08e-04 | 9.80e-05 | 3 |

Strata overlap, so rows are not additive. Measured facts:

- 887 / 866 / 857 of 900 audited points pass every P02 check for u / Delta / KΓ.
- 12 of 13 `u`, 33 of 34 Delta and 42 of 43 KΓ non-acceptances exceed a **PDE** budget. The rest
  are cheap-check failures. A single large dense-ATM KΓ discrepancy (1.85 on a space change) is at a
  τ where the cell-averaged payoff cannot be resolved by the uniform grid.
- Short-maturity and Feller-failing points pass at 93–98 %, close to ordinary points (96–99 %). That
  contradicts the idea that those regimes are uniformly bad. It does not by itself license
  promotion, because P02 left them unresolved. See Q-A01.
- 37 bulk-accepted outputs on audited rows (9 `u`, 11 Delta, 17 KΓ) were demoted to `unresolved`
  because their PDE evidence failed. Their labels carry the audit reason. Audit non-acceptances on rows
  the gates had already left unresolved change nothing.
- The observed floor of audited accepted rows exceeded the Q-02 constant in 67 / 887 (u),
  39 / 866 (Delta) and 14 / 857 (KΓ) cases, with maxima 3.8, 2.2 and 1.5 times the constants.

Coverage limits: the PDE ladder needs |x| < 1.6, so 1.6 ≤ |x| ≤ 2 has no PDE evidence (bulk
checks only). Strata of 120 resolve rates of about ±3 %. The sample is not weighted to the
grid population.

## What this rules out

| Hypothesis | Evidence against |
| --- | --- |
| Bulk Fourier + QuantLib labeling is too slow for a laptop | 865,541 keys, 138 chunks, 1,435 s wall on a loaded 10-core Mac |
| Vectorization changes the A01 numbers | Fourier batch vs scalar 1.4e−16 on 300 real points, QuantLib evidence vs scalar 0 on 100 points. Block size does not change bits (test) |
| P02 stress regimes are uniformly unresolvable | Audit: τ ≤ 0.05 passes every P02 check on 117 / 113 / 112 of 120 points, strict-Feller failing on 117 / 112 / 112 of 120. Not promoted. Q-A01 |
| Failures are Fourier or QuantLib disagreement | Accepted rows: max price disagreement 7.1e−9 (headline) and 3.5e−9 (dense), under the 1e−8 budget. 92–98 % of audit non-acceptances exceed a PDE budget |
| Four ordinary cases fix the Greek floors | Audited floors exceed the constants in 1.6–7.6 % of accepted rows. Q-A02 |
| A crash corrupts the label store | Chunk files appear only by atomic rename. A deleted chunk is rewritten identically (test) |
| Labels depend on worker count or order | Chunks computed in parallel and replayed serially have equal SHA-256 (three replays, below) |
| Pricing can silently drop hard rows | 24 of 24 grid-output counts equal the requested totals. No failures, and every unresolved row has a reason |

## Reproduction

```bash
uv run python run.py audit-pde        # 900 points, ~12 min on 9 workers
uv run python run.py label-pilot --vectors 9
uv run python run.py label-bulk       # ~25 min on 9 workers, resumable
uv run python run.py label-manifest   # hashes, reconciliation, A02_summary.json
uv run python run.py label-verify --chunk headline:17
```

Replays of `headline:17`, `dense_strike:40` and `figure3:0` reproduced the stored SHA-256 exactly:
`782e9e60…`, `b0171dc0…`, `6a2f8912…`. The audit runs before the bulk run, because its demotions and
raised floors enter the labels. The audit selection uses only inputs.
Another CPU or library build may change bytes and require a portability comparison, as for P02.
