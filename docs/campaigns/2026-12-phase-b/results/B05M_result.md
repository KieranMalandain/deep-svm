STATUS: GREEN
PROCEED: YES-WITH-CAVEATS
BLOCKED-ON: NONE
SUMMARY: PILOT: smooth bases close the ATM shortfall (bs 0.093 to 0.002) but trained bs is worse than its bare base off-ATM; Q-B03.

<!--
The four lines above are MACHINE-READ by the next agent. Keep them as the first
four lines of the file, one per line, in this order, with these exact key names.
Everything below is for humans.
-->

# B05M — V2 base-function pilot evaluation (seed 17, B warp, Mac CPU, PILOT): the Q-B02 test

| | |
| --- | --- |
| **Branch** | `phase-b/B05M-v2-pilot-eval` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-21 |
| **Wall clock** | about 1.5 h (budget: 3 h) |
| **Commits** | see section 9. **Opus 5.5 review required before merge** (decides Q-B02) |

**Everything here is PILOT**: CPU, float64, seed 17, warp B, L-BFGS truncated at 500 of 5,000, one run per arm. Not the Phase B baseline.

---

## 1. What was done

Added `scripts/probe_v2_eval.py` (stages `collect`, `evals`, `jumps`, `rows`, `summarize`, `tables`), which drives `run.py eval` and `run.py jump-check`
for the four V2 arms, recomputes per-row predictions for those four and the Eq. 10 B arm, and builds `B05M_evidence.json` (203 KB). Wrote
`docs/findings/v2_bases_pilot_2026-12-21.md`, one `PROJECT_STATE.md` line and Q-B03. `eval` and `jump-check` load the new bases from the checkpoint's config with no
`src/` change (the jump tool uses target 0 for the smooth bases and target 1 for `eq10` and `payoff_signed`). Nothing in `src/`, configs, labels, floors, gates or slices
changed; the run directories and `data/b01_pilot` were only read; `sealed_inputs` was never touched.

## 2. Definition of Done

- [x] **Scorecards.** 16 evaluations ran (4 arms × {`adam_end`, `final`} × {`headline`, `dense_strike`}, `--figure` on `final`). All slices, metrics and Gamma-shape fields: findings section 1 and
  `B05M_evidence.json` (`scorecards`). 0 failures; empty slices (`fails_feller`, `out_of_box`, `expiry`) and ineligible ones (`short_positive_time` Delta/KΓ) listed, not dropped.
- [x] **Five-arm comparison at `final`.** Findings section 1: price, Delta, KΓ MAE for 9 slices with ratios to ctl and Eq. 10; ATM time value at x = 0 (median over vectors and over rows); τ-band
  (< 0.01, 0.01–0.05, ≥ 0.05) and ν-tercile breakdown for ATM and headline; wings including x ≤ −1.5; totals, `expiry`, `short_positive_time`, `out_of_box`.
  The Eq. 10 arm's recomputed rows reproduce B03's scorecard MAEs on every checked slice and output (`eq10_rows_vs_b03_scorecards.all_agree = true`).
- [x] **Paired rows.** Findings, "Paired rows".
- [x] **Dense-strike Delta.** Findings, "Dense-strike Delta": w, median e at 0 and ±1e-7 for all five arms, `final` and `adam_end` (evidence).
- [x] **A1 jump.** All 8 V2 checkpoints plus B03's Eq. 10 pair: findings table. Target stated.
- [x] **Bounds.** Counts and fractions by τ band, both grids, both lower-bound definitions, upper bound and KΓ < 0: findings "Bounds".
- [x] **Training record.** Loss components, validation residual, RAR counts and selection trend, segment-head loss and whether still falling: findings "Training record", with the a010 sentence.
- [x] **Answer to Q-B02 (PILOT).** Findings; Q-B03 appended to `QUESTIONS.md`.
- [x] **Write-up.** This file, the findings doc, `B05M_evidence.json` (regenerable: `probe_v2_eval.py summarize` then `tables`, re-run byte-identical), `PROJECT_STATE.md` line.
- [x] **Gate.** Section 3.

## 3. The gate

```text
304 passed, 3 deselected, 1 warning in 81.6s

===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.0s
PASS  ruff format     0.0s
PASS  pyrefly         0.5s
PASS  pytest         81.6s
===============================

All gates passed.
```

## 4. Measurements (PILOT)

Headline grid, `final`, ATM = |x| ≤ 0.05:

| | eq10 | ctl | a010 | a030 | bs |
|---|---|---|---|---|---|
| price MAE, headline | 1.085e-2 | 1.357e-2 | 1.241e-2 | 5.016e-3 | 4.679e-3 |
| price MAE, ATM | 9.309e-2 | 9.315e-2 | 7.567e-3 | 3.533e-3 | 1.970e-3 |
| Delta MAE, ATM | 0.3046 | 0.3177 | 0.0361 | 0.0170 | 0.0168 |
| KΓ MAE, headline | 0.2705 | 0.5736 | 0.7609 | 0.5393 | 0.3027 |
| time value at x = 0, model mean (label 0.1198) | 0.0103 | 0.0102 | 0.1142 | 0.1217 | 0.1185 |
| median model / label at x = 0 | 0.069 | 0.072 | 0.953 | 1.013 | 0.991 |
| max \|J − target\| at eps 1e-7 (target) | 1.7e-7 (1) | 1.3e-8 (1) | 1.2e-6 (0) | 9.6e-7 (0) | 1.2e-6 (0) |
| spec-lower-bound breaches (headline rows, any / > 1e-3); eq10 is structurally ≥ the payoff (τ·Softplus ≥ 0), the signed-head arms have no guarantee | 0 / 0 | 152,418 / 123,993 | 85,891 / 75,313 | 96,394 / 77,159 | 85,492 / 66,071 |
| discounted-bound breaches > 1e-3 | 62,830 | 168,393 | 105,041 | 133,788 | 127,070 |
| negative prices u < 0 / u < −1e-3 | 0 / 0 | 151,481 / 123,706 | 61,297 / 54,475 | 81,084 / 66,102 | 74,549 / 58,241 |
| bare-base headline price / Delta / KΓ MAE (head = 0) | 0.0204 / 0.0516 / 0.2754 | same | 9.0e-3 / 3.8e-2 / 0.288 | 1.2e-2 / 2.5e-2 / 0.139 | 3.2e-3 / 1.0e-2 / 0.060 |
| bare-base ATM price MAE; time value at x = 0 | 0.103; 0 | same | 0.067; 0.047 | 0.021; 0.115 | 0.014; 0.128 |

The KΓ ≡ 0 predictor has headline KΓ MAE 0.2754, so Eq. 10's 0.2705 is a null predictor. Bare bases breach nothing beyond 1e-3 (smooth bases) on the spec bound, upper bound or positivity; the breaches are created by the trained signed head.

## 5. What was ruled out, and by what evidence

- The signed head as the cause of the gain: ctl equals Eq. 10 at the money (ratio 1.001 on ATM price MAE, time value 0.0102 against 0.0103).
- An evaluation-path difference for the Eq. 10 arm: its rows, recomputed from the checkpoints here, give B03's MAE on every checked slice/output.
- A V2-A small-τ blow-up **on price**: ATM price MAE at τ < 0.01 is 2.0e-3 (a010) against 5.2e-3 (ctl). Not ruled out for Delta/KΓ, whose short-τ labels are unresolved.
- An R-style deep-left overshoot (0.122 on v097): none of the V2 arms reaches that on v097 (max 0.099, a010, at v097-s14-x006), but they have a broader error floor there.

## 6. Caveats

1. **PILOT only.** One seed, one warp, L-BFGS at 10%. ctl stalled; a010, a030, bs were still falling 11%, 9% and 15% per 50 iterations at 500, so the order among them may change.
2. **KΓ at τ < 0.05 and Delta there are unscorable** (labels unresolved), so V2-A's 1/√τ risk is checked on price only.
3. **Bare-base control (added after review).** Trained bs is worse than its own untrained base on headline price (4.68e-3 against 3.25e-3), Delta (2.04e-2 against 1.01e-2) and KΓ (0.303 against 0.060); it is better only near the money. a030 is the only arm whose training beats its base on headline price. The recommendation (V2-B) is conditional on a full-length run beating the bare BS base off the money; the KΓ, low-ν, wing, negative-price and bound costs are signed-head effects (ctl shows them), not base effects.
4. The A1 jump ratio 0.952 = 1/1.05 by construction for smooth u, so that check cannot fail for the smooth bases; the continuity evidence is J ∝ eps.
5. The scorecard's own `price_violations` uses the discounted lower bound; the task's wording (u < max(eˣ − 1, 0)) is the weaker bound. Both are reported. Labels satisfy both to 1e-13.
6. The B03 "41 rows at x = 0" population is a different (smaller) set than the 3,891 x = 0 rows with τ > 0.05 used here; the means agree (Eq. 10: 0.0103 here, 0.0095 R and about 0.0098 in B03's |x| ≤ 0.01 table).

## 7. Observations

- ctl's loss is ten times Eq. 10's (7.5e-4 against 7.1e-5) and it stalls in L-BFGS: a signed head without a smooth base has the c_b trap without the Softplus's help.
- Delta at the money was also worse for ctl than for Eq. 10 on the dense grid (median e 0.088 against 0.054).
- Evidence JSON is 203 KB (budget about 200): floats rounded to 7 significant digits, `breakdown_tau_nu` and `paired_rows_headline` kept for `final` only.

## 8. Questions raised

**Q-B03** (appended): carry V2-B to a full-length CUDA run beside the Eq. 10 pair? Proposed default: yes, V2-B only. Kieran decides.

## 9. Commits

`git log epic/phase-b..HEAD` is authoritative.

## 10. Files changed

```text
docs/PROJECT_STATE.md
docs/campaigns/2026-12-phase-b/QUESTIONS.md
docs/campaigns/2026-12-phase-b/results/B05M_evidence.json
docs/campaigns/2026-12-phase-b/results/B05M_result.md
docs/findings/v2_bases_pilot_2026-12-21.md
scripts/probe_v2_eval.py
```
