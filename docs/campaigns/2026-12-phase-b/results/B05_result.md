STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: PRODUCTION seed 17: R≈B, regen exact, ATM shortfall unchanged (model on c_b); loss 4-5x lower, no scorecard moved >6%.

<!--
The four lines above are MACHINE-READ by the next agent. Keep them as the first
four lines of the file, one per line, in this order, with these exact key names.
Everything below is for humans.
-->

# B05 — Seed-17 production evaluation (R and B, full recipe, Colab A100)

| | |
| --- | --- |
| **Branch** | `phase-b/B05-seed17-eval` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-21 |
| **Wall clock** | about 2 hours (budget: 3 hours) |
| **Commits** | see section 9. **Opus review required before merge** (first Phase B baseline evidence) |

**Everything here is PRODUCTION (seed 17, CUDA-trained on a Colab A100 from `v0.3.0rc3` = `133f772`, Mac-evaluated on CPU in float64, full 5,000-iteration L-BFGS).** One seed: no R-versus-B ranking.
Compute units for the session (597.14 before, 584.68 after) were supplied by the orchestrator, not measured here.

---

## 1. What was done

Added `scripts/probe_production_eval.py` (stages `collect`, `evals`, `jumps`, `rows`, `pilot-rows`, `extras`, `summarize`, `tables`). It drives `run.py eval` and `run.py jump-check` on the
production checkpoints, recomputes per-row predictions with the library's `predict` (checked against the scorecards), recomputes the B03 pilot `final` rows from the pilot checkpoints (read in place), computes c_b
at x = 0 from the Fourier reference, evaluates the models on B02's 99 stress points, and builds `B05_evidence.json` (206 KB, a little over the 200 KB budget) from `data/b05_eval/`. Wrote
`docs/findings/seed17_production_2026-12-21.md` and one `PROJECT_STATE.md` line. The CUDA checkpoints load on the Mac CPU with no `map_location`, `src/` or config change. Nothing in `src/`, configs, labels, floors, gates or slices
changed; `~/deep-svm-runs/colab/v0.3.0rc3/` and `data/b01_pilot/` were only read; `sealed_inputs` was never touched.

---

## 2. Definition of Done

- [x] **Checkpoint loading.** `run.py eval` and `jump-check` load the CUDA-trained checkpoints on the Mac CPU unchanged (`src/` untouched).
- [x] **Scorecards.** All 8 evaluations ran ({R, B} × {`adam_end`, `final`} × {`headline`, `dense_strike`}), `--figure` on `final`. The slices, metrics and Gamma-shape fields B03 used are in the findings section 1 and the evidence JSON. Failures 0; unresolved labels
  (for example 85 of 413,696 headline prices) are not scored; empty slices (`fails_feller`, `out_of_box`, `expiry`; `wings` on the dense-strike grid) and ineligible ones (`short_positive_time` Delta and KΓ: 0 of 20,705 and 22,345) are listed, not dropped.
- [x] **Regeneration (Gate B condition 1).** The two `final` headline evaluations re-run into `data/b05_eval/regen/`: scorecard JSONs identical (largest difference 0.0) for R and for B, `seconds` and figure path excluded. Same machine only. Training ran on CUDA and
  evaluation on the Mac CPU; no cross-platform bit-equality is asserted, and the doc says so.
- [x] **A1 jump on trained weights.** `max |J−1|` at eps 1e-2 (1e-7): R `adam_end` 5.8e-4 (5.8e-9), B `adam_end` 5.3e-4 (5.3e-9), R `final` 2.5e-2 (3.5e-7), B `final` 2.3e-2 (2.6e-7). All four at ratio 0.952 of the A03 tolerance (limit 1).
- [x] **Dense-strike Delta (Q-A03).** Median e at x = 0: 0.0531 (R), 0.0529 (B) at `final`, 0.0955 and 0.0916 at `adam_end`; at ±1e-7: 0.5524 and 0.4476 (R), 0.5522 and 0.4478 (B), summing to 1.000. Contamination half-width **">0.05" for all 3,885 complete curves**, both runs, both stages (211 short-τ curves
  are unlabelled or partial); w / √(ντ) is not resolvable inside the window (median √(ντ) 0.278). The error decays on the scale √(ντ) (median e 0.50, 0.50, 0.48, 0.43, 0.35, 0.16 for |x|/√(ντ) of 0 to 3): **a band, not the x = 0 point.**
- [x] **ATM time value and the c_b mechanism (Q-B02 / B03 §8).** At x = 0 (3,891 rows, τ > 0.05): label 0.1198, model 0.0104 (R), 0.0106 (B); pilot 0.0103 and 0.0103. **Full-length L-BFGS does not change the shortfall** (mean error against the label 0.1093 and 0.1092 against the pilot's 0.1094 and 0.1095), and the model
  still sits on c_b (mean 0.0106): mean |model − c_b| 2.8e-4 (R), 2.4e-4 (B) against 6.5e-4 and 5.7e-4 for the pilot, correlation 0.9994 and 0.9993. Findings section 5.
- [x] **Bounds.** Spec bound max(eˣ−1, 0): 0 breaches of 413,696 rows (R and B, both stages; structural for Eq. 10). Scorecard's discounted bound: 133,378 (R) and 147,940 (B) breaches (41,499 and 42,698 beyond 1e-3; max 0.038); u < 0 and u > eˣ: 0. KΓ < 0: 147,930 (R), 115,544 (B). KΓ
  against the KΓ ≡ 0 reference (0.2754 on the headline grid): R 0.2703 (0.982×), B 0.2700 (0.980×), **ATM 1.746 and 1.740 against 1.665 (1.049× and 1.045×, worse than predicting 0).** Findings section 8.
- [x] **Paired R vs B (Gate B condition 2).** B/R MAE for ATM, short-maturity, low-variance and stress slices is in section 4 below; the scorecard's stress slices are empty, so stress uses the B02 99-point set (and says so). Paired-row fractions (B smaller): price 0.527, Delta 0.550, KΓ 0.560. **B03's R-only v097 deep-left-wing overshoot is gone**: R `final`
  prices `validation-headline-v097-s14-x000` at 1.8e-8 (pilot 0.1218), and 0 rows at x ≤ −1.5 have price error above 0.01 for R or B (pilot R: 153, all on v097).
- [x] **Production vs pilot.** Slice by slice for each warp (findings section 6): price MAE improved 2% to 3% (headline, wings), 6% for B low-variance; on the headline grid Delta and KΓ MAE moved at most 1.3%; nothing at the money moved. R's headline Delta max fell 1.072 → 0.625 and KΓ max 13.2 → 11.4; dense-strike KΓ max rose 6.5% (R) and 7.3% (B).
- [x] **Training record and cost.** Findings sections 9 and 10. Loss (whole pool) `initial` 1.255 (R) / 1.253 (B), `adam_end` 6.15e-4 / 7.75e-4, `final` 1.62e-5 / 1.92e-5 (pilot 8.60e-5 / 7.08e-5); validation residual `adam_end` 8.5e-5 / 9.4e-5, `final` 1.54e-6 / 1.65e-6; the loss was **still falling** at iteration 5,000 (−3.2% R, −3.4% B per 250 iterations).
  Measured: 37.1 / 37.3 min training, 37.3 / 37.4 min driver wall; 1.128 / 1.134 closures per iteration; 0.309 s per closure; 0.0454 / 0.0460 s per Adam update; copy to Drive 8.5 s per run. Against the B06C forecast of 36 min: +3.8% and +4.6%. Compute units 12.46 for the session (about 5.96 and 5.98 per run derived at 9.59 units/h, against 5.7).
- [x] **Structural vs empirical (Gate B condition 3).** Findings section 11: 5 structural, 4 empirical, 6 unexplained, each with its evidence.
- [x] **Write-up.** This file, `docs/findings/seed17_production_2026-12-21.md` (leads with what this shows and cannot show), `B05_evidence.json` (206 KB; regenerable by `scripts/probe_production_eval.py summarize`, re-run byte-identical), one `PROJECT_STATE.md` line.
- [x] **Gate.** `uv run python scripts/check.py` green (section 3).

---

## 3. The gate

```text
307 passed, 3 deselected, 1 warning in 87.76s (0:01:27)

===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.0s
PASS  ruff format     0.0s
PASS  pyrefly         0.6s
PASS  pytest         88.9s
===============================

All gates passed.
```

---

## 4. Measurements (PRODUCTION, seed 17)

Paired R vs B, `final`, headline grid (MAE R / B, ratio B/R):

| slice | price | Delta | KΓ |
| --- | --- | --- | --- |
| atm | 9.30e-2 / 9.28e-2 (0.998) | 0.3043 / 0.3044 (1.000) | 1.746 / 1.740 (0.996) |
| short_positive_time | 6.77e-4 / 6.79e-4 (1.003) | 0 eligible | 0 eligible |
| low_variance | 4.23e-3 / 4.26e-3 (1.007) | 2.81e-2 / 2.81e-2 (0.999) | 0.2582 / 0.2571 (0.996) |
| high_variance | 1.59e-2 / 1.59e-2 (1.000) | 6.51e-2 / 6.50e-2 (0.999) | 0.2816 / 0.2815 (1.000) |
| wings | 8.13e-3 / 8.15e-3 (1.002) | 4.25e-2 / 4.24e-2 (0.998) | 0.2251 / 0.2250 (1.000) |
| headline | 1.065e-2 / 1.066e-2 (1.001) | 5.02e-2 / 5.02e-2 (0.999) | 0.2703 / 0.2700 (0.999) |
| stress, B02 99 points | 1.415e-2 / 1.424e-2 (1.006) | 0.1784 / 0.1787 (1.002) | 3.082 / 3.082 (1.000) |
| stress, Feller-failing (30) | 1.001e-2 / 1.034e-2 (1.033) | 0.1206 / 0.1216 (1.009) | 1.775 / 1.759 (0.991) |

The scorecard's own stress slices (`fails_feller`, `out_of_box`, `expiry`) have 0 requested rows; the stress rows use B02's 99 Fourier-labelled points. One seed cannot rank the warps.

x = 0 time value (τ > 0.05, 3,891 rows): label 0.1198; model R 0.0104, B 0.0106; pilot R 0.0103, B 0.0103. Mean |model − c_b| 2.8e-4, 2.4e-4 (pilot 6.5e-4, 5.7e-4).

## 5. What was ruled out, and by what evidence

- **A defect in the Mac evaluation of CUDA checkpoints:** they load unchanged; regeneration is exact; A1 holds; 138 recomputed-row comparisons agree with the scorecards to 8.9e-16 (30 of them against B03's pilot scorecards).
- **Undertraining as the cause of the ATM shortfall:** loss 3.7 to 5.3 times lower, distance to c_b 2.3 to 2.4 times smaller, shortfall unchanged.
- **A warp effect on seed 17:** every B/R MAE ratio is within 0.942 and 1.011 on every scored slice, both grids, both stages (maxima 0.994 to 1.011).
- **The Adam phase differing between CUDA and CPU at the metric level:** the pilot's and production's `adam_end` scorecards agree to 3 to 4 digits (ATM price MAE 0.0930 and 0.0928; negative-Gamma 0.542 and 0.452). This is not a bit-equality claim.
- **The L-BFGS length as the reason for the v097 overshoot:** not ruled in or out (one pilot, one production run).

## 6. Caveats

None required (STATUS is GREEN); the limits that matter are in the findings. In short: one seed, so no R/B ranking; the v097 overshoot's cause is unidentified; the structural reading of the KΓ null, the Delta band and the bound breaches is inference from the c_b result, not separately tested; the evidence JSON is 206 KB.

## 7. Observations

- **README status row is stale** (`docs/campaigns/2026-12-phase-b/README.md`: "evaluation ready once fetched"); outside this task's files, for the orchestrator.
- The scorecard names an all-positive-τ slice `headline`, which collides with the grid name (also noted in B03 and A04).
- **B/R KΓ max ratio is 1.011** on the headline grid: the worst KΓ row is 11.40 (R) and 11.52 (B), both at ATM and low variance.
- **L-BFGS creates a few large negative-KΓ rows** (max −3.4 at `final` against −0.03 at `adam_end`); their location was not examined.
- **Closures per iteration rise from 1.07 (first segment) to about 1.16** over the run, so B03's and B06C's figures from the first 250 to 500 iterations under-read the later ones; the B06C forecast was low by about 4% to 5% for this reason.
- The final loss's ATM component is 87% (R) and 76% (B) of the total.
- `PROJECT_STATE.md` still lists B05M as "not merged" on the epic; not changed here.

## 8. Questions raised

NONE appended to `QUESTIONS.md`.

## 9. Commits

```text
git log epic/phase-b..HEAD is authoritative.
```

## 10. Files changed

```text
docs/PROJECT_STATE.md
docs/campaigns/2026-12-phase-b/results/B05_evidence.json
docs/campaigns/2026-12-phase-b/results/B05_result.md
docs/findings/seed17_production_2026-12-21.md
scripts/probe_production_eval.py
```
