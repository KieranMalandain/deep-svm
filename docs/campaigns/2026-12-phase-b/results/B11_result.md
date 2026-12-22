STATUS: AMBER
PROCEED: YES-WITH-CAVEATS
BLOCKED-ON: NONE
SUMMARY: R is faithful to v1.0.0 with listed exceptions: criteria 1, 2, 4, 5 pass; Gamma lobe depths (3) do not.

# B11 — Is run R a faithful rebuild of DeepSVM v1.0.0, errors included?

| | |
| --- | --- |
| **Branch** | `phase-b/B11-v1-fidelity` |
| **Agent / date** | Claude Sonnet 5.6, 2026-12-21 |
| **Wall clock** | about 1.2 h (budget: 4 h) |
| **Commits** | 3, listed below |

## 1. What was done

`scripts/probe_v1_fidelity.py` digitizes the original network curves (Fig. 2, 3, 4) from the report's vector PDFs, evaluates
R and B at B02's inferred states and compares them with the original, the smooth wrong solution payoff + c_b and the Fourier
reference.
The write-up is [v1_fidelity_2026-12-21.md](../../../findings/v1_fidelity_2026-12-21.md); numbers are in
`B11_evidence.json` (78 kB). The criteria and their operational readings were committed (`cd0d759`) before R was evaluated.

## 2. Definition of Done

- [x] Digitize the original network: solid price, Delta, Gamma and black error curves; calibration error stated; not smoothed across x = 0.
- [x] Evaluate R at the same states, over the plausible set; no state refitted to a network curve.
- [x] Compare three curves per panel, with the reference for scale.
- [x] Fig. 2: Adam-end and L-BFGS-end loss, compared with R, with the unspecified definitions stated.
- [x] Fig. 4: six maps for R as plan A8 describes; printed MSEs and ridge compared; treated as qualitative.
- [x] Verdict table in plan A10's terms.
- [x] Overall answer, with the unspecified choices as limits.
- [x] Result, evidence, findings with overlay figures, one PROJECT_STATE line, `scripts/check.py` green.

## 3. The gate

```text
===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.1s
PASS  ruff format     0.1s
PASS  pyrefly         0.7s
PASS  pytest        103.1s
===============================

All gates passed.
```

307 passed, 3 deselected. The runtime-only import check was not re-run: `src/` and the lock are unchanged.

## 4. Measurements

| Criterion | Column 1 | Column 2 | Column 3 |
| --- | --- | --- | --- |
| 1 unit Delta jump, original | pass, 0.998 ± 0.010 | pass, 0.993 ± 0.016 | pass, 0.999 ± 0.005 |
| 2 Delta RMSE ratio (≤ 0.2) | pass, 0.047 [0.042–0.059] | pass, 0.043 [0.035–0.056] | pass, 0.006 [0.006–0.016] |
| 3 Gamma lobes (≤ 0.30) | fail, 0.76 [0.64–0.96], 0/7 | state-dependent, 0.24 [0.12–0.41], 8/11 | state-dependent, 0.26 [0.06–1.56], 6/14 |
| 4 peak price error orig/R | pass, 1.08 [1.06–1.12] | pass, 0.99 [0.95–1.00] | pass, 1.00 [0.97–1.02] |
| 5 losses R/orig (≤ 3) | pass: Adam end 1.42, final 2.20 | | |

## 5. What was ruled out, and by what evidence

- That the original priced accurately near the strike: its Delta curve is 21 to 135 times nearer to R than to the true Delta, and
  5 to 6 times nearer to R than to the bare payoff.
- That Figure 3 can identify the sampling warp: B agrees with the original as well as R does.
- That the report's printed Fig. 4 MSEs are a plain mean, geometric mean or median of its maps: none of these reproduces them.

## 6. Caveats

- **Criterion 3 is not met.** Column 1's original trough is −1.28 against R's −2.25. It affects the claim "rebuilt with its
  errors" at the depth of the negative Gamma lobe. Seeds 29 and 43 (`--run`) would show whether this is seed spread.
- **All states are INFERRED**, and B02's stored grid states include K = 1.018 entries whose reference price is off the dashed
  curve by up to RMS 0.038.
- **The error axes of columns 2 and 3 are inferred** from the figure's own price panel. My first two calibrations of column 3
  were wrong; criterion 4 passed under all three.
- **Figure 4's averaging is unspecified**, so its comparison is qualitative and its verdicts are judgments, without a threshold.
- **One seed.**

## 7. Observations

- R's deep out-of-the-money error is 10 to 10⁷·⁵ times the original's at x = −2 (both below 1e-10 of strike). No criterion
  covers it.
- Criterion 5 would fail for R (not for B) if the ATM points had no separate loss term.
- In the bottom-left Fig. 4 panel (r = 0.10, outside the training range) R's median residual is 55 times the original's.
- A Fourier midpoint spacing of 0.25 aliases at about 3.5e-6 in price. The script uses 0.0625.

## 8. Questions raised

NONE.

## 9. Commits

```text
cd0d759  Fix how the B11 fidelity criteria are read before any comparison is computed
e695381  this result, the script, evidence, findings, figures and the PROJECT_STATE line
(third)  review fixes
```

## 10. Files changed

`scripts/probe_v1_fidelity.py`, `docs/findings/v1_fidelity_2026-12-21.md`, `docs/findings/figures/b11_*.png` (4),
`docs/campaigns/2026-12-phase-b/results/B11_{result.md,evidence.json}`, `docs/PROJECT_STATE.md`.

## 11. Review

APPROVE-WITH-FIXES. Criteria 1 to 4 were reproduced by the reviewer with independent code; no criterion or verdict changed.
Fixed: the original's curves are now read along the drawn line at dropped vertices (column 2 and 3 Gamma beside the strike,
Gamma RMSE, figures); whole-pool Adam-end loss is the first L-BFGS closure; post hoc discrimination table; box and Feller
status; all exceptions and the criterion 5 loss-reading dependence moved into the Answer; `seeds` stage and per-run table for
seeds 29 and 43. Where my numbers differ from the review's: with no ATM term or a pooled ATM, the final-loss ratios are 0.29
and 0.32 (review 0.27, 0.31; the fourth-moment term is kept here); the largest wing error on the grid is 3.2e-4 (review
3.5e-4, which includes x = −0.5 itself); C3 lobe signs hold for every network scored, so they separate only the bare payoff.

The model is Claude Sonnet 5.6. Commits `cd0d759` and `e695381` carry a "Sonnet 5.5" trailer taken from the task prompt;
pushed history is not rewritten.
