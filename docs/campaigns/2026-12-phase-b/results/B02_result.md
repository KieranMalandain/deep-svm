STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: Stretched PDE converges to Fourier labels at 99 stress points; Fig. 3 fits tau~0.48-0.49, K=1 (all 3 columns).

# B02 — Stress PDE refinement and Figure 3 digitization

| | |
| --- | --- |
| **Branch** | `phase-b/B02-stress-and-fig3` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-20 |
| **Wall clock** | about 3 h 40 min including the 46 min PDE run, plus the review round (budget: 3 hours; **over budget**) |
| **Commits** | 2, listed below |

## 1. What was done

`scripts/probe_stress_pde.py` is an independent stretched-grid mCS-ADI (sinh clustering at x = 0 and ν = 0, cell-averaged payoff) refined in x, ν, time and domain
separately. It was run on 99 points: the P02 pilot and confirmation cases, `validation-headline-v008-s01-x051`, all 46 near-money (|x| ≤ 0.2) audit points in the short-τ and Feller-failing strata, and
42 other audit non-acceptances. `scripts/probe_fig3_fit.py` reads the dashed Figure 3 curves from the report's vector PDF, calibrates each panel, and fits (ν, τ, K) against the Fourier pricer. Findings:
`docs/findings/historical_and_stress_2026-12-20.md`; numbers: `B02_evidence.json`. Nothing about any label status, floor or gate was changed.

## 2. Definition of Done

- [x] Figure 3 dashed reference curves digitized with axis calibration error documented; inferred (ν, τ, K) fits reported alongside the A7 fallback (no neural network fitted).
- [x] Stretched-grid PDE independently refines Δx and Δν on the unresolved stress points and reports achieved discrepancies and would-be status/floors (evidence only, nothing applied).
- [x] `uv run python scripts/check.py` green and pasted; findings and result written.
- [x] (B02) A02's near-money unresolved Greeks included, with the PDE-versus-label evidence for Q-A01 and Q-A02.

## 3. The gate

```text
PASS  lockfile        0.0s
PASS  ruff lint       0.0s
PASS  ruff format     0.0s
PASS  pyrefly         0.7s
PASS  pytest        108.1s   (247 passed, 3 deselected)
All gates passed.
```

## 4. Measurements

| Result | Value |
| --- | --- |
| Points run | 99 (11 full ladders to 1281 × 641 × 512, 88 to 641 × 321 × 256 plus doubling) |
| Verdicts (297 point-outputs) | 256 PDE error, 41 inconclusive (not yet asymptotic), 0 label suspect |
| Worst finest gap, all points: u / Delta / KΓ | 1.4e−5 / 5.5e−5 / 4.5e−3 (P02 budgets 1e−4 / 1e−3 / 2.5e−2) |
| Near-money audit unresolved outputs (u / Delta / KΓ) | 6 / 13 / 15, all within budget on the stretched grid |
| Convergence | second order (last-level ratio median 4.0 for u and Delta, 3.5–4.0 KΓ) |
| confirm-short, k = 4 gap: u / Delta / KΓ | +1.1e−7 / +1.4e−5 / +7.4e−4 (P02 uniform worst 1.5e−2 Delta, 9.3e−1 KΓ) |
| confirm-feller, k = 4 gap | +5.6e−7 / +8.1e−6 / −8.6e−4 (P02 4.0e−4 u, 1.6e−3 Delta, 3.1e−1 KΓ) |
| v008-s01-x051, k = 4 gap | +3.8e−7 / +8.0e−6 / −2.7e−4 (KΓ ratio 14.6, inconclusive) |
| Label error where measured (max extrapolated gap), near-money / all | u 5.7e−9 / 4.3e−8; Delta 8.1e−7 / 2.8e−6; KΓ 2.4e−4 / 6.0e−4 (conservative bounds 1.2e−7 / 4.1e−7; 7.4e−6 / 2.9e−5; 2.5e−3 / 5.3e−3) |
| Verdict rule limit | cannot see a label error below about \|d_last\| (median detection threshold Delta 4.2e−5, max 1.7e−4) |
| Parameter group τ ≤ 0.05 and \|x\| ≤ 0.2 | 35 points, worst finest gap Delta 5.5e−5, KΓ 4.5e−3 (dense_strike v135, τ = 0.0069) |
| Fig. 3 Gamma step (cols 1, 2, 3) | 2, 2, 1 (fitted from {1, 2, 2.5}) |
| Fig. 3 fits (ν, τ, K) | col 1 (0.0422, 0.4845, 0.9996); col 2 (0.0408, 0.4869, 1.0002); col 3 (0.0538, 0.4481, 1.0009); all shared (0.0421, 0.4864, 1.0005), mean-sq 0.03 / 0.015 / 0.042 / 0.069 (INFERRED) |
| A7 fallback residual | 96 / 171 / 152 (cols 1–3), Delta only 33 / 54 / 36 |

## 5. What was ruled out, and by what evidence

See findings §4. The first version's "column 3 fits no Heston state" is retracted (wrong Gamma step).

## 6. Caveats

None blocking. The 41 inconclusive outputs are all inside the P02 budgets. The 88 audit points were not run to k = 4. Fig. 3 calibration of columns 2 and 3 is fitted, not printed. No evidence for 1.2 ≤ |x| ≤ 2, high ν, √(ντ) < 0.0133 or τ < 0.0023 (findings §2). "Would-be status" ignores the audit's cheap checks and bulk-observed term (v146-s13-x060 was a cheap-check failure). Worst finest gap 4.5e−3 and P02-style worst 5.9e−3 are different metrics. A quintic spline cuts the confirm-short KΓ gap by about 40 % (7.4e−4 to 4.5e−4), so part of that "PDE error" is interpolation.

## 7. Observations

- The A02 audit solver (`deep_svm.adi`) is unchanged. Floors are a PDE-confirmation policy and a Kieran decision.
- `docs/PROJECT_STATE.md` Open list updated.

## 8. Questions raised

NONE.

## 8b. Review round (Opus 5.5 review: REQUEST-CHANGES, fixed)

- **Blocking: Figure 3 column 3.** I had assumed Gamma step 2 in all columns, which gave K = 0.839 and "column 3 fits no Heston state". The Gamma step is now fitted per column from {1, 2, 2.5}: columns 1 and 2 choose 2, column 3 chooses 1 (mean-sq 0.042). Column 3 is reported as an INFERRED state with a ν–τ degeneracy, and the claim that no shared three-column state exists is retracted in the findings, this file, the script docstring and `PROJECT_STATE.md`; a shared state fits all three at 0.069. The reviewer's price + Delta-only column 3 fit (ν 0.064, τ 0.416, K 1.0006, 0.017) reproduces.
- **Important.** The Q-A02 wording now states the coverage caveats and that any floor is a PDE-confirmation policy; the headline is the per-point label-error estimate and the detection limit; `LABEL_SUSPECT` tightened to |extrapolated gap| > max(|d_last|/3, floor) and re-derived from the raw results (counts unchanged: 256 / 41 / 0); a parameter-based τ ≤ 0.05 group is reported. Note on the label bound: I report the maximum extrapolated gap (the figures 4.3e−8, 8.1e−7 / 2.8e−6 and 6.0e−4 requested) and, separately, a conservative bound adding the change between the last two extrapolations, because |d_last|/3 is the finest level's own error and not the extrapolation's.
- **Nits.** Tautological checks dropped; price(+2) discussion corrected; the fallback is excluded by Delta alone; would-be status caveat, metric distinction, quintic spline note, budget overrun, and a fully regenerable evidence file (written entirely by `summarize`) are in.

## 9. Commits

See `git log epic/phase-b..HEAD`.

## 10. Files changed

`scripts/probe_stress_pde.py`, `scripts/probe_fig3_fit.py`, `docs/findings/historical_and_stress_2026-12-20.md`, `docs/campaigns/2026-12-phase-b/results/B02_{result.md,evidence.json}`, `docs/PROJECT_STATE.md`.
