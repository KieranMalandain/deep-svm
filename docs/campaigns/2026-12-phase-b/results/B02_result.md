STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: Stretched PDE converges to Fourier labels at 99 stress points (PDE error); Fig. 3 cols 1-2 fit tau~0.48, K=1.

# B02 — Stress PDE refinement and Figure 3 digitization

| | |
| --- | --- |
| **Branch** | `phase-b/B02-stress-and-fig3` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-20 |
| **Wall clock** | about 3 h 40 min including the 46 min PDE run (budget: 3 hours) |
| **Commits** | 1, listed below |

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
| Fig. 3 columns 1–2 shared fit | ν 0.0424, τ 0.4822, K 0.9998, mean-sq residual 0.027 (INFERRED) |
| Fig. 3 column 3 | no Heston state fits, residual 146 even with ν below Table I |
| A7 fallback residual | 96 / 171 / 184 (cols 1–3) |

## 5. What was ruled out, and by what evidence

See findings §4: label error in the stress regimes, ν/time/domain limiting the audit, uniform clustering sufficing, the fallback τ = 0.25 reproducing Figure 3, column 3 fitting with ν outside Table I.

## 6. Caveats

None blocking. The 41 inconclusive outputs are all inside the P02 budgets. The 88 audit points were not run to k = 4. Fig. 3 calibration of columns 2 and 3 rests on autoscale step rules checked by anchors, not printed labels. "Would-be status" and the lower floors in findings §2 are illustrations, proposed not applied.

## 7. Observations

- The proposed floors depend on adopting the stretched grid as the PDE reference; the A02 audit solver (`deep_svm.adi`) is unchanged.
- Column 3 of Figure 3 may have a mislabelled or differently normalized parameter set; untested.
- `docs/PROJECT_STATE.md` Open list updated.

## 8. Questions raised

NONE.

## 9. Commits

See `git log epic/phase-b..HEAD`.

## 10. Files changed

`scripts/probe_stress_pde.py`, `scripts/probe_fig3_fit.py`, `docs/findings/historical_and_stress_2026-12-20.md`, `docs/campaigns/2026-12-phase-b/results/B02_{result.md,evidence.json}`, `docs/PROJECT_STATE.md`.
