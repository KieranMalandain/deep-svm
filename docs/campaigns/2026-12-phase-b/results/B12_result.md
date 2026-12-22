STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: Supported: four average errors are consistent with payoff + c_b; other smooth ramps also pass price and Delta.

<!--
The four lines above are MACHINE-READ by the next agent. Keep them as the first
four lines of the file, one per line, in this order, with these exact key names.
Everything below is for humans.
-->

# B12 — Does the c_b trap predict an independent group's DeepSVM errors?

| | |
| --- | --- |
| **Branch** | `phase-b/B12-external-trap-check` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-21 |
| **Wall clock** | under 1 hour (budget: 2 hours); the full run is 5 minutes on 3 processes |
| **Commits** | see section 9. **Opus review required before merge** |

## 1. What was done

`scripts/probe_external_trap.py` scores payoff + c_b and the bare payoff on the external domain against
`reference.fourier`. Findings: [external_trap_check_2026-12-21.md](../../../findings/external_trap_check_2026-12-21.md).
Evidence: `B12_evidence.json` (19 KB). One `PROJECT_STATE.md` line. After review, dated qualifiers in three earlier documents. No `src/`, config, lock, label or tag change;
`sealed_inputs` was not opened; nothing was trained or loaded.

## 2. Deliverables

- [x] Probe script, findings, result, evidence (at most 100 KB), one `PROJECT_STATE.md` line.
- [x] `scripts/check.py` green (section 3).
- [x] Paper cited; neither its PDF nor its text is committed.
- [x] Domain, metric and criteria unchanged; they are constants in the script.

## 3. The gate

```text
===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.1s
PASS  ruff format     0.0s
PASS  pyrefly         0.6s
PASS  pytest         97.4s
===============================

All gates passed.
```

## 4. Measurements

Five panels of 10,000 points. Verdict: **Supported** (price and Delta both within 10%).

| quantity | Table 18 | trap | ratio | bare payoff | ratio | trap panel std |
|---|---|---|---|---|---|---|
| price | 0.1258 | 0.1244 | 0.989 | 0.2182 | 1.735 | 0.0012 |
| Delta | 0.2073 | 0.2054 | 0.991 | 0.2319 | 1.119 | 0.0009 |
| K*Gamma | 0.376 | 0.388 | 1.032 | 0.449 | 1.194 | 0.0033 |
| u_nu | 0.0567 | 0.0580 | 1.024 | 0.0476 | 0.839 | 0.0006 |

Reproduction: recomputing 500 rows of panel 0 gives identical values, and `summarize` run again gives a
byte-identical evidence file.

## 5. What was ruled out, and by what evidence

- **"Nothing learned" as the explanation:** the bare payoff fails all four comparisons (price 1.73 times Table 18).
- **A wrong c_b:** its PDE residual matches r 1{x > 0} to 2.8e-7 at 12 points, and a second quadrature agrees to 4.0e-10.
- **Reference error:** at most 1.8e-13 against a much finer rule on this domain; 9.8e-11 against QuantLib.
- **B05's s = tau t^2 rule for all four quantities:** not used, because the K*Gamma integrand peaks at s ~ x^2/(3 nu),
  unresolved at small nonzero |x|. It is kept as the independent price check.

## 6. Caveats

- **Headline:** the four average errors are within about 3% of those of payoff + c_b, which is consistent with that
  network having learned a smooth correction that omits most of the strike time value, but does not show that it learned c_b
  itself or that the missing source is the cause.
- c_b is not a unique near-zero-loss solution, and it is only C1 at the strike.
- Price and Delta identify a class of smooth ramps; several other wrong functions pass (post hoc table in the findings).
- The four gaps taken together (chi-square 20.0 on 4 degrees of freedom; 10.0 on 2 for price and u_nu) suggest a small
  real departure from c_b.
- Their boundary condition is unspecified; the trap is not exactly zero loss under either form tried.

## 7. Observations

At the money (|x| <= 0.05) the trap's price and Delta MAE are 0.338 and 0.496. A visual or tabulated at-the-money
figure for their DeepSVM, if one exists, would be a sharper test than the global averages.

## 8. Questions raised

NONE.

## 9. Commits

The branch is one commit on `epic/phase-b` at `ac65280`; its SHA is the branch tip.

## 10. Files changed

```text
docs/PROJECT_STATE.md
docs/campaigns/2026-12-phase-b/results/B12_evidence.json
docs/campaigns/2026-12-phase-b/results/B12_result.md
docs/findings/external_trap_check_2026-12-21.md
scripts/probe_external_trap.py
```

## Review

Opus review: **APPROVE-WITH-FIXES**; the MAEs, the c_b derivation and pointwise values were reproduced by the reviewer and
"Supported" stands. Verdict and criteria are unchanged; `comparison` and `slices` in the evidence are identical to before.

| item | resolution |
| --- | --- |
| 1 uniqueness | Corrected in the script docstring, findings and caveats. The reviewer's nu-edge examples are cited as theirs. |
| 2 discriminating power | Post hoc table computed by the script and stored as `post_hoc_alternatives`. |
| 3 boundary condition | Stated as unspecified in E.6; both forms reported (`checks.boundary`). |
| 4 joint gaps | `joint_gap` in the evidence; findings say a small real departure is suggested. |
| 5 wording | `PROJECT_STATE.md` line and SUMMARY narrowed. |
| 6 earlier documents | Dated qualifiers in B03 findings section 8, B05 findings (two places) and `B05_result.md`. |

Where this differs from the review: (a) the constant-nu Black-Scholes ramp depends on nu, so its u_nu error is 1.96
times Table 18 (the reviewer's script set that derivative to zero); (b) the N(x/w) ramp with w = 0.1 fails on Delta, so
not every width passes; (c) c_b and the ramps are not without strike time value: c_b holds about 22% of it at
|x| <= 0.05.
