STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: All ordinary checks and branch CI passed. Five stress quantities remain unresolved.

# P02 · Independent reference gate

| | |
| --- | --- |
| **Branch** | `phase0/P02-reference-checks` from 57bda77 |
| **Agent / date** | Sol, 18 December 2026 |
| **Budget** | Three hours |

## 1. What was done

Measured independent analytic price agreement, spot-bump Greeks and convergence
of a direct Heston PDE solver. Committed the case arrays, thresholds and stopping
criteria at `9ea6b86` before confirmation. Used P01's saved queries and results
as controls. See the [convergence findings](../../../findings/convergence_2026-12-18.md).

## 2. Definition of Done

- [x] Declare pilot and confirmation IDs, tolerances and stopping criteria before confirmation.
- [x] Run every check in 01_TARGET_STATE. Record all refinement levels, failed cases, floors and solver versions by quantity.
- [x] Demonstrate a deliberate unit or sign fault fails. Withhold YES on unresolved ordinary cases.
- [x] Update project state and result, paste the passing gate and link CI.

## 3. Gate

`uv run python scripts/check.py` with the external uv project environment
described in [SETUP](../../../SETUP.md). 31 pytest tests passed in 0.20s.
Pyrefly reported zero errors and eight warnings, including SciPy and PyYAML
missing stubs. The numerical probe runs separately from the repository gate.

```text
===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.1s
PASS  ruff format     0.0s
PASS  pyrefly         0.5s
PASS  pytest          0.7s
===============================
```

GitHub Actions passed `check`, `runtime-deps` and `secrets` at `9ec4b03`.
Phase 0 uses branch workflow dispatch for this checkpoint.
[Passing run](https://github.com/KieranMalandain/deep-svm/actions/runs/50397406513)
· [Branch runs](https://github.com/KieranMalandain/deep-svm/actions/workflows/ci.yml?query=branch%3Aphase0%2FP02-reference-checks).

## 4. Measurements

The clean clone at `ddce6ba` ran `uv sync --locked --no-dev` and
imported all 11 production modules. P01 replay was byte-identical.
P02 used `uv run --locked --no-dev python scripts/probe_convergence.py`
with `--stage pilot` and `--stage confirmation`. Python 3.11.15, NumPy
2.4.3, QuantLib 1.44.1, SciPy 1.17.1, binary64 on macOS arm64.
Pilot took 17.06 s and confirmation 25.30 s including controls.
Both archived experiments replayed byte-identically as canonical JSON. The first
confirmation at `9ea6b86` took 26.28 s. The locked rerun matched all
numerical evidence from that run exactly after updating engine fingerprints.
The original run digests and environments are included in both evidence files.

| Output | Ordinary accepted / attempted | Largest required discrepancy | At |
| --- | ---: | ---: | --- |
| u | 4 / 4 | 2.624e−5 | confirm-wing |
| Delta | 4 / 4 | 4.181e−4 | confirm-atm |
| KΓ | 4 / 4 | 1.707e−2 | confirm-atm |

The greatest ordinary analytic price discrepancy was 1.457e−16.
Final cutoff, node and order changes were below 1e−8 separately for each
ordinary point. The maximum reported u floor includes the deliberately
coarser PDE check. The unit fault produced a discrepancy of 1.754 and failed
the same predicate that accepted the correctly scaled contracts.

All four pilot IDs, all six confirmation IDs and all nine P01 control IDs
were reconciled. [Pilot arrays and levels](P02_pilot.json) and
[confirmation arrays, statuses and metrics](P02_confirmation.json) preserve
every result. The two expiry-strike Greeks were undefined. There were zero
failed engine rows in these runs.

## 5. What was ruled out

A converged Fourier price alone cannot qualify a Greek. Both stress cases
met the analytic price tolerance. PDE space refinement exceeded the bound
for both stress cases' Greeks and the non-Feller price. Shrinking the spot
bump also exceeded the frozen Delta-change budget at the short query.

## 6. Caveats

The short stress case passed for u only. The non-Feller stress case remains
unresolved for u, Delta and KΓ. None of these five unresolved quantities
has a floor or qualifies as a reference label. Use the schedules as starting
levels and re-establish per-point discrepancies for new queries. The
provisional minimum effects of 0.001 in u, 0.01 in Delta and 0.1 in KΓ were
chosen for discovery under Q-02. Smaller intended effects require smaller
measured floors. The discovery gate allows P03 to design and replay splits. Qualifying new
reference labels requires separate evidence.

## 7. Observations

Direct runtime imports required NumPy, QuantLib and SciPy in
`[project.dependencies]` per guide §3.2. This changed the P01 lock identity
and hence its engine hash. Exact structured comparison against the P01
fixture at 57bda77 found only these fingerprint changes. The P01 config,
suite, estimates, statuses, probe source and replay behavior all match.
The new YAML stays separate so the frozen P01 configuration remains usable.

## 8. Questions raised

None. Q-01 remains open for historical Figure 3 state. Q-02's provisional
budgets and measured floors are recorded above.

## 9. Commits

```text
9ea6b86  P02: freeze independent error budgets before confirmation
482c465  P02: lock the solver dependencies used at runtime
ddce6ba  P02: bind numerical evidence to the project lock
9ec4b03  P02: retain the converged and unresolved reference outcomes
```

## 10. Files changed

New files include the convergence probe, the frozen convergence settings,
the findings, two JSON evidence files and this result. Shared updates are
`docs/PROJECT_STATE.md`, `pyproject.toml`, `uv.lock` and the P01 fixture's
lock-derived engine fingerprints. There is no version bump or change to
production package code or schema.
