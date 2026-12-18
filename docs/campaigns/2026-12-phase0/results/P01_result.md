STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: Nine discovery cases replayed exactly. Independent numerical checks remain pending.

# P01 · First numerical sample

Codex · 18 December 2026 · `phase0/P01-reference-sample` from f6a9147.
About six minutes to handoff (budget 90 minutes). [PR 2](https://github.com/KieranMalandain/deep-svm/pull/2)
targets `epic/phase0`.

## 1. What was done

A standalone half-shift Fourier inversion generated nine physical queries,
three output quantities and the first refinement observations. The executable
checks physical IDs, provenance, statuses, limits and scaling. The current
fixture records unrounded binary64 values in round-trippable JSON.

## 2. Definition of Done

- [x] Replay produces a small JSON fixture with exact counts, types, units, unique keys and failure reasons.
- [x] Reconcile spec §4 with the sample and document all absent fields and provisional outputs.
- [x] Record limits, scaling and first refinement evidence. No certified labels.
- [x] Update project state and result, paste the passing gate and link CI.

## 3. Gate

`uv run python scripts/check.py` in an isolated uv project environment.
31 passed in 0.18s. Pyrefly reported zero errors and four warnings, including
one new missing-stub warning for the direct PyYAML dependency.

```text
===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.0s
PASS  ruff format     0.0s
PASS  pyrefly         0.2s
PASS  pytest          0.5s
===============================
```

All three checks passed on [GitHub Actions at bfcee4f](https://github.com/KieranMalandain/deep-svm/actions/runs/50393545719).
The general gate does not run this standalone discovery script. Its checks
were exercised separately.

## 4. Measurements

`uv run --locked python scripts/probe_reference.py --replay` at dd8923d,
0.187 s including startup. Also replayed from a clean clone with
`uv sync --locked --no-dev` and `uv run --locked --no-dev python scripts/probe_reference.py --replay`.
All 11 package modules imported there. The final three columns are u, Delta and KΓ.

```text
Byte-identical replay
P01 discovery only. 9 unique points, 7 positive-time, 2 expiry, 0 accepted labels.
atm 0.044972940288360186 0.578470172620076 3.7721687014825998
otm 5.497831037426515e-05 0.003256785778867455 0.1720703210389538
itm 0.29229723563409815 0.9881747291932599 0.17225079244423647
scaled 0.29229723563409815 0.9881747291932599 0.17225079244423647
expiry-atm 0.0 None None
expiry-itm 0.2840254166877415 1.0 0.0
deterministic 0.04518726852351196 0.5493827094885917 3.804004221994208
near-limit 0.0451872715273236 0.5493841500990653 3.804001949303667
feller-fail 0.04863596056198938 0.6458443655560051 3.618527725634414
```

[Spec §4](../../../SPEC.md#4-canonical-schema) verified both nine-key counts.
Its status check returned

```text
u {'unresolved': 9}
delta {'unresolved': 8, 'undefined': 1}
k_gamma {'unresolved': 8, 'undefined': 1}
```

## 5. What was ruled out

The [findings](../../../findings/reference_2026-12-18.md) show a 2.016e−11
price change alongside 1.602e−6 in KΓ for the same cutoff change. Price
stability alone cannot establish Greek precision. The expiry kink has no
classical derivatives. The Feller failure still returned finite estimates.

## 6. Caveats

All floors are null. One engine cannot certify agreement. No failed query was
observed, so failed-row retention remains untested. Preserve the original
P01 config and lock identity or replay dd8923d if later probes change either.
Use a separate approved config for subsequent checks where feasible.

## 7. Observations

In the disposable clone, expanded YAML with reordered keys replayed identically.
Duplicate configuration IDs, stale suite or engine hashes, changed x, false
accepted status, non-null floor, infinite refinement, duplicate row ID and
a changed Delta all failed the corresponding check. These are manual negative
controls, outside the pytest suite.

## 8. Questions raised

None. Existing Q-02 remains open for Greek precision.

## 9. Commits

- dd8923d retained the estimates and their provisional status.
- bfcee4f documented the distinction between replay and independent validation.
- This result records the evidence for handoff.

## 10. Files changed

New files are the probe, YAML settings, JSON fixture, dated numerical findings
and this result. Modified files are docs/SPEC.md and docs/PROJECT_STATE.md.
Everything else is unchanged, including the demo schema and package version.
