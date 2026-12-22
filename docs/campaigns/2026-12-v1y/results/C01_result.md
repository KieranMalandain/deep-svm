STATUS: GREEN
PROCEED: YES-WITH-CAVEATS
BLOCKED-ON: NONE
SUMMARY: V2-B passes the seed-17 screen at final only; KΓ margin 2.5%, fails at every earlier checkpoint.

<!--
The four lines above are MACHINE-READ by the next agent. Keep them as the first
four lines of the file, one per line, in this order, with these exact key names.
Everything below is for humans.
-->

# C01 — Score the full-length V2-B run

| | |
| --- | --- |
| **Branch** | `v1y/C01-score-v2b` |
| **Agent / date** | Claude (execution agent), 2026-12-22 |
| **Wall clock** | about 30 min (budget: 2 h) |
| **Commits** | listed below |

---

## 1. What was done

Added `scripts/probe_v2b_production.py` (stages `evals`, `rows`, `summarize`, `verify`) and scored `baseline_b_bs`
against both untrained bases, run B seed 17 and the 500-iteration pilot. After review, a `path` stage scores all 21
saved checkpoints. It is a new script because the two existing
probes are hard-wired to their arms and scripts are not imported. Wrote the
[findings](../../../findings/v2b_production_2026-12.md), the evidence file and the V2-B statements in `ROADMAP.md`,
`PROJECT_STATE.md` and `README.md`. The runs and labels were only read. `sealed_inputs` was not opened.

## 2. Definition of Done

The task file has rules and deliverables, not a checklist.

- [x] Rule 1: headline price / Delta / KΓ MAE 6.70e-4 / 3.63e-3 / 0.0582 against 3.25e-3 / 1.01e-2 / 0.0597. **Pass.**
- [x] Rule 2: time-value ratio 0.998 (0.8 to 1.2) and ATM price MAE 5.26e-4 against 1.42e-2. **Pass.**
- [x] Verdict: **V2-B passes the seed-17 screen; seeds 29 and 43 decide.** Rule 1 passes only at `final`: it fails
      on KΓ at all 20 saved checkpoints before it.
- [x] Integrated-variance base on all five columns: wins four, loses KΓ (0.0582 against 0.0331).
- [x] Paired with run B; `adam_end` against `final`; pilot against full run.
- [x] Bounds, negative Gamma, deep wings, low variance, loss.
- [x] Where the correction helps and hurts in x, ν and τ.
- [x] Findings, this file, `C01_evidence.json` (44 KB), `ROADMAP.md`, `PROJECT_STATE.md`, `README.md`.
- [x] `scripts/check.py` green.

## 3. The gate

```text
PASS  lockfile        0.0s
PASS  ruff lint       0.0s
PASS  ruff format     0.0s
PASS  pyrefly         0.8s
PASS  pytest         87.8s

All gates passed.
```

`307 passed, 3 deselected`. Run after removing the temporary `data/` symlinks (see section 7).

## 4. Measurements

```text
u: headline trained 6.69626e-04 base 3.24655e-03
ATM price trained 5.26354e-04 base 1.42340e-02
time value ratio at x = 0: 0.99802 on 3891 rows
delta: headline trained 3.63115e-03 base 1.01192e-02
k_gamma: headline trained 5.82107e-02 base 5.96740e-02
max relative gap to the evidence file (5 digits): 1.7e-05
```

That is the output of `verify`, the second route. All other tables are in the findings.

## 5. What was ruled out, and by what evidence

- **"Training makes V2-B worse than its base off the money"** (pilot): for price and Delta, a result of stopping at 500
  L-BFGS iterations. Not for KΓ, which was still worse than the base at 4750.
- **The pilot-against-full gain being a CUDA/CPU difference:** Adam-end errors agree to five digits; L-BFGS losses at
  iteration 500 differ by under 2%. KΓ at iteration 500 does differ (0.303 CPU, 0.455 CUDA).
- **A scoring artefact:** an independent forward pass and analytic base Greeks reproduce the verdict numbers.

## 6. Caveats

- **Rule 1 holds only at the last checkpoint.** KΓ is 0.090 at 3250, 0.160 at 4250, 0.074 at 4750 and 0.058 at
  `final`, against 0.060. The table is in the findings. The rule names `final`, so the verdict stands.
- **One seed, 2.5% KΓ margin.** Another seed could reverse rule 1. Resolved by seeds 29 and 43.
- **Two readings of "off the money".** The task file and B10 both name headline averages, used for the verdict. Under
  the other reading (rows with |x| > 0.05) KΓ is 0.0587 against 0.0548 and rule 1 **fails**.
- **Seeds 29 and 43 have no configs.** `config/` has no `baseline_b_bs_s29` or `_s43`; configs were out of scope.

## 7. Observations

- `tests/test_config.py::test_shipped_config_and_unknown_target` fails when `data/p03_frozen` in a worktree is a
  symlink to the main checkout, because the config resolves it. Scoring from a worktree needs that symlink, so remove
  it before the gate. To reproduce the scores, `data/a02_labels` and `data/p03_frozen` must both be reachable.
- The next pass bar for v1.4 against its parent (25% lower headline price, Delta, KΓ) would now be about 5.0e-4,
  2.7e-3 and 0.044, if the V2-B seeds agree with seed 17.

## 8. Questions raised

NONE.

## 9. Commits

```text
d1baa79  Score full-length V2-B by the rules fixed in c232688
5aa3486  Record that V2-B passes at seed 17, with what limits the pass
(then the commit adding this file, and the review fixes)
```

## 10. Files changed

```text
 README.md
 docs/PROJECT_STATE.md
 docs/ROADMAP.md
 docs/campaigns/2026-12-v1y/results/C01_evidence.json
 docs/campaigns/2026-12-v1y/results/C01_result.md
 docs/findings/v2b_production_2026-12.md
 scripts/probe_v2b_production.py
```
