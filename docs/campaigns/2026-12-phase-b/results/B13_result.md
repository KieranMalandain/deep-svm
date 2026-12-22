STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: Roadmap and checked related work; an untrained integrated-variance base beats all models scored so far.

<!--
The four lines above are MACHINE-READ by the next agent. Keep them as the first
four lines of the file, one per line, in this order, with these exact key names.
Everything below is for humans.
-->

# B13 — Related work, and the roadmap from v1.0.0 to v2.0.0

| | |
| --- | --- |
| **Branch** | `phase-b/B13-roadmap` |
| **Agent / date** | Claude Opus 5.6, 2026-12-21 |
| **Wall clock** | not timed; within the 4 h budget |
| **Commits** | see section 9. **Independent review required before merge** |

## 1. What was done

Wrote `docs/ROADMAP.md` and `docs/findings/related_work_2026-12.md`. Added `scripts/probe_untrained_base.py`, which
checks the integrated-variance base and scores untrained bases (about 1 min on 3 threads). Updated the
live docs and raised Q-B04. No training, no `src/`, config, label or lock change. `sealed_inputs` was
neither copied nor opened: the worktree received only the validation label chunks and their manifest.

## 2. Deliverables

- [x] **Related work.** Citations re-opened; status stated; unverified items dropped and listed.
- [x] **Roadmap.** v1.0.0, ladder with criteria and cost, v2.0.0 bar and candidates, usefulness, decisions,
  mapping of every plan item. B11, B12, V2-B and seeds 29/43 are stated as pending.
- [x] **Leading idea checked.** Residual, near-expiry behaviour, bare scores beside the bare √ν base.
- [x] **Audit.** Section 5. The plan got only a dated pointer.

## 3. The gate

```text
307 passed, 3 deselected, 1 warning in 88.08s (0:01:28)

===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.0s
PASS  ruff format     0.0s
PASS  pyrefly         0.7s
PASS  pytest         89.1s
===============================

All gates passed.
```

## 4. Measurements

**Checks.** Residual minus the two predicted terms: at most 1.4e-15 at 20,000 points. The base equals
`reference.deterministic` to 3.1e-15. The bare √ν and payoff rows reproduce B05M's bare-base numbers.

**Untrained bases, headline grid, MAE.** Column 5 is the first-order term added to the price; column 6 puts it in the variance.

| Output, slice | payoff | √ν | integrated variance | + first order | first order in variance |
|---|---|---|---|---|---|
| price, headline | 2.04e-2 | 3.25e-3 | 1.11e-3 | 3.32e-4 | 2.01e-3 |
| price, \|x\| ≤ 0.05 | 1.03e-1 | 1.42e-2 | 1.86e-3 | 1.23e-3 | 1.24e-3 |
| price, wings | 1.79e-2 | 2.91e-3 | 1.09e-3 | 3.04e-4 | 2.03e-3 |
| price, ν ≤ 0.04 | 1.40e-2 | 2.55e-3 | 6.06e-4 | 2.50e-4 | 1.38e-2 |
| price, ν ≥ 0.30 | 2.56e-2 | 5.72e-3 | 1.44e-3 | 3.64e-4 | 5.29e-4 |
| price, τ ≤ 0.05 | 1.16e-3 | 2.34e-5 | 1.83e-5 | 1.81e-6 | 2.88e-3 |
| Delta, headline | 5.16e-2 | 1.01e-2 | 4.62e-3 | 1.60e-3 | 1.59e-3 |
| Delta, \|x\| ≤ 0.05 | 0.325 | 2.24e-2 | 2.35e-2 | 1.16e-3 | 1.10e-3 |
| KΓ, headline | 0.275 | 5.97e-2 | 3.31e-2 | 1.50e-2 | 8.47e-3 |
| KΓ, \|x\| ≤ 0.05 | 1.67 | 0.218 | 6.42e-2 | 3.24e-2 | 3.14e-2 |
| time value at x = 0 (label 0.1198) | 0 | 0.1280 | 0.1216 | 0.1211 | 0.1211 |
| below discounted bound by > 1e-3, rows | 195,430 | 0 | 0 | 4,379 | 0 |
| KΓ < −1e-9, rows | 0 | 0 | 0 | 77,544 | 367 |

The last column has price errors above 0.05 on 1,911 rows (x ≥ 0.72, median ν 0.034), where the unbounded
exponent inflates the variance. On the other rows its price MAE is 6.8e-4 (`blow_up_error_gt_0p05` in the evidence).

**Wider domain of arXiv:2610.19254** (our own two panels of 10,000 points; that paper's panel is unpublished):

| | price | Delta | KΓ |
|---|---|---|---|
| √ν base | 4.62e-2, 4.65e-2 | 4.79e-2, 5.05e-2 | 0.124, 0.127 |
| integrated-variance base | 6.24e-3, 6.25e-3 | 1.08e-2, 1.13e-2 | 0.049, 0.050 |
| their best trained model, reported | 7.46e-3 | 1.80e-2 | 0.143 |

## 5. Statements the evidence has overtaken

**Research plan (left as written; the pointer sends readers to the roadmap)**

| Where | Statement | Now |
|---|---|---|
| Decision, §2, §3 | Smooth base is "v2"; B is the only v1.1 | Kieran's scheme; Q-B04 item 1 |
| Status | No training results are claimed | Seed 17 is trained and scored |
| §1, §3 Phase C | Compare each run with its parent | It must also beat its untrained base |
| Phase C, V2-B | √ν reference | Integrated variance is 2.9 times better on headline price |
| Phase C, V2-B | A signed correction, because prices lie on either side | True, but in the pilots it caused negative prices and wing noise |
| Phase C, V2-A | Select ε on validation | Pilot: 0.1 unsupported; the ε = 0.3 base is far worse than either Black–Scholes base |
| Phase D rule | Prioritize near-strike Delta and KΓ | Price is wrong there too; better Greeks need not improve hedging |
| §5 | 1–2 weeks for the baseline, 3–6 for v2 | A full run takes about 37 min |
| A1 | The kink explains poor Greeks | It also fixes the wrong price at the money |
| A9 | Extended L-BFGS is priority A | Ten times more iterations moved no average by more than 6% |
| A9 | A smooth reference is a "separate extension" | It is the main line |

**Fixed in live docs.** `PROJECT_STATE.md`: next actions still listed B08, B09, B05 and B05M as future; B04M
pilots "in progress"; B05 "not merged"; the full Eq. 10 run "expected to" reproduce the shortfall; Q-B03
open. `QUESTIONS.md`: B05M "will evaluate"; the shortfall as a forecast; V2-B's bar as the strongest.
`README.md`: rc2 preflight as the latest news; v1.1/v2 table.

## 6. Caveats

- The untrained-base comparison uses the validation grid, one trained seed and truncated V2 pilots. The
  full-length V2-B result could narrow the gap.
- Accuracy targets and pass margins in the roadmap are proposals, not derived from an application.
- The survey's comparison of the arXiv source with the local report was not repeated.

## 7. Observations (not acted on)

- The Phase B `README.md` still says the B04M pilots are "still running", B12 is "Ready", and a run costs
  about 5.7 units. The orchestrator owns that file.
- `docs/SPEC.md` section 8 still uses the plan's order ("smooth positive-time bases" as step 3).
- `reference.deterministic` already implements the base, but `model.base` has no such option. v1.4 needs
  a small `src/` change, since the base depends on κ and θ. D1 needs a soft-terminal option, and its small cells
  need Levenberg–Marquardt.

## 8. Questions raised

`Q-B04`: seven roadmap decisions. Blocks work after Gate B only.

## 9. Review (2026-12-21)

Verdict: approve with fixes. Maths, scores and citations were reproduced independently.

- **Ladder:** separate parent and bare-base verdicts, the second controlling the stop; parent-seed costs; a
  rule for v1.6's weight; SOAP's place; margins marked as proposals.
- **D1:** no longer called an isolated ansatz test. B05M is cited as the tighter one. Now after v1.4, with fixed
  τ = 0 points and weight and an inconclusive band.
- **v2.0.0 bar:** adds the first-order formula, which is the stricter bar on all three headline metrics.
- **Variance head:** ease of fitting is a hypothesis. Slope 47.5 and the 35% of rows with time value below
  1e-7 (0.3456) are now in the probe.
- **Correction found while fixing:** the 1,911 rows do not all "collapse to spot", as first written. Their median
  gap to spot is 0.84. They are now defined by price error above 0.05.
- **c_b wording (added by the coordinator, from the B12 review):** c_b is a smooth, wrong, near-zero-loss solution,
  not the only one on our finite domain. That the trained models sit close to it rests on B05's measured distance.
- **Also:** timings removed, pilots captioned, prior art credited, Kumar and Feng re-opened and extended,
  runbook cost updated to B05's measurement.

## 10. Commits

See `git log epic/phase-b..phase-b/B13-roadmap`.
