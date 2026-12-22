STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: Seed 17 is typical, R stays faithful with listed exceptions on 3 seeds, v1.1 fails; B misses C5 at 29 and 43.

# B14 — score seeds 29 and 43

| | |
| --- | --- |
| **Branch** | `phase-b/B14-seeds` (from `epic/phase-b` at `5409e97`) |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-21 |
| **Wall clock** | under 1 hour (budget: 3 hours, Mac CPU, no training) |
| **Commits** | 1 |

## 1. What was done

The four `v0.3.0rc4` runs `baseline_{r,b}_s{29,43}` were scored with the B05 template and B11's criteria. The write-up is
[seeds_2026-12.md](../../../findings/seeds_2026-12.md), the numbers `B14_evidence.json` (60 kB). `probe_production_eval.py`
gained `--seed` and `--only` (without them it does what it did for B05; the full-length B05 outputs are not on this
machine, so that was not re-run). `probe_seed_summary.py` is new: it puts the three seeds side by side and applies the
rules. The seed statements in `v1_fidelity`, `ROADMAP`, `PROJECT_STATE`, `README`, the changelog draft and the PR draft
are updated. `baseline_b_bs` was not scored (out of scope).

## 2. Deliverables and questions

- [x] `docs/findings/seeds_2026-12.md` with per-seed tables
- [x] `B14_result.md`, `B14_evidence.json` (59,885 bytes; limit 100 kB)
- [x] Seed statements updated in `v1_fidelity`, `ROADMAP.md`, `PROJECT_STATE.md`, `README.md` (also `CHANGELOG.md`,
  `PR_v1.0.0.md`)
- [x] Reuses `probe_production_eval.py` and `probe_v1_fidelity.py` (the latter unchanged)
- [x] Gate green (below)

| Rule (fixed before scoring) | Verdict |
| --- | --- |
| Typical: R seeds 29, 43 within 10% of seed 17 on six errors; x = 0 time value below 20% of the label | **pass, pass** (largest 0.49%; 8.76%, 8.76%) |
| Fidelity: each R seed passes criteria 1, 2, 4, 5 | **keeps, keeps** (R 29 passes C5 at 2.92, limit 3) |
| v1.1: B at-the-money price MAE at least 10% below R's at all three seeds | **fail** (B/R 0.998, 0.999, 1.001) |

Column 1's Gamma trough: −2.25, −2.04, −2.02 (R, seeds 17, 29, 43). The original's −1.28 is outside the seed spread.

## 3. The gate

The task ran the static steps and tests of `scripts/check.py` through an uncommitted wrapper that splits the test files
into parallel groups. At review, `scripts/check.py` itself was run in a fresh clone of the task's tip (`ad58e7d`): lockfile,
ruff lint, ruff format, pyrefly and pytest all PASS (307 passed, 3 deselected). The wrapper's output:

```text
static:  INFO 0 errors (39 warnings, 377 suppressed)
45 passed, 1 deselected in 17.71s
35 passed, 1 deselected in 22.24s
72 passed, 1 deselected in 38.24s
155 passed, 1 warning in 38.16s
TOTAL passed: 307
ALL GATES PASSED
```

Also: `uv sync --locked --no-dev`, every module under `src/deep_svm` imported, `uv run --no-dev python run.py --help`:
all succeeded.

## 4. Measurements

In the findings file. Session facts supplied by the orchestrator, not measured here: five runs, 44.1 (b_bs), 37.5
(r_s29), 36.9 (b_s29), 36.9 (r_s43) and 37.0 (b_s43) minutes; balance 584.68 before and 553.52 units after.

Final whole-pool loss: R 1.618e-5, 2.150e-5, 1.713e-5; B 1.916e-5, 2.429e-5, 2.618e-5 (seeds 17, 29, 43).

## 5. What was ruled out, and by what evidence

- **A wrong or repeated checkpoint behind the near-identical scores:** each `summary.json` records its seed, and the
  runs differ in losses, negative-Gamma counts, A1 slopes and strike KΓ.
- **A pipeline difference from seed 17:** criteria for seed 17, recomputed in the same pass, match B11's; recomputed
  rows equal the new scorecards to 8.9e-16; regeneration (re-run and clean clone) is exact on this machine.

## Observations

- The headline price-error claim moves from "within 12%" to "within 13%": the worst plausible state is 1.122 at seed 29.
- Criterion 5 is the only criterion near its limit, and it depends on the loss reading (as recorded at seed 17).
- Figure 4, the far-wing error, the discriminating-power table and the verdict table were not repeated on new seeds.
- `seed17_production_2026-12-21.md` is left as the seed-17 record; some of its single-seed remarks do not repeat (listed
  in the seeds findings).
- The Phase B README task table is left to the orchestrator.

## Review

Independent review (Opus, 2026-12-21): approve with fixes. With separate code it reproduced all six runs' errors to the
printed digits, criteria 2 to 4 for the R seeds, and the final losses to about 1e-14 relative. It confirmed that the runs
are distinct seeds of the same code. Its text fixes were applied at integration.
