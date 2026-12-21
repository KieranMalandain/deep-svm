STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: Fixed the P0 GPU-row TypeError and the inherited MPLBACKEND import failure; both have tests that fail on old code.

# B07 — Fix the two bugs the first CUDA session found

| | |
| --- | --- |
| **Branch** | `phase-b/B07-cuda-fixes` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-21 |
| **Wall clock** | well under budget (1.5 h) |
| **Commits** | 1 |

## 1. What was done

`preflight.py`: the P0 "GPU" row passes the properties as `gpu=props` instead of `**props`
(which collided with `name`). `plotting.py`: matplotlib is imported lazily inside
`smoke_figure`, after dropping an unusable `module://` `MPLBACKEND`. No numerics touched.

## 2. Definition of Done

- [x] Both fixes are in, with tests that fail on the old code (verified by stashing `src/`).
- [x] `run.py preflight --device cpu` ends in MAC-DRY-RUN (run on the committed tree, see §4).
- [x] Existing tests pass untouched; A04/A06 fingerprint tests pass.
- [x] `scripts/check.py` green (below).

## 3. The gate

```text
PASS  lockfile        0.0s
PASS  ruff lint       0.5s
PASS  ruff format     0.1s
PASS  pyrefly         1.5s
PASS  pytest        144.1s   (278 passed, 3 deselected)
All gates passed.
```

## 4. Measurements

- `test_p0_gpu_row_survives_gpu_properties_that_carry_a_name_key` (tests/test_preflight.py)
  fails on old code with the TypeError, passes now.
- `test_cli_does_not_depend_on_the_inherited_matplotlib_backend` (tests/test_package.py) fails on
  old code (`run.py --help` exits 1 with the matplotlib backend ValueError), passes now.
- With `MPLBACKEND=module://matplotlib_inline.backend_inline`: `run.py --help`, `train --help`,
  `eval --help`, `preflight --help` work; `preflight --device cpu` ran.

## 5. What was ruled out

Audit of every `**x` spread: only `Board.add` (preflight.py:505, fixed) was a call that could
collide with a positional name. `Check(...)` is built in one place with explicit arguments
(`**data` is not spread into it). Remaining spreads are dict literals, where a duplicate key
would overwrite silently rather than raise, and their key sets are disjoint: preflight.py:367
(`rar` keys `best`/`slots` vs `best_sha256`/`slots_sha256`), scorecard.py:161/172, loop.py:603
(`batch_sum_*`), pipeline.py:124 (`out`/`final_checkpoint` vs summary keys). labels.py:344 is
polars `with_columns(**extras)` with column names. No other collisions.

## 6. Caveats

None. The CUDA branch is covered by a monkeypatched test, not by real hardware.

## 7. Observations

JSON shape change: the GPU row's `data` is now `{"gpu": {...}}` rather than flat keys. CHANGELOG
"Unreleased" has a bullet per fix; version bump and tag left to the orchestrator.

## 8. Questions raised

NONE

## 9. Commits / 10. Files changed

See `git log` and `git diff --stat epic/phase-b...HEAD` on the branch.
