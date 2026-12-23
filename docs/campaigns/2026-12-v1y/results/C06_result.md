STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: The training driver also runs on a G4; A100 training is unchanged; not yet run on a real G4.

# C06 — Run on Colab's G4 when no A100 is free

| | |
| --- | --- |
| **Branch** | `v1y/C06-g4` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-22 |

## 1. Deliverables

- [x] **1. `ALLOWED_GPUS`** in CELL 2 (`A100`, `H100`, `RTX PRO 6000`), checked by CELL 3 before any clone. L4, T4,
  Quadro RTX 6000 and RTX 6000 Ada are refused with what to pick. CELL 3 has the same default if CELL 2 lacks it.
- [x] **2. Estimate.** The float64 matmul rate before the first run (in the venv, its own process, non-fatal), and each
  run's projected hours once. The projection times the gap between the first two L-BFGS lines, so it appears at
  iteration 500, not 250. Units are printed only for the A100: no G4 unit rate has been measured here.
- [x] **3. Hardware recorded.** The session facts already held the GPU name; `DONE` and `STATUS.json` did not and now do.
- [x] **4. Mixed hardware.** `HARDWARE.json` is written to the run's Drive folder before training, so it survives a
  dead VM. A resume on another model is logged and `DONE` has `gpu_started`, `gpus`, `mixed_hardware`.
- [x] **5.** Tests, runbook §10, `CHANGELOG.md` "Unreleased".

Verify, manifest and unassign code is unchanged. No change to `src/`, configs, the version or the tag.

## 2. The gate

```text
PASS  lockfile        0.0s
PASS  ruff lint       0.1s
PASS  ruff format     0.0s
PASS  pyrefly         0.7s
PASS  pytest         86.3s
All gates passed.
```

359 passed, 3 deselected.

## 3. Not done

Nothing here has run on a G4 or contacted Colab. The GPU name string, the fp64 rate, the run time and the unit rate
are unverified. The timing snippet was run on the Mac CPU with the CUDA calls removed.
