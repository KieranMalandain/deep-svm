STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: Colab drivers pinned to v1.4.0rc1 with three runs; preflight honours model.base; rehearsed on the Mac only.

# C04 — Prepare the next Colab session

| | |
| --- | --- |
| **Branch** | `v1y/C04-colab-v14` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-22 |
| **Wall clock** | under 1 h (budget: 2 h) |
| **Commits** | 3 |

## 1. What was done

CELL 2 of the training driver is set for the next session, both drivers pin `v1.4.0rc1`, the two V2-B seed configs
exist, and the preflight builds `cfg.model.network()` in all four places. CELL 3 (the sync, verify and unassign code)
is unchanged. **Kieran must tag `v1.4.0rc1` after the merge, before pasting.**

## 2. Deliverables

- [x] **1. Seed configs.** `config/baseline_b_bs_s29.yaml`, `_s43.yaml`; the test compares parsed dicts.
- [x] **2. CELL 2 and both `TAG`s.** Older runs are commented tag and `RUNS` pairs. The pinning test now checks the new
  tag, the three runs and each commented pair.
- [x] **3. Preflight base.** New test records the base of every network the preflight builds; it fails on the old code.
- [x] **4. Version `1.4.0rc1`** in `pyproject.toml`, `uv.lock` (that line only) and `CHANGELOG.md`.
- [x] **5. Runbook** §10.1: settings and estimated cost.
- [x] **6. Rehearsal.** Section 4.

## 3. The gate

```text
PASS  lockfile        0.0s
PASS  ruff lint       0.4s
PASS  ruff format     0.0s
PASS  pyrefly         0.6s
PASS  pytest         91.3s
All gates passed.
```

342 passed, 3 deselected (`live`, `needs_data`). Run on the code commits; only this file was added afterwards.

## 4. Measurements

**Eq. 10 and fingerprints.** Before and after the change, on the Mac CPU: the P3 seed-portability record (equal to the
committed reference), the smoke model and RAR fingerprints, the five P4 rows and the fingerprints of all 15 earlier
training and pilot configs. The only difference in the output is the two new configs' fingerprints.

**Rehearsal** (PILOT; not training evidence). CELL 2 and CELL 3 as committed, with the real `run.py train` subprocess,
on a local clone whose three configs were shrunk (width 32, CPU) with seed, base and warp kept. Fake GPU, local folder
as Drive. The process group was killed with SIGKILL during run 2, the VM's disk deleted, and the cell run again.

| Check | Result |
|---|---|
| State at the kill | run 1 `DONE`; run 2 had `ckpt_latest.pt` on Drive, no `DONE`; no unmount or unassign |
| Second session | run 1 skipped, run 2 resumed at Adam step 300, run 3 fresh, then one flush and one unassign |
| Run 2 final against an uninterrupted run | bit-identical |
| Manifest | 66 files, `all_verified` true; `fetch_colab_runs.sh` verified all 66 |

**Not covered:** CELL 1; Colab, Drive's mount and `unassign`; the real `setup` (tag lookup, clone, `uv sync`); a GPU;
full-size runs; the 30 s sync interval (1 s used). The committed test of the same sequence uses a fake trainer.

**Cost estimate.** Three runs at V2-B's measured 44 min: about 2 h 15 min and 21–22 units, plus set-up.

## 5. What was ruled out

Changing CELL 3: three runs, the kill and the resume work with it as it is.

## 6. Caveats

The `integrated_variance` base has never run on CUDA or at full length, so its time on the A100 is assumed from V2-B's.

## 7. Observations

- The driver also copies the trainer's `.run.lock` and `.train.pid` to Drive and restores them on resume. Harmless in
  the rehearsal.
- The driver header said about 5 GB of Drive per run; the fetched runs are 1.9 GB each, so the text now says 2 GB.

## 8. Questions raised

NONE

## 9. Commits

```text
d1536ee  Build the configured base in the preflight
6dddd41  Pin 1.4.0rc1 and set the drivers up for the next Colab session
(next)   Record C04's evidence
```

## 10. Files changed

```text
CHANGELOG.md, config/baseline_b_bs_s29.yaml, config/baseline_b_bs_s43.yaml, docs/BOUCHET_HPC.md, pyproject.toml,
scripts/colab_preflight_notebook.py, scripts/colab_train_notebook.py, src/deep_svm/preflight.py,
tests/test_colab_train_driver.py, tests/test_preflight.py, uv.lock, this file
```
