STATUS: GREEN
PROCEED: YES-WITH-CAVEATS
BLOCKED-ON: NONE
SUMMARY: Colab train driver (Drive mount, incremental sync, sha256 verify, auto-stop), seed configs, fetch script; tested off Colab.

# B09 — Unattended Colab training driver (Drive persistence, auto-stop) and seed configs

| | |
| --- | --- |
| **Branch** | `phase-b/B09-colab-train-driver` |
| **Agent / date** | Claude Sonnet 5.5, 2026-12-21 |
| **Wall clock** | about 1 h (budget: 3 h) |
| **Commits** | 1, listed below |

## 1. What was done

`scripts/colab_train_notebook.py` is a three-cell paste-in driver. The Drive mount is alone in cell 1, the settings are in
cell 2, and cell 3 trains, syncs the whole run directory to Drive, verifies, writes a manifest, unmounts and unassigns. The
logic is plain functions plus a `ColabHooks` class (GPU, network, `google.colab`), so the tests load cells 2-3 by path and
substitute fakes. Also: four seed configs, `scripts/fetch_colab_runs.sh`, the §10 workflow in `docs/BOUCHET_HPC.md`, a
CHANGELOG bullet, and the two B08 leftovers (`run.py` help says section 6; the preflight driver resolves its tag with
`git ls-remote`, default `v0.3.0rc3`, no hardcoded SHA).

## 2. Definition of Done

- [x] Every deliverable is in place; the tests prove resume, skip, `DONE`, manifest and auto-stop (section 4).
- [x] Seed-17 fingerprints unchanged (`9425c881`, `cf57ec5b`); the seed configs differ only in `seed` (parsed-dict test).
- [x] `scripts/check.py` green (section 3).

## 3. The gate

```text
===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.1s
PASS  ruff format     0.1s
PASS  pyrefly         0.7s
PASS  pytest        119.0s
===============================
```
304 passed, 3 deselected (26 new, in `tests/test_colab_train_driver.py`).

## 4. Measurements

**Cell layout.** `# ===== CELL 1` mount alone, then a writable check on `MyDrive`. `# ===== CELL 2` `TAG="v0.3.0rc3"`, `RUNS` (the two
seed-17 baselines), `DRIVE_DIR=/content/drive/MyDrive/deep-svm-runs/<TAG>/`, `CHUNK=65536`, `AUTO_STOP=True`, `KEEP="all"`.
`# ===== CELL 3` helpers, then `execute(...)` behind `if __name__ == "__main__"`.

**Ordering guarantee.** `hooks.unassign()` is called in exactly one place, `end_session`, after these gates in order: every
run and `_session` passed `sync_and_verify` (sha256 of each local file against a re-read of the Drive copy, three attempts
with forced re-copy; a copy `OSError` counts as a failed attempt); `MANIFEST.json` was built from fresh Drive re-reads,
cross-checked against the local hashes, and written; no user interrupt; `flush_and_unmount()` returned without an exception;
`AUTO_STOP` is true. Any failure returns early and leaves the runtime up.

| Behaviour | Test |
| --- | --- |
| unassign once, last, after flush; manifest, DONE and verified exist when it is called | `test_happy_path_...`, `test_the_manifest_exists_and_all_files_are_verified_before_unassign_is_reached` |
| real `ColabHooks` call `drive.flush_and_unmount` then `runtime.unassign` on a stub `google.colab` | `test_the_real_colab_hooks_call_flush_then_unassign_exactly_once` |
| verify fails (Drive corrupts every copy): no unmount, no unassign, loud warning, no DONE | `test_a_failing_verify_never_unassigns_and_says_so` |
| unmount raises: no unassign | `test_a_failing_unmount_never_unassigns` |
| OOM (3), exit 2, raised exception: synced and verified, STATUS written, no DONE, queue stops, then unassign | `test_a_failed_run_is_synced_...` |
| wrong GPU or config missing from the tag: nothing trained, session still ended | `test_a_wrong_gpu_...`, `test_a_config_missing_...` |
| user interrupt: syncs and verifies, leaves runtime and mount | `test_a_user_interrupt_...` |
| `AUTO_STOP=False`: flush only | `test_auto_stop_false_...` |
| DONE skipped; half run resumes from Drive's `ckpt_latest.pt` | `test_a_done_run_is_skipped_and_a_half_run_resumes_from_drive`, `test_plan_run_...` |
| atomic copy (no partial final file, no temp left), `.tmp` never copied, changed `ckpt_latest.pt` recopied | `test_atomic_copy_...`, `test_syncer_...`, `test_is_kept_...` |
| verify catches missing, size and same-size content errors; manifest covers every Drive file | `test_verify_catches_...`, `test_manifest_covers_...` |
| fetch script: copies, verifies, refuses a corrupt file, an unverified manifest, an iCloud destination | `test_fetch_...` |

**Seed-config fingerprints** (first 8 hex of `config_fingerprint`): R `9425c881` (s17), `90f093d1` (s29), `dfb90873` (s43);
B `cf57ec5b` (s17), `1323cc15` (s29), `ebecbf02` (s43). All six differ.

## 5. What was ruled out, and by what evidence

- **Training on the Drive FUSE mount**: rejected (slow, unsafe for atomic renames); local disk plus a copy thread instead.
- **Continuing to the next run after a failure**: rejected; a deterministic failure (OOM) would burn units twice. The queue stops
  at the first run that is not done.
- **Unmounting or unassigning after a user interrupt**: rejected; the user is present, so only sync and verify.

## 6. Caveats

- **Unverified without Colab.** `drive.mount`, `drive.flush_and_unmount()` and `runtime.unassign()` are called by the names
  I know from the `google.colab` package; the stub test proves the call order, not the current Colab image's behaviour.
  Resolves with the first real run (the `_session/driver.log` and MANIFEST will show it).
- Drive's re-read can be served from a cache, so the sha256 check proves what the mount returned; `flush_and_unmount()` does the
  flushing and cannot be followed by a re-read. The Mac fetch re-verifies everything from Drive independently.
- Training uses `uv run --frozen --no-sync python run.py train ...` (the preflight-proven form after `uv sync --locked`), not
  bare `uv run`; same environment, no re-resolve.
- `TAG` defaults to `v0.3.0rc3`, the tag this release will be cut as (the orchestrator bumps pyproject after merge; Kieran tags). Until it exists the driver cannot clone it; `v0.3.0rc2` has no seed-29/43 configs (the driver
  refuses before training if a config is missing from the tag). The fetch script now refuses DEST under ~/Documents, ~/Desktop, Mobile Documents or Library/CloudStorage (resolved path).
- Disk: about 5 GB per run on Drive, plus the same on the VM's local disk during the run (Colab A100 disk is ample).
- The throttled log is one training line a minute; the full output is in `<run>/train.log` on Drive.

## 7. Observations

- `.train.pid` in a run directory is copied to Drive with the rest (harmless, tiny).
- `scripts/pilot_mac.sh` and this driver both write `train.log`-style output beside the run; the trainer itself writes none.

## 8. Questions raised

NONE

## 9. Commits

See `git log epic/phase-b..phase-b/B09-colab-train-driver`.

## 10. Files changed

`CHANGELOG.md`, `docs/BOUCHET_HPC.md`, `run.py` (help string), `scripts/colab_preflight_notebook.py`,
`scripts/colab_train_notebook.py`, `scripts/fetch_colab_runs.sh`, `config/baseline_{r,b}_s{29,43}.yaml`,
`tests/test_colab_train_driver.py`, this file.
