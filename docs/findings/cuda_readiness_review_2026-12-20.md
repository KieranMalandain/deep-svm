# CUDA-readiness review of `db00cb8` · 2026-12-20

Independent Opus 5.5 review of the merged Gate A training path before Phase B
runs unattended on Bouchet. No CUDA hardware was available. **M** = measured on
the Mac; **I** = inference. Scratch drivers were not committed.

**Verdict: READY-WITH-FIXES.** No finding corrupts results or silently trains in
the wrong precision or on the wrong device:

- The full training path ran on MPS in float32 with no placement error, and resume there was bit-identical (M).
- The compute path holds no float32 tensor; the only float32 values are Adam's step counters (M, dispatch audit of about 299k ops).
- Initial weights are seeded on CPU, then moved to the device, so they are portable across devices.

The fixes target an unattended first attempt that dies at startup, times out
without requeue, lacks provenance, or raises a false resume alarm.

## Conditional blocker

**C1 — driver.** torch 2.16.0 builds exist only for CUDA 13.x (`+cu132/134/135`),
all needing NVIDIA driver ≥ 580. There is no CUDA 12 build; the newest is torch
2.14.1+cu126. On an older driver, `torch.cuda.is_available()` is False and
`train` stops with exit 2 within seconds.

- **Option (a):** ask YCRC about driver ≥ 580 or the `cuda-compat` libraries.
- **Option (b):** a contingency with two exclusive extras in one lock: `cu13` and `cu126` (torch 2.14.1). The suite must then be re-run under 2.14.1.

Wheels need glibc ≥ 2.28 and are about 3.1 GiB to download.

## Important

| ID | Finding | Fix |
| --- | --- | --- |
| I1 | No pre-timeout signal or graceful stop. `--requeue` does not cover TIMEOUT, and L-BFGS checkpoints can be about 50 min apart at chunk 2,048. | `#SBATCH --signal=B:USR1@600`; trap and forward to Python. A Python handler checkpoints at the next safe point and exits 75; the script runs `scontrol requeue`. |
| I2 | `uv sync` in the job needs network or cache access, R and B race on one venv, `uv` may not be on PATH, and the second `uv run --locked` re-syncs. | Sync on the login node. The job runs `uv sync --locked --offline` and `uv run --frozen --no-sync`, with explicit PATH and `UV_*`, `OMP_NUM_THREADS` and `CUBLAS_WORKSPACE_CONFIG`. |
| I3 | Provenance is thin and overwritten on each save. No git SHA, lock or config hash, driver, CUDA or cuDNN version, GPU properties, Slurm IDs, or GPU peak memory. | Append a `sessions` list at each process start, and record GPU peak memory per segment and RAR event. |
| I4 | Determinism is not enforced. CPU `use_deterministic_algorithms(True)` was bit-identical to the committed smoke (M). | On CUDA, require `CUBLAS_WORKSPACE_CONFIG`, enable deterministic algorithms, and record both. |
| I5 | The runbook's 1e-10 resume tolerance gives false alarms. A 1e-16 weight perturbation grows to 1.65e-11 in the weights and 7.3e-5 in the L-BFGS step size `t` (M). | Add a section-aware `checkpoint-diff` mode and rewrite runbook §3 to match. |
| I6 | The GPU type is not pinned. R and B, or a requeue, can land on different GPUs, with fp64 throughput varying up to 30×. | Request a typed GPU, the same for R and B, and warn when the GPU name changes on resume. |
| I7 | One chunk dispatches 2,628 aten ops, so chunk 2,048 is launch-bound. Estimated memory: about 0.35 GB at chunk 2,048, 1.4 GB at 8,192 and 5.6 GB at 32,768 (I). | The preflight picks the chunk size with ≥ 2× memory headroom, the same for R and B. |
| I8 | An OOM ends in an uncaught traceback with exit 1 and leaves no forensic record. | Catch it, write `oom.json` with `memory_summary`, exit 3, and write no checkpoint. |
| I9 | RAR selection across devices cannot be audited: an argsort tie at the rank cutoff is a discrete divergence. | Record the sha256 of `best` and `slots` in each RAR event. |

## Nits

- **N1.** `load_checkpoint(resume, map_location=device)` moves Adam's `step` to the GPU, which adds 20 host syncs per update on MPS. Loading to CPU was verified to fix it, and resume stayed bit-identical.
- **N2.** About 28 host syncs per Adam update and about 23 per L-BFGS closure, none inside the chunk loop. Optionally fuse `_check_finite` into one reduction.
- **N4.** `np.tanh` and `np.arctanh` may differ by a few ulp on AVX-512 Linux, so compare the warped x pool by ulp.
- **N5.** `set_rng_state_all` fails if fewer GPUs are visible than were saved. Restore only `min(saved, device_count)`.
- **N6.** fsync the directory after `os.replace`.
- **N7.** Eval stays on CPU: about 7.5 s per full grid (M).

Full preflight specification: `docs/campaigns/2026-12-phase-a/tasks/A06.md`.
