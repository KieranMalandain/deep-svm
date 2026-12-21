# Colab CUDA preflight · 2026-12-21 (B06C)

First CUDA run of this project: tag `v0.3.0rc1` on a browser Colab A100 (the `colab` CLI cannot allocate A100/H100:
POST /tun/m/assign 503, upstream issues #273, #282, #292; CPU and T4 allocate; H100 is not entitled). Compact numbers
are in `docs/campaigns/2026-12-phase-b/results/B06C_evidence.json`; the run's tarball was not committed.

**Verdict.** The preflight ended `NO-GO: P0 git tree clean (dirty=True)`, caused only by a deliberate one-line patch of
the VM clone. Every other check PASSED except P10 (SKIP, needs labels). A clean GO needs v0.3.0rc2 (B07) and a re-run.

## GPU, driver and software

| | |
| --- | --- |
| GPU | NVIDIA A100-SXM4-40GB, compute capability 8.0, 108 SMs, 39.5 GiB, MIG disabled |
| Driver / `nvidia-smi` CUDA | 580.82.07 / 13.0 |
| torch / CUDA build / cuDNN | 2.16.0+cu132 / 13.2 / 92801 |
| OS / glibc / CPU | Ubuntu 24.04.5, glibc 2.39, Intel Xeon 2.20 GHz (AVX-512), 4 vCPUs |
| Code | tag `v0.3.0rc1` = `15e9e2b39e1e181f04f17a9733d5571ca5c3b0e4`, `uv sync --locked` under Python 3.11.18 |
| Host | browser Colab A100 runtime, no Slurm (`slurm: {}` in provenance) |

torch 2.16.0 with the CUDA 13 wheels works on a driver of 580.82, so the fallback torch 2.14.1+cu126 was not needed
or run. This **resolves review C1 for Colab**; Bouchet's own driver is still unknown.

## Preflight (`run.py preflight --device cuda --p7-budget-s 900`, 152 s)

Final line: `PREFLIGHT NO-GO: P0 git tree clean (15e9e2b39e1e dirty=True)`.

| Check | What | Status | Measured | Threshold |
| --- | --- | --- | --- | --- |
| P0 | torch version | PASS | 2.16.0+cu132 | == 2.16.0 |
| P0 | uv.lock matches the committed lock | PASS | sha c16b2d2659e3 | == HEAD:uv.lock c16b2d2659e3 |
| P0 | git tree clean | FAIL | 15e9e2b39e1e dirty=True | dirty == False |
| P0 | glibc >= 2.28 | PASS | 2.39 | >= 2.28 |
| P0 | CPU | PASS | Intel(R) Xeon(R) CPU @ 2.20GHz avx512=True |  |
| P0 | CUDA available | PASS | True | True |
| P0 | torch CUDA build | PASS | 13.2 | 13.x |
| P0 | NVIDIA driver | PASS | 580.82.07 | >= 580 |
| P0 | GPU | PASS | NVIDIA A100-SXM4-40GB cc8.0 108 SMs 39.5 GiB MIG=Disabled CUDA_VISIBLE_DEVICES=None |  |
| P2 | CUBLAS_WORKSPACE_CONFIG set | PASS | :4096:8 | :4096:8 or :16:8 |
| P1 | python fcntl.flock on the run directory | PASS | ok | no error |
| P1 | shell flock -n on the run directory | PASS | exit 0 | exit 0 |
| P1 | 64 MB atomic write (fsync, replace) | PASS | 0.21 s, 223 GiB free | completes, size correct |
| P3 | initial state-dict sha256 | PASS | 3f8a965080703b25 | == reference 3f8a965080703b25 |
| P3 | pool branch, nu, tau columns | PASS | identical | bit-identical |
| P3 | pool x column (head rows) | PASS | max 1.0 ulp | <= 4 ulp |
| P3 | batch-index checksums, steps 1-50 | PASS | identical | bit-identical |
| P4 | operator identity N[1] = -r on GPU | PASS | max abs 0.00e+00 | <= 1e-12 |
| P4 | operator identity N[exp(x)] = 0 on GPU | PASS | max abs 2.50e-16 | <= 1e-12 |
| P4 | unit Delta jump table on GPU | PASS | max err/tolerance 0.952 | <= 1 at every eps |
| P4 | loss parts at initialisation, GPU vs CPU | PASS | max rel 0.00e+00 | rel <= 1e-12 |
| P4 | gradient at initialisation, GPU vs CPU | PASS | max|dg|/max|g| 1.19e-16 | <= 1e-10 |
| P5 | resume from adam_000025 | PASS | bit-identical | bit-identical or section rules (resume mode) |
| P5 | resume from rar_before_000050 | PASS | bit-identical | bit-identical or section rules (resume mode) |
| P5 | resume from lbfgs_000002 | PASS | bit-identical | bit-identical or section rules (resume mode) |
| P5 | step-1 losses vs Mac reference | PASS | rel 0.00e+00 | rel <= 1e-12 |
| P5 | model at adam_000025 vs Mac reference | PASS | fingerprint rel 2.47e-15 | rel <= 1e-9 |
| P5 | model at adam_end vs Mac reference | PASS | fingerprint rel 1.41e-15 | rel <= 1e-9 |
| P5 | RAR selection hash vs Mac reference | PASS | identical | identical |
| P5 | final model and losses vs Mac reference | PASS | model rel 3.13e-11, losses rel 3.47e-11 | rel <= 1e-6 |
| P5 | L-BFGS internals (reported only) | PASS | t=1.714579e-07 (ref 1.714482e-07), n_iter=5, func_evals=34 | not judged |
| P2 | deterministic mode did not raise in P4/P5 | PASS | no error | no error |
| P6 | GEMM 8192^2 throughput | PASS | fp64 16.16 TFLOPS, fp32 19.12 TFLOPS, ratio 1/1.2 | fp64 >= 1/16 of fp32 |
| P6 | closure over 208,192 rows, chunk 2048 | PASS | 1.850 s/closure, peak 0.25 GiB (1% of GPU) | informational |
| P6 | closure over 208,192 rows, chunk 8192 | PASS | 0.494 s/closure, peak 0.88 GiB (2% of GPU) | informational |
| P6 | closure over 208,192 rows, chunk 32768 | PASS | 0.318 s/closure, peak 3.46 GiB (9% of GPU) | informational |
| P6 | closure over 208,192 rows, chunk 65536 | PASS | 0.302 s/closure, peak 6.91 GiB (17% of GPU) | informational |
| P6 | 20 Adam updates after 5 warm-up updates, chunk 65536 | PASS | 0.0436 s/update | informational |
| P6 | one RAR event (50,000 candidates) | PASS | 0.04 s | informational |
| P7 | 250 L-BFGS iterations at chunk 65536 | PASS | 1.10 closures/iteration, 0.307 s/closure, checkpoint write 0.21 s, peak 6.96 GiB | informational (measured Mac range 1.1-6.2 closures/iteration) |
| P8 | chunk size (fastest within 50% of GPU memory, same for R and B) | PASS | 65536 | peak <= 50% of GPU memory |
| P8 | forecast per run (R and B are identical in cost) | PASS | 00:35:23 at 1.10 closures/it; 00:35:23 at 1.1, 02:45:45 at 6.2 | informational |
| P8 | recommended --time (1.3 x upper bound) | PASS | 03:35:29 |  |
| P8 | one 250-iteration L-BFGS segment + checkpoint write vs the 600 s signal lead | PASS | 85 s measured rate, 476 s at 6.2 closures/it (includes 0.2 s checkpoint write) | <= 600 s |
| P9 | SIGUSR1 to a running smoke: checkpoint and exit 75 | PASS | exit 75 | exit 75 |
| P9 | resume after the signal stop vs uninterrupted smoke | PASS | bit-identical | bit-identical or section rules |
| P10 | labels | SKIP | labels: skipped |  |

**The NO-GO comes only from the deliberate patch.** The clone was edited on the VM to get past bug 2 below, so
`dirty=True`; P0 correctly refused. Every other row is PASS and P10 is SKIP (needs labels, which never left the Mac).
The patch replaced `**props,` by `gpu=props,` in the GPU-facts row, so it touches only what that row prints; the
numeric checks ran unmodified code, but they are "from v0.3.0rc1 plus a one-line display patch", not from the pure tag.

**Slurm-only checks off Slurm:** P8's signal-lead row ran with the default `--lead-seconds 600` and no `--partition-max`
(PASS: a 250-iteration segment needs 85 s measured, 476 s at the Mac's 6.2 closures/iteration; `self_requeue_needed: false`
because no partition limit was given). P9 sends SIGUSR1 itself and does not need Slurm: PASS, exit 75 and bit-identical
resume. Requeue and partition rows are N/A; they were not exercised.

## Cross-platform comparison with the Mac reference (P3, P5)

No bit-equality is claimed across platforms. At the documented tolerances:

| Comparison | Measured | Tolerance |
| --- | --- | --- |
| initial state dict sha256 | identical (`3f8a965080703b25`) | identical |
| pool x column (head rows), libm differences | max 1.0 ulp (full-column hash differs for B/interior) | <= 4 ulp |
| batch-index checksums, steps 1-50; pool branch, nu, tau | identical | identical |
| P4 GPU vs CPU loss parts at init / gradient | 0 / 1.19e-16 | 1e-12 / 1e-10 |
| P5 step-1 losses vs Mac | rel 0 | 1e-12 |
| P5 model at adam_000025 / adam_end vs Mac | fingerprint rel 2.47e-15 / 1.41e-15 | 1e-9 |
| P5 final model / losses vs Mac | rel 3.13e-11 / 3.47e-11 | 1e-6 |
| P5 RAR selection hash | identical | identical |
| P5 L-BFGS `t` (reported only) | 1.714579e-07 vs 1.714482e-07 | not judged |
| P5 resume from adam_25, rar_before_50, lbfgs_2 | bit-identical on the same GPU | resume rules |

Deterministic mode (`CUBLAS_WORKSPACE_CONFIG=:4096:8`) raised nowhere.

## Timing (primary: preflight P6/P7; the notebook's cell-4 runs at chunk 2048 and 8192 failed on the matplotlib error before the fix)

| Chunk | s/closure (208,192 rows) | Peak GPU in a closure |
| ---: | ---: | ---: |
| 2,048 | 1.850 | 0.25 GiB |
| 8,192 | 0.494 | 0.88 GiB |
| 32,768 | 0.318 | 3.46 GiB (cell 4: 0.327 s, 3,570 MB) |
| 65,536 | 0.302 | 6.91 GiB (17% of the GPU) |

Adam: 0.0436 s/update after warm-up at chunk 65,536 (cell 4 at 32,768: 0.0618 s including warm-up). RAR event (50,000
candidates): 0.04 s. Checkpoint write 0.21 s. P7: 250 L-BFGS iterations at 65,536 took **1.10 closures/iteration**
at 0.307 s/closure, peak 6.96 GiB. fp64 GEMM 16.16 TFLOPS against fp32 19.12 (ratio 1/1.2), so the A100 behaves as a
real fp64 device, unlike T4/L4. P8 chose chunk 65,536 (fastest within 50% of memory), recommended `--time` 03:35:29.

**Full 5,000-iteration run forecast** (one of R or B; chunk 65,536):

- Adam: 10,000 x 0.0436 s = 436 s
- RAR: 20 events x 0.04 s = 0.8 s
- L-BFGS: 5,000 x 1.10 x 0.307 s = 1,688.5 s
- checkpoints: about 80 x 0.21 s = 17 s
- **Total about 2,142 s = 35.7 min** (P8 prints 00:35:23).
- At 9.59 units/h that is about **5.7 compute units per run, 11.4 for R and B**.
- If closures per iteration reach the Mac's 6.2 (L-BFGS in a harder regime): 5,000 x 6.2 x 0.307 = 9,517 s, total about
  2.76 h (P8: 02:45:45), about 26.5 units per run.
- The whole session cost 600.00 - 597.70 = **2.30 units**.

## Two bugs found (both in `src/`; B07 fixes them; not changed here)

1. Colab exports `MPLBACKEND=module://matplotlib_inline.backend_inline`; subprocesses inherit it and `import matplotlib` in
   our venv raises `ValueError`. Workaround in the driver: `MPLBACKEND=Agg`.
2. `preflight.py:498`: `board.add(..., **props)` where `props` has a `name` key raises `TypeError: Board.add() got multiple
   values for argument 'name'`. The GPU-only branch had never run on a GPU. Hot-patched on the VM only (`gpu=props,`).

Driver fixes made here: `MPLBACKEND=Agg` in CELL 0; CELL 3 is marked done only when `preflight.json` holds a verdict
(`final`), and a crashed or failed timing chunk is re-run instead of being marked done.

## What this does and does not establish

- Established: torch 2.16.0+cu132 runs on driver 580.82.07; GPU correctness (P4) and Mac agreement (P3/P5) within
  tolerance; deterministic mode raises nowhere; SIGUSR1 stop and resume (P9) work off Slurm; a full run is about
  36 min at chunk 65,536 if L-BFGS stays near 1.10 closures/iteration.
- Not established: a GO on the unmodified tag; anything about Bouchet; P10; the Mac-vs-GPU same-checkpoint score (1e-9).

## Preflight rows

| Check | What | Status | Measured | Threshold |
| --- | --- | --- | --- | --- |
| P0 | torch version | PASS | 2.16.0+cu132 | == 2.16.0 |
| P0 | uv.lock matches the committed lock | PASS | sha c16b2d2659e3 | == HEAD:uv.lock c16b2d2659e3 |
| P0 | git tree clean | FAIL | 15e9e2b39e1e dirty=True | dirty == False |
| P0 | glibc >= 2.28 | PASS | 2.39 | >= 2.28 |
| P0 | CPU | PASS | Intel(R) Xeon(R) CPU @ 2.20GHz avx512=True |  |
| P0 | CUDA available | PASS | True | True |
| P0 | torch CUDA build | PASS | 13.2 | 13.x |
| P0 | NVIDIA driver | PASS | 580.82.07 | >= 580 |
| P0 | GPU | PASS | NVIDIA A100-SXM4-40GB cc8.0 108 SMs 39.5 GiB MIG=Disabled CUDA_VISIBLE_DEVICES=None |  |
| P2 | CUBLAS_WORKSPACE_CONFIG set | PASS | :4096:8 | :4096:8 or :16:8 |
| P1 | python fcntl.flock on the run directory | PASS | ok | no error |
| P1 | shell flock -n on the run directory | PASS | exit 0 | exit 0 |
| P1 | 64 MB atomic write (fsync, replace) | PASS | 0.21 s, 223 GiB free | completes, size correct |
| P3 | initial state-dict sha256 | PASS | 3f8a965080703b25 | == reference 3f8a965080703b25 |
| P3 | pool branch, nu, tau columns | PASS | identical | bit-identical |
| P3 | pool x column (head rows) | PASS | max 1.0 ulp | <= 4 ulp |
| P3 | batch-index checksums, steps 1-50 | PASS | identical | bit-identical |
| P4 | operator identity N[1] = -r on GPU | PASS | max abs 0.00e+00 | <= 1e-12 |
| P4 | operator identity N[exp(x)] = 0 on GPU | PASS | max abs 2.50e-16 | <= 1e-12 |
| P4 | unit Delta jump table on GPU | PASS | max err/tolerance 0.952 | <= 1 at every eps |
| P4 | loss parts at initialisation, GPU vs CPU | PASS | max rel 0.00e+00 | rel <= 1e-12 |
| P4 | gradient at initialisation, GPU vs CPU | PASS | max|dg|/max|g| 1.19e-16 | <= 1e-10 |
| P5 | resume from adam_000025 | PASS | bit-identical | bit-identical or section rules (resume mode) |
| P5 | resume from rar_before_000050 | PASS | bit-identical | bit-identical or section rules (resume mode) |
| P5 | resume from lbfgs_000002 | PASS | bit-identical | bit-identical or section rules (resume mode) |
| P5 | step-1 losses vs Mac reference | PASS | rel 0.00e+00 | rel <= 1e-12 |
| P5 | model at adam_000025 vs Mac reference | PASS | fingerprint rel 2.47e-15 | rel <= 1e-9 |
| P5 | model at adam_end vs Mac reference | PASS | fingerprint rel 1.41e-15 | rel <= 1e-9 |
| P5 | RAR selection hash vs Mac reference | PASS | identical | identical |
| P5 | final model and losses vs Mac reference | PASS | model rel 3.13e-11, losses rel 3.47e-11 | rel <= 1e-6 |
| P5 | L-BFGS internals (reported only) | PASS | t=1.714579e-07 (ref 1.714482e-07), n_iter=5, func_evals=34 | not judged |
| P2 | deterministic mode did not raise in P4/P5 | PASS | no error | no error |
| P6 | GEMM 8192^2 throughput | PASS | fp64 16.16 TFLOPS, fp32 19.12 TFLOPS, ratio 1/1.2 | fp64 >= 1/16 of fp32 |
| P6 | closure over 208,192 rows, chunk 2048 | PASS | 1.850 s/closure, peak 0.25 GiB (1% of GPU) | informational |
| P6 | closure over 208,192 rows, chunk 8192 | PASS | 0.494 s/closure, peak 0.88 GiB (2% of GPU) | informational |
| P6 | closure over 208,192 rows, chunk 32768 | PASS | 0.318 s/closure, peak 3.46 GiB (9% of GPU) | informational |
| P6 | closure over 208,192 rows, chunk 65536 | PASS | 0.302 s/closure, peak 6.91 GiB (17% of GPU) | informational |
| P6 | 20 Adam updates after 5 warm-up updates, chunk 65536 | PASS | 0.0436 s/update | informational |
| P6 | one RAR event (50,000 candidates) | PASS | 0.04 s | informational |
| P7 | 250 L-BFGS iterations at chunk 65536 | PASS | 1.10 closures/iteration, 0.307 s/closure, checkpoint write 0.21 s, peak 6.96 GiB | informational (measured Mac range 1.1-6.2 closures/iteration) |
| P8 | chunk size (fastest within 50% of GPU memory, same for R and B) | PASS | 65536 | peak <= 50% of GPU memory |
| P8 | forecast per run (R and B are identical in cost) | PASS | 00:35:23 at 1.10 closures/it; 00:35:23 at 1.1, 02:45:45 at 6.2 | informational |
| P8 | recommended --time (1.3 x upper bound) | PASS | 03:35:29 |  |
| P8 | one 250-iteration L-BFGS segment + checkpoint write vs the 600 s signal lead | PASS | 85 s measured rate, 476 s at 6.2 closures/it (includes 0.2 s checkpoint write) | <= 600 s |
| P9 | SIGUSR1 to a running smoke: checkpoint and exit 75 | PASS | exit 75 | exit 75 |
| P9 | resume after the signal stop vs uninterrupted smoke | PASS | bit-identical | bit-identical or section rules |
| P10 | labels | SKIP | labels: skipped |  |
