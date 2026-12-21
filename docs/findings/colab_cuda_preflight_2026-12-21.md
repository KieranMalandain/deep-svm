# Colab CUDA preflight · 2026-12-21 (B06C): blocked on CLI allocation

**Status: no CUDA measurement exists yet.** This file will be completed from the tarball of the browser notebook.

## What is known

- `colab` 0.8.1 cannot allocate an A100: `GET /tun/m/assign` is 200, then `POST /tun/m/assign` returns 503 after
  about 30 s, four times per attempt. About 20 attempts over an hour all failed. H100 is rejected for entitlement.
  CPU (3.6 s) and T4 (2.6 s) allocate and stop cleanly, using 0.00 of 600 units. Open upstream issues: #273, #282, #292
  of googlecolab/google-colab-cli. The web UI allocates an A100 within a minute.
- Raw log lines are in `docs/campaigns/2026-12-phase-b/results/B06C_evidence.json`.
- A browser notebook driver exists: `scripts/colab_preflight_notebook.py` (see `docs/BOUCHET_HPC.md`, "Colab").

## To fill in from `b06c_results.tar.gz`

GPU, driver, `torch.__version__`, `torch.version.cuda`; preflight P0-P10 table (P10 skipped: needs labels; Slurm-only
checks recorded as they behave off Slurm); P3/P5 comparisons against the Mac reference at their documented tolerances
(no cross-platform bit-equality claims); s/update, s/closure and peak memory at chunk 2,048, 8,192, 32,768;
forecast = 5,000 iterations x 1.08 closures x s/closure.
