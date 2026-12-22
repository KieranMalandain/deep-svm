# `scripts/`

**Run directly. Never imported.** (REPO_BUILD_GUIDE §4.1)

If two scripts need to share logic, that logic belongs in `src/`. This keeps the
tested surface small and stops throwaway code accreting into the pipeline.

Naming convention:

| Prefix | Purpose |
| --- | --- |
| `probe_*.py` | Phase 0 discovery against an external system. Answers a `[PROBE]`. |
| `diagnose_*.py` | Targeted fault characterisation. Reproduces one wrong number. |
| `time_*.py` | Performance measurement. Prints numbers, not opinions. |
| `*_smoke.py` | End-to-end run on synthetic data. Must need no real data at all. |

Two rules that save the most time (§11.2):

1. **A script that has already answered its question gets its answer written
   into its own docstring**, so nobody re-runs it to re-derive a known result.
   Move it to `scripts/archive/` once it is spent.
2. **Every diagnostic prints the command that produced its numbers**, so a
   result pasted into a findings doc can be reproduced a month later.

The Mac and Colab drivers (`pilot_mac.sh`, `colab_*_notebook.py`, `fetch_colab_runs.sh`) and
`slurm_train.sh` are operational tools; see [the CLI](../docs/CLI.md) and
[the GPU runbook](../docs/BOUCHET_HPC.md). The `probe_*.py` scripts from Phase B produce the numbers in
`docs/findings/`.

`check.py` is the exception to the naming convention: it is the verification
gate, described in `docs/SETUP.md`, and CI runs exactly it.
