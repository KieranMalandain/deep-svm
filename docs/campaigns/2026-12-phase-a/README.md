# Phase A · Production foundations & Gate A

Base branch `epic/phase-a` (cut from `main` at `213e98c`). The orchestrator owns
this directory, dispatches tasks, triages `QUESTIONS.md`, reviews evidence and
[merges reviewed tasks directly into the epic](04_AGENT_PROTOCOL.md#6-task-integration).
Execution agents work one task at a time. Kieran reviews and merges the epic PR into `main`.

Read [context](00_CONTEXT.md), [targets](01_TARGET_STATE.md),
[inputs](02_UPSTREAM_CONTRACT.md), [priors](03_DOMAIN_PRIORS.md) and
[protocol](04_AGENT_PROTOCOL.md), then existing `results/` and your assigned
task file only. Append unresolved decisions to [questions](QUESTIONS.md).

| Task | Deliverable | Dependency |
| --- | --- | --- |
| [A01](tasks/A01.md) | **Schema & core package** · replace template `demo` with Heston numerical schema, reference/evaluation modules, CLI and tests | First (ready now) |
| [A02](tasks/A02.md) | **Bulk validation labels** · vectorized Fourier + QuantLib labels for frozen `validation` split & diagnostics, with stratified PDE audit | A01 YES |
| [A03](tasks/A03.md) | **Model & physics gate** · PyTorch DeepONet (Eq. 10), physical $\mathcal{N}[u]$, samplers (R & B), analytic derivative & A1 unit-$\Delta$-jump tests | A01 YES (parallel with A02) |
| [A04](tasks/A04.md) | **Gate A smoke run & Bouchet HPC** · restartable Adam + RAR + L-BFGS smoke run, checkpoint equivalence, runtime forecast & Slurm template | A02 YES, A03 YES |
| [A05](tasks/A05.md) | *(Optional, non-blocking)* **Historical & stress follow-ups** · Fig. 3 curve digitization (Q-01) & stretched-grid PDE stress check (Q-02) | A01 YES (does not block Gate A) |

**Status (2026-12-20): Gate A cleared.** `A01`–`A04` merged into `epic/phase-a`.

Require merged results with `PROCEED: YES` for `A01`–`A04` to clear **Gate A**
(research plan §3) and unlock Phase B (paired **R** vs **B (v1.1)** training on
Yale Bouchet HPC).
