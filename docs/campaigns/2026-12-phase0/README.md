# Phase 0 · Heston reference measurements

Base branch `epic/phase0`. Kieran reviews and merges. The orchestrator owns
the plan and reviews evidence. Execution agents work one task at a time.

Read [context](00_CONTEXT.md), [targets](01_TARGET_STATE.md),
[inputs](02_UPSTREAM_CONTRACT.md), [priors](03_DOMAIN_PRIORS.md) and
[protocol](04_AGENT_PROTOCOL.md), then existing results and your assigned
task only. Append unresolved decisions to [questions](QUESTIONS.md).

| Task | Deliverable | Dependency |
| --- | --- | --- |
| [P01](tasks/P01.md) | Capture real Fourier outputs and verify query identity | First after documentation review |
| [P02](tasks/P02.md) | **Reference gate** · price and Greek convergence and independent checks | P01 YES |
| [P03](tasks/P03.md) | **Evaluation gate** · frozen suites, metrics and replay | P02 YES |

Require merged results with PROCEED set to YES. Any unresolved ordinary
reference disagreement blocks downstream acceptance. Preserve difficult cases
with explicit status. Completion unlocks review of the numerical contract.
The remaining Gate A model tests and smoke run belong to subsequent work.
