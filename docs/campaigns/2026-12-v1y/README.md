# v1.y · Diagnose the errors of v1.0.0

Base branch `epic/v1y`, cut from `main` at `abf230e` (`v1.0.0` plus a numpy update). The plan, pass rules and
stop rule are in the [roadmap](../../ROADMAP.md) sections 3 and 6, which Kieran agreed on 2026-12-21. This
campaign carries them out.

**Protocol.** Agents follow [`04_AGENT_PROTOCOL.md`](../2026-12-phase-a/04_AGENT_PROTOCOL.md) with task branches
`v1y/<TASK_ID>-<slug>` and results in `results/` here. They push and stop. The exception in `AGENTS.md` that
lets the orchestrator merge reviewed tasks names only the Phase A and B epics, so extending it to this epic is
[Q-C01](QUESTIONS.md). Kieran merges the epic into `main` and tags.

**Compute.** Training runs on a Colab A100 from a pinned tag. Labels never leave the Mac, so scoring runs there.

| Task | Deliverable | Status |
| --- | --- | --- |
| [C01](tasks/C01.md) | **Score V2-B** (roadmap v1.3, already trained) by rules fixed first | In progress |
| [C02](tasks/C02.md) | **Integrated-variance base** (roadmap v1.4): model option and training config | In progress |
| [C03](tasks/C03.md) | **Scope the problem after Heston**: reading and a recommendation, no training | In progress |

Next, once C02 is merged and a tag is pinned: train v1.4 on seed 17 (about 6 units). Seeds 29 and 43 follow only
if it beats its own untrained base.

Never open, price, inspect or regenerate `sealed_inputs`.
