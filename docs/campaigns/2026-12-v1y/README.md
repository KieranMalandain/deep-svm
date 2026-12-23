# v1.y · Diagnose the errors of v1.0.0

Base branch `epic/v1y`, cut from `main` at `abf230e` (`v1.0.0` plus a numpy update). The plan, pass rules and
stop rule are in the [roadmap](../../ROADMAP.md) sections 3 and 6, which Kieran agreed on 2026-12-21. This
campaign carries them out.

**Protocol.** Agents follow [`04_AGENT_PROTOCOL.md`](../2026-12-phase-a/04_AGENT_PROTOCOL.md) with task branches
`v1y/<TASK_ID>-<slug>` and results in `results/` here. They push and stop. The orchestrator
reviews and merges tasks into this epic ([Q-C01](QUESTIONS.md)). Kieran merges the epic into `main` and tags.

**Compute.** Training runs on a Colab A100 from a pinned tag. Labels never leave the Mac, so scoring runs there.

| Task | Deliverable | Status |
| --- | --- | --- |
| [C01](tasks/C01.md) | **Score V2-B** (roadmap v1.3, already trained) by rules fixed first | Merged after Opus review. Passes the seed-17 screen; Gamma only at the last checkpoint |
| [C02](tasks/C02.md) | **Integrated-variance base** (roadmap v1.4): model option and training config | Merged after Opus review |
| [C03](tasks/C03.md) | **Scope the problem after Heston**: reading and a recommendation, no training | Merged after Opus review. Advice waits for Kieran ([Q-C02](QUESTIONS.md)) |
| [C04](tasks/C04.md) | **Prepare the next Colab session**: V2-B seed configs, driver settings, tag `v1.4.0rc1` | Merged and tagged (`efc0cc8`). Waits for a GPU |
| [C06](tasks/C06.md) | **Allow Colab's G4** when no A100 is free | Merged. Not yet run on a G4 |
| [C05](tasks/C05.md) | **Score v1.4 and V2-B's seeds** by rules fixed before training | Waits for the runs |

Next, once C04 is merged and Kieran tags it: one Colab session with three runs, in this order: v1.4 seed 17, then
V2-B seeds 29 and 43 (which are also v1.4's parent seeds). V2-B took 44 minutes on seed 17, so allow about 2 h 15 min
and 21 units. v1.4's own seeds 29 and 43 follow only if it beats its untrained base on seed 17.

Never open, price, inspect or regenerate `sealed_inputs`.
