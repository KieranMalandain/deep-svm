# <Campaign name>

**Purpose.** One paragraph. What this campaign changes, and what it deliberately
does not.

**Audience.** Autonomous coding agents working one task at a time, plus the
human owner reviewing result files.

**Base branch.** `epic/<slug>`. Every task branches off it and merges back into
it. **Nothing in this campaign touches `main`.**

---

## Read these in order, once, before your first task

| # | Doc | Why |
| --- | --- | --- |
| 1 | [`00_CONTEXT.md`](00_CONTEXT.md) | What is already true and what this repo has already learned the hard way. Non-negotiable background. |
| 2 | [`01_TARGET_STATE.md`](01_TARGET_STATE.md) | The exact end state, with the rationale for every decision. |
| 3 | [`02_UPSTREAM_CONTRACT.md`](02_UPSTREAM_CONTRACT.md) | What upstream guarantees and the joins that silently return wrong answers. **Binding.** |
| 4 | [`03_DOMAIN_PRIORS.md`](03_DOMAIN_PRIORS.md) | Expectations to sanity-check a measurement against. Priors, not truth. |
| 5 | [`04_AGENT_PROTOCOL.md`](04_AGENT_PROTOCOL.md) | How to run a task, what a result file must contain, git hygiene, how to ask without stalling. |

Then read **the single task file you have been assigned**. Do not read ahead.

---

## Task map

Phases are ordered. A task may start only when every task it depends on has a
result file in `results/` with `PROCEED: YES` (or `YES-WITH-CAVEATS` where that
task's preconditions say caveats are acceptable).

### Phase A — Foundations (offline)

| Task | Title | Depends on |
| --- | --- | --- |
| [`A1`](tasks/A1_example.md) | <title> | — |

### Phase B — Discovery (read-only against real data)

| Task | Title | Depends on |
| --- | --- | --- |
| | | |

### Phase C — Build (offline)

| Task | Title | Depends on |
| --- | --- | --- |
| | | |

### Phase D — Execution and acceptance (live, writes)

| Task | Title | Depends on |
| --- | --- | --- |
| | | |

**Name your gates.** If one task exists to prove a refactor changed nothing,
say so here in bold and say that nothing after it is trustworthy if it fails.

---

## How the human deploys an agent

```text
You are an agent working on the `<repo>` repo as a <role>.

Read AGENTS.md and docs/REPO_BUILD_GUIDE.md first. Then read
docs/campaigns/<slug>/00_CONTEXT.md through 04_AGENT_PROTOCOL.md, and the
existing result files in docs/campaigns/<slug>/results/. Do NOT read the other
task files in tasks/ — we do not want look-ahead errors.

Your task is to implement <ID> in docs/campaigns/<slug>/tasks/<FILE>.md exactly
as specified. Follow the git hygiene in 04_AGENT_PROTOCOL.md: branch off
epic/<slug>, commit at internal milestones, do not merge.

Paste the summary table from `uv run python scripts/check.py` in your result
file. A task is not done with a red gate.
```
