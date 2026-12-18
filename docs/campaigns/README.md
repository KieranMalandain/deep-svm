# Campaigns

A **campaign** is one large, named piece of work: an expansion, a migration, a
research push. It gets its own directory, its own base branch, and a fixed set
of documents so an agent can be dropped into a fresh context window and be
productive with no other briefing.

```text
docs/campaigns/
├── README.md                      <- you are here
├── _TEMPLATE/                     <- copy this to start one
└── 2026-09-initial-build/         <- naming: YYYY-MM-<slug>
    ├── 00_CONTEXT.md .. 04_AGENT_PROTOCOL.md
    ├── QUESTIONS.md
    ├── tasks/                     <- one file per task. READ-ONLY to agents.
    └── results/                   <- one file per task. Agents write these.
```

## Starting one

```bash
cp -r docs/campaigns/_TEMPLATE docs/campaigns/2026-09-my-campaign
git checkout -b epic/my-campaign
```

Then fill in `00_`–`04_`, write the task files, and dispatch. The first campaign
in a new repo is conventionally `<date>-initial-build`, and one of its
deliverables is a completed `docs/SPEC.md`.

## Why the shape is fixed

Every document has a job, and the order is the reading order:

| Doc | Job |
| --- | --- |
| `00_CONTEXT.md` | What is already true, and the lessons this repo has already paid for. |
| `01_TARGET_STATE.md` | The exact end state, with the rationale for each decision. |
| `02_UPSTREAM_CONTRACT.md` | What upstream guarantees, and the joins that silently return wrong answers. Binding. |
| `03_DOMAIN_PRIORS.md` | Expectations to sanity-check measurements against. Priors, not truth. |
| `04_AGENT_PROTOCOL.md` | How to run a task, what a result file must contain, git hygiene. |
| `QUESTIONS.md` | Agents append; the human answers in place. |

Agents read `00`–`04` plus **their own task file only**. Reading ahead produces
work that belongs to another task.

## Finishing one

When the campaign merges, move its directory to `docs/archive/campaigns/`. The
`results/` files are the permanent record of what was measured and what was
ruled out — they are the reason a later agent does not re-run a dead end.
Anything that turned out to be *durably* true belongs in `docs/SPEC.md` or a
findings document, not left buried in a campaign result.
