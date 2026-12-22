# AGENTS.md

You are working in a repository that follows a written standard. It was
generated from `kml-repo-template` (version in `.copier-answers.yml`). Read this file first, then `docs/REPO_BUILD_GUIDE.md`. Everything below is binding.

## Before you write anything

1. Read `docs/REPO_BUILD_GUIDE.md` in full. It is the standard, it is copied
   into this repo so you can read it locally, and the code cites it by section
   number (`§4.1`, `§7.2`). When a comment references a section, read it before
   changing that code.
2. Read `docs/PROJECT_STATE.md`. It says what works, what is broken, and what
   the next action is.
3. If you have been assigned a campaign task, read **only** your task file plus
   the campaign's `00_`–`04_` documents and the existing `results/*.md`. Do not
   read ahead to other task files — look-ahead produces work that belongs to
   someone else and merge conflicts that belong to nobody.

## The one command that defines "done"

```bash
uv run python scripts/check.py
```

That runs the lockfile check, ruff lint, ruff format, pyrefly, and pytest. CI
runs it too, plus two checks it cannot run locally (a runtime-only import of
every module and gitleaks over the whole tree), so a
green local gate is necessary but not sufficient: CI has the last word. **Do not report a task complete without pasting its
summary table.** Reporting green when a check is red is the single most damaging
thing you can do here, because it destroys the human's ability to trust any
other report you make.

If a pre-existing test fails for reasons unrelated to your change, say so
explicitly, with the failure output. Do not delete it, do not skip it, and do
not widen an `except` to make it pass.

## Layout rules that are not negotiable

| Rule | Where |
| --- | --- |
| `src/` is imported and tested. **Never run directly.** | §4.1 |
| `scripts/` is run directly. **Never imported.** Shared logic goes in `src/`. | §4.1 |
| `run.py` parses flags and calls one function. No business logic. | §6 |
| Sources do parse/rename/type only. All derivation lives in `transforms.py`. | §4.2 |
| Config is validated once, at the boundary, into one object. | §5.2 |
| Every module imported at runtime is a **direct** entry in `[project.dependencies]`. | §3.2 |
| `uv` only. No pip, no venv, no poetry, no conda. | §3 |
| Docstrings and comments carry the **why**, including refuted hypotheses. | §9.4 |

## Never acceptable

- Deleting or `@pytest.mark.skip`-ing a failing test to get green.
- Widening an `except` to swallow an error you do not understand.
- Committing a `.duckdb`, a `.parquet`, a `.csv`, or anything from `.env`.
- Writing to an upstream store that this repo attaches read-only.
- Changing `schema.py`'s column set, a column's dtype, or `KEY` without saying
  in the PR that it is a breaking change for downstream consumers.
- Reporting a Definition-of-Done item as met when it is not literally true.
- Merging your own branch.

<!-- Add repo-specific prohibitions here. Be concrete and name the thing:
     "never default a new entity's calendar to another entity's values — refuse
     and ask" beats "be careful with defaults". -->

## Git

**Exception approved by Kieran for Phase A, Phase B and v1.y.** For task branches into
`epic/phase-a`, `epic/phase-b` and `epic/v1y`, follow [Phase A protocol §6](docs/campaigns/2026-12-phase-a/04_AGENT_PROTOCOL.md#6-task-integration)
in place of the per-task PR and human merge rules here and in guide §§13–17. For Phase B substitute
`epic/phase-b`, task branches `phase-b/<TASK_ID>-<slug>` and results in
`docs/campaigns/2026-12-phase-b/results/` (see the [Phase B README](docs/campaigns/2026-12-phase-b/README.md)). For v1.y substitute `epic/v1y`,
`v1y/<TASK_ID>-<slug>` and `docs/campaigns/2026-12-v1y/results/` (approved 2026-12-22, `Q-C01`).
Execution agents still push and stop. The orchestrator reviews and integrates
their work. Kieran reviews and merges the epic PR into `main`.

Branch from the campaign's base branch `epic/<slug>`, never from `main`
directly:

```bash
git checkout -b <slug>/<TASK_ID>-<short-slug>
```

Task branches use the campaign slug as a SIBLING prefix, never a child of
`epic/<slug>`: git stores refs as files, so while `epic/<slug>` exists,
`epic/<slug>/<anything>` cannot be created ("cannot lock ref ... exists").

Commit at internal milestones, not once at the end. A commit message says
**why**, not what. Push your branch and stop — the human reviews and merges.

## Versions

A version is a tag `vX.Y.Z` on `main`, where `X.Y.Z` equals `version` in
`pyproject.toml`, with a `CHANGELOG.md` entry. Results and findings cite the tag
(or commit) they were produced from.

Pre-release tags (`vX.Y.ZrcN`) may sit on an epic branch as deployment pins (`v0.3.0rc1`, `v0.3.0rc2`);
Kieran tags those too, and the final `vX.Y.Z` goes on `main`.

**Agents never tag and never push to `main`.** If a change
needs a version bump, bump `version` in `pyproject.toml`, add a `CHANGELOG.md`
entry, and say so in your result file — the human tags after merging.

## When you are stuck

Append the question to the campaign's `QUESTIONS.md` with an ID, state what it
blocks, and **propose a default so work is not blocked while you wait**. Then
carry on with anything that does not depend on the answer. Do not guess past an
unknown, and do not stall on one either (§2.3).
