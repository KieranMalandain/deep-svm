# Agent protocol

How to run a task in this campaign. Binding.

## 1. The loop

1. Read `AGENTS.md`, `docs/REPO_BUILD_GUIDE.md`, then `docs/PROJECT_STATE.md`, then `00_`–`03_` in this
   directory, then every file in `results/`.
2. Read **your** task file. Only yours.
3. Branch (see §7). Work. Commit at internal milestones.
4. Run the gate: `uv run python scripts/check.py`.
5. Write `results/<TASK_ID>_result.md` from `results/_TEMPLATE.md`.
6. Push the branch. **Stop.** Do not merge.

## 2. Scope discipline

Do exactly your task. If you notice something wrong that is outside it, write it
under **Observations** in your result file and move on. A task that fixes four
unrelated things cannot be reviewed, and cannot be reverted without losing the
one thing that mattered.

Code that carries an explanatory comment is load-bearing. **Read the comment
before changing the code.** If you still believe it should change and it is
outside your task, that is an Observation.

## 3. Code standards

Match what is already there. In summary, from the build guide:

- Python as pinned in `.python-version`, `from __future__ import annotations`,
  full type hints.
- `ruff` for lint and format, line length 100.
- `pyrefly` for types. It must be clean.
- **Tests are not optional.** Any new logic in `src/` gets a test in `tests/`.
  No test may require a real data store or a live vendor system on the default
  path — build synthetic fixtures, or mark it `needs_data` / `live`. If your new
  code cannot be tested without real upstream data, the logic is in the wrong
  layer.
- Docstrings carry the **why**, including the incident behind a non-obvious
  choice and any hypothesis that was refuted.
- `src/` is imported and tested, never run. `scripts/` is run, never imported.
- No secrets, ever. `gitleaks` runs on every commit.

Before writing your result file:

```bash
uv run python scripts/check.py
```

A task is not done with a red gate. If a pre-existing test fails for reasons
unrelated to your change, say so explicitly **with the failure output** — do not
delete or skip it.

## 4. Result files

One per task, at `results/<TASK_ID>_result.md`, built from
`results/_TEMPLATE.md`.

**The first four lines are machine-read by the next agent. Get them exactly
right.**

```markdown
STATUS: GREEN | AMBER | RED | BLOCKED
PROCEED: YES | YES-WITH-CAVEATS | NO
BLOCKED-ON: <question ID, or NONE>
SUMMARY: <one sentence, under 120 characters>
```

| Status | Meaning |
| --- | --- |
| `GREEN` | Everything in Definition of Done is true. Next task starts cleanly. |
| `AMBER` | Main objective achieved; something is incomplete or uncertain. **Caveats must be specific**: what is unknown, what it affects, what would resolve it. |
| `RED` | Objective not achieved. State the root cause, what was ruled out, and the concrete next step. |
| `BLOCKED` | Could not start. Precondition unmet or a question outstanding. |

**Write results as you go, not at the end.** A task that dies at minute 50 of a
60-minute budget with nothing written has destroyed all of its own value.

What makes a good result file:

- **The numbers, not the adjectives.** "Produced 4,348 rows across 2,174
  sessions; the baseline had 4,348 across 2,174" beats "unchanged".
- **What was ruled out, and by what evidence.** A hypothesis eliminated is worth
  as much as one confirmed.
- **Admit when an earlier hypothesis was wrong**, plainly, and say what the
  measurement said.
- **Distinguish observation from inference.** Label guesses as guesses.
- **Paste the actual command output** for every Definition-of-Done item that has
  one, including the gate's summary table.

## 5. Asking the human

Append to `QUESTIONS.md` as `Q-nn`. State what it blocks and **propose a default
so work is not blocked while you wait**. Then continue with anything that does
not depend on the answer. Do not guess past an unknown; do not stall on one
either.

## 6. Never negotiable

Report the truth about the gate. Everything else in this campaign is
recoverable; a false green is not, because it removes the human's ability to
trust any other report you make.

## 7. Git hygiene

```bash
git fetch origin
git checkout epic/phase0
git pull --ff-only origin epic/phase0
git checkout -b phase0/<TASK_ID>-<short-slug>
```

Task branches use the campaign slug as a SIBLING prefix, never a child of
`epic/phase0`: git stores refs as files, so while `epic/phase0` exists,
`epic/phase0/<anything>` cannot be created ("cannot lock ref ... exists").

- **One branch per task**, always cut from an up-to-date base.
- **Commit at each internal milestone, not once at the end.** The message says
  **why**:

  ```text
  C1: table_for() validates entity codes before they reach raw SQL

  _delete_matching interpolates the table name into a DELETE, and the name now
  comes from YAML. Anything not matching ^[A-Za-z][A-Za-z0-9]{0,7}$ is rejected
  at config-load time rather than at query time.
  ```

- **Never commit:** `.duckdb`, `.parquet`, `.csv`, `.env`, credentials. All are
  gitignored — do not `git add -f` around it. Put evidence in a markdown table
  or a JSON file under `results/`.
- **Do commit:** result files, config changes, source, tests, JSON evidence.
- **Do not merge.** Push and stop. The human reviews the result file and merges
  into the epic branch. The epic branch merges to `main` once, at the end, by
  the human.
- **Rebase, do not merge, if the base moved under you.** Then re-run the gate.
- **`uv.lock` is committed.** If you change `pyproject.toml`, run `uv sync` and
  commit the lockfile in the same commit.
- **Pre-commit must pass.** Do not use `--no-verify`.

## 8. Never acceptable

- Deleting or `@pytest.mark.skip`-ing a failing test to get green.
- Widening an `except` to swallow an error you do not understand.
- Committing a data file or a credential.
- Writing to a store this repo attaches read-only.
- Reporting `GREEN` when a Definition-of-Done item is not literally true.
- Merging your own branch.

## 9. Discovery scope

Shared reporting files are docs/PROJECT_STATE.md, your own result and append-only
questions. Use executable discovery probes and filled config with dated findings
per §2.4. Keep temporary probe requirements pinned with uv. Declare any imports
that run as project dependencies per §3.2 and request a scope update first if
project metadata needs to change. Do not implement production features during
discovery. Record the exact command and revision for every measurement.
