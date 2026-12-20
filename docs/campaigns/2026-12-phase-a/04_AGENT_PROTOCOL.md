# Agent protocol

How to run a task in `2026-12-phase-a`. Binding.

## 1. The loop

1. Read `AGENTS.md`, `docs/REPO_BUILD_GUIDE.md`, `docs/PROJECT_STATE.md`,
   `00_`–`03_` in this directory, `QUESTIONS.md`, and every file in `results/`.
2. Read **your** task file (`tasks/<TASK_ID>.md`). Only yours.
3. Cut your task branch from an up-to-date `epic/phase-a` (see §5). Work and
   commit at internal milestones.
4. Run the gate: `uv run python scripts/check.py` (use the
   `UV_PROJECT_ENVIRONMENT="$(mktemp -d)/deep-svm"` fallback from `docs/SETUP.md`
   if the macOS hidden `.pth` issue occurs). Also verify runtime-only imports
   (`uv sync --locked --no-dev` + import every module in `src/deep_svm/` +
   `uv run --no-dev python run.py --help`).
5. Write `results/<TASK_ID>_result.md` from `results/_TEMPLATE.md` with the
   exact 4 machine-read header lines (`STATUS`, `PROCEED`, `BLOCKED-ON`,
   `SUMMARY`) and pasted gate summary table.
6. Push your branch to `origin`. **Stop.** Do not merge.

## 2. Scope & code standards

- Stay strictly inside your task's allowed files. Out-of-scope observations go
  under **Observations** in your result file.
- Python 3.11 (`.python-version`), `from __future__ import annotations`, full
  type hints, `ruff` (line length 100), clean `pyrefly`, `pytest` coverage for
  all new `src/` logic (no live/uncommitted-data requirements on default path).
- `src/` is imported and tested, never run directly. `scripts/` is run directly,
  never imported.
- Every runtime import must be a direct entry in `[project.dependencies]` (§3.2).
  If `pyproject.toml` changes, commit `uv.lock` in its own reviewable commit or
  clearly noted commit with why.

## 3. Asking the human

Append to `QUESTIONS.md` as `Q-A<nn>` with what it blocks and a **proposed
default** so work does not stall.

## 4. Never negotiable

- Report the truth about `scripts/check.py` and CI. Never delete or skip a
  failing test, widen an `except`, or use `--no-verify`.
- Never commit `.npy`, `.parquet`, `.csv`, `.pt`, `.ckpt`, `.env`, or secrets.
- Never open or price `sealed_inputs`.
- Never merge your own branch or push to `main`.

## 5. Git hygiene

```bash
git fetch origin
git checkout epic/phase-a
git pull --ff-only origin epic/phase-a
git checkout -b phase-a/<TASK_ID>-<short-slug>
```

## 6. Task integration

Kieran approved direct task merges into `epic/phase-a`. Execution agents still
push and stop. Only the orchestrator integrates reviewed execution-agent work.

1. Fetch and review the exact remote task tip, diff, result, gate table and
   runtime-only evidence. Require `PROCEED: YES`. Return defects to the agent.
2. Update the epic with a fast-forward pull. Merge the reviewed SHA locally
   with `git merge --no-ff`. Integrate one branch at a time. Reconcile shared
   status docs and return code conflicts to the execution agent.
3. Run `uv run python scripts/check.py` on the integrated tree before pushing
   the epic. Report the table and any breaking schema changes.
4. Epic pushes do not trigger CI automatically. Run
   `gh workflow run ci.yml --ref epic/phase-a` and verify `check`,
   `runtime-deps` and `secrets` on the pushed SHA. Hold dependent tasks
   until all pass. Confirm the task tip is an ancestor of the remote epic
   before removing the merged task branch locally and remotely.
5. Use a single epic PR into `main`, including schema impact and gate evidence.
   Kieran reviews and merges it. Agents never push to `main` or tag.

Task branches use `phase-a/` as a SIBLING prefix to `epic/phase-a` (never
`epic/phase-a/<task>`). Commit messages explain **why**, not what.
