## What changed and why

<!-- Two or three sentences. What moved, in which files, and why that shape.
     A PR whose description is only a file list is a PR nobody can review. -->

## Verification

```text
<!-- Paste the summary table from: uv run python scripts/check.py -->
```

- [ ] `uv run python scripts/check.py` passes locally
- [ ] New logic in `src/` has a test in `tests/`
- [ ] If a parser was touched: format-variance tests added (§7.2)
- [ ] `docs/PROJECT_STATE.md` updated with the state and the next action
- [ ] Docs updated where behaviour changed (README / CLI / ARCHITECTURE / SPEC)
- [ ] `uv.lock` committed in the same commit as any `pyproject.toml` change

## Schema impact

- [ ] No change to `schema.py`
- [ ] Changed `CANONICAL`, `DERIVED` or `KEY` — **this is a breaking change for
      every downstream consumer.** List them here and say who was told.

## What was ruled out

<!-- A hypothesis eliminated is worth as much as one confirmed. If you tried an
     approach and rejected it, say which and why, so the next person does not
     re-reason it. -->

## Open items / unverified assumptions

<!-- Anything you are not certain of. "None" is a fine answer; silence is not. -->
