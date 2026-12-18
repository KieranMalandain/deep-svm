# CLI

Every flag, the validity matrix, and a worked example per realistic use case
(REPO_BUILD_GUIDE §6).

```bash
uv run python run.py --help
uv run python run.py build --help
```

## Commands

| Command | What it does |
| --- | --- |
| `build` | Fetch a window, transform it, upsert into the store. |
| `show` | Print the head of the store. Read-only. |

## Flags

| Flag | Values | Default | Meaning |
| --- | --- | --- | --- |
| `--source` | `demo` | `demo` | Which input adapter. |
| `--target` | a name from `config/settings.yaml` | `local` | Resolves the backend. **Names only, never paths.** |
| `--start` | ISO date | see below | Window start, inclusive. |
| `--end` | ISO date | see below | Window end, inclusive. |
| `--date` | ISO date | — | Shorthand for `--start X --end X`. |
| `--limit` | int | `10` | (`show` only) rows to print. |

## The window, and why the default is what it is

| Given | Resolves to |
| --- | --- |
| nothing | yesterday → yesterday |
| `--date D` | D → D |
| `--start A --end B` | A → B |
| `--date` **and** `--start`/`--end` | error: pick one form |
| `--start` without `--end` | error: state both ends explicitly |
| `--end` before `--start` | error |

An omitted window means **one session, not all history**. A default that means
"everything" is one typo away from a full-history pull against a metered vendor
API — which is exactly how this went wrong once before: it worked, it was just
slow, and nobody noticed for weeks (§5.3).

## Worked examples

```bash
# Steady state: yesterday's session into the local store.
uv run python run.py build

# One named session, e.g. re-running a day that failed.
uv run python run.py build --date 2026-09-01

# A backfill window.
uv run python run.py build --start 2026-08-01 --end 2026-08-31

# Inspect what landed.
uv run python run.py show --limit 20
```

Re-running any of these is safe. Writes upsert on the natural key, so the same
command twice leaves the store identical (§7.1).
