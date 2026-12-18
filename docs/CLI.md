# Synthetic demo CLI

Only build and show are implemented. Neither computes option prices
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
| `--source` | `demo` | `demo` | Build only. Synthetic observations. |
| `--target` | a name from `config/settings.yaml` | `local` | Resolves the backend. **Names only, never paths.** |
| `--start` | ISO date | see below | Build only. Inclusive start. |
| `--end` | ISO date | see below | Build only. Inclusive end. |
| `--date` | ISO date | — | Build only. Shorthand for `--start X --end X`. |
| `--limit` | int | `10` | (`show` only) rows to print. |

## The window, and why the default is what it is

| Given | Resolves to |
| --- | --- |
| nothing | yesterday → yesterday |
| `--date D` | D → D |
| `--start A --end B` | A → B |
| `--date` **and** `--start`/`--end` | error: pick one form |
| only one of `--start` and `--end` | error: state both ends explicitly |
| `--end` before `--start` | error |

Days are calendar days, including weekends. Invalid config exits with code 2.
Both commands accept `--target local` and `--help`. Only build accepts a window.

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

The same window and configuration give identical rows on repeat. A different
window can overwrite overlapping values because the synthetic counter restarts.
A missing store reads as an empty frame.
