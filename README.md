# deep-svm

deep-svm is a physics-informed deep operator network for O(1) option pricing under the Heston stochastic volatility model (SVM)

<!-- Expand the sentence above into what this repo produces and who consumes it.
     Write this BEFORE the features (REPO_BUILD_GUIDE §9.2): if the quickstart
     below is embarrassing to write, the CLI is wrong. -->

One sentence on what this produces. One on who reads it. One on what it is not.

```
<vendor / source>  raw responses     ->  raw landing (kept as received)
this repo          curated + derived ->  build store (one writer: this repo)
<downstream>       models / pages    ->  read the published serving snapshot
```

## Quickstart

```bash
uv sync
uv run pre-commit install
uv run python scripts/check.py     # the gate: lint, format, types, tests
uv run python run.py build         # synthetic end-to-end, needs no real data
uv run python run.py show
```

Full setup, including installing `uv` and Python on a new machine, is in [`docs/SETUP.md`](docs/SETUP.md).

## Layout

```text
run.py                  THIN entry point: flags -> pipeline.run(cfg)
config/
  settings.yaml         targets, paths, tunables
  domain.yaml           one block per entity — adding the 2nd is config only
src/deep_svm/
  config.py             flags + YAML -> ONE validated Config
  schema.py             CANONICAL / DERIVED / PUBLISHED. Single source of truth.
  sources/              one adapter per input. Parse/rename/type ONLY.
  transforms.py         pure frame -> frame derivation, in one fixed order
  storage/              backend factory + idempotent upsert
  pipeline.py           fetch -> transform -> write
scripts/                run directly, never imported. check.py is the gate.
tests/                  synthetic for mechanics, real fixtures for truth
docs/                   see below
data/                   gitignored working directory
```

`src/` is imported and tested, never run. `scripts/` is run, never imported.
That boundary is what keeps the tested surface small.

## Documents

Operator documents say how to run it and what it produces. Development history
(`docs/campaigns/`, `docs/findings/`, `docs/archive/`) records how it got here,
for the people and agents working on it.

| File | Read it when |
| --- | --- |
| [`AGENTS.md`](AGENTS.md) | You are an agent, or briefing one. Start here. |
| [`docs/REPO_BUILD_GUIDE.md`](docs/REPO_BUILD_GUIDE.md) | The standard. Cited by section number throughout the code. |
| [`docs/SETUP.md`](docs/SETUP.md) | Clone to green tests on a new machine. |
| [`docs/SPEC.md`](docs/SPEC.md) | The canonical schema and the design decisions behind it. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | How data moves and where the boundaries are. |
| [`docs/CLI.md`](docs/CLI.md) | Every flag, the validity matrix, worked examples. |
| [`docs/PROJECT_STATE.md`](docs/PROJECT_STATE.md) | Current status and the next action. |
| [`docs/campaigns/`](docs/campaigns/) | Large pieces of work, one directory each. |
| [`docs/findings/`](docs/findings/) | One document per investigation. |

## Working on this

```bash
git checkout -b <slug>/<TASK_ID>-<short-slug>   # off epic/<slug>
# ... edit, commit at milestones ...
uv run python scripts/check.py
git push -u origin HEAD          # then open a PR; CI must pass to merge
```

Versioning: bump `version` in `pyproject.toml`, add a `CHANGELOG.md` entry, merge,
then tag `main` as `v<version>` and push the tag. See `AGENTS.md` → Versions.

Never commit: `.env`, credentials, `*.duckdb`, `*.parquet`, `*.csv`. All are
gitignored — do not `git add -f` around it.

Generated from `kml-repo-template`. Pull later
template improvements with `uvx copier update` from a clean working tree.
