# DeepSVM

Can a physics-informed neural operator price a European call under Heston
and recover its Delta and Gamma near the strike? The original DeepSVM paper
showed similar-looking price curves alongside visibly different sensitivities.
This project rebuilds that experiment from the surviving paper and figures.

**Phase 0 · Establish the reference.** We need to know how accurately we can
compute a price and its derivatives before judging a network. The current code
runs a synthetic data pipeline. No Heston pricer, learned weights, training run
or speed result has been recovered here.

## Research order

| Stage | What we need to learn |
| --- | --- |
| [Phase 0](docs/campaigns/2026-12-phase0/README.md) | Where do independent solvers agree on normalized price, Delta and strike-scaled Gamma? Freeze the cases and record where numerical error remains unresolved. |
| v1.0.0 · R | Reconstruct the **final paper** with documented assumptions. Check the predicted jump in Delta at the strike. |
| v1.1 · B | Change only the sampling formula. Compare the same seeds on the same validation points. |
| v2 | Test smoothing before adding derivative losses. Measure price tradeoffs, cost and synthetic calibration separately. |

The model names above describe research milestones. Package releases follow
the [changelog](CHANGELOG.md). The December 2025 slides supply secondary
stress cases. Their training loss is outside the v1.0.0 acceptance criteria.

## Run the scaffold

With Git and [uv](https://docs.astral.sh/uv/getting-started/installation/),
from the repository root run

```bash
uv sync --locked
uv run pre-commit install
uv run python scripts/check.py
uv run python run.py build --date 2026-09-01
uv run python run.py show
```

A fresh store has two synthetic rows, AAA and BBB, for that day. Repeating
the same build leaves two rows. No market data, GPU or local PDFs are needed.
See [setup](docs/SETUP.md) and the [demo CLI](docs/CLI.md).

## Navigate the project

- [Project state](docs/PROJECT_STATE.md) gives the next action.
  [Specification](docs/SPEC.md) defines units, records and scoring.
- [Archive audit](docs/findings/record_2026-12-18.md) explains what the
  surviving evidence establishes. [Research plan](docs/deepsvm-research-plan.md)
  details the experiments and stopping rules.
- [Architecture](docs/ARCHITECTURE.md) maps the thin entry point in run.py,
  config/, the importable package in src/deep_svm/, tests/, executable scripts/
  and local data/. The original archive in docs/original-paper/ stays local.
- Contributors start with [AGENTS.md](AGENTS.md) and the
  [build guide](docs/REPO_BUILD_GUIDE.md). Branch from epic/phase0 using
  phase0/&lt;task-id&gt;-&lt;slug&gt;. Open a PR back to the epic for human review.
