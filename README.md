# DeepSVM

Can a physics-informed neural operator price a European call under Heston
and recover its Delta and Gamma near the strike? The original DeepSVM paper
showed similar-looking price curves alongside visibly different sensitivities.
This project rebuilds that experiment from the surviving paper and figures.

**Phase B · Controlled R vs B baseline comparison (in progress).** Gate A is cleared (`v0.2.0`):
the repository prices European calls, holds independently qualified validation labels, and trains
and scores the Eq. 10 model. Phase B trains the R and B baselines. Production runs on a Colab A100
from a pinned pre-release tag. The seed-17 runs are scored: v1.0.0 keeps only about 9% of the option's
time value at the strike, because its loss cannot see the payoff's kink. More seeds are running.
See the [project state](docs/PROJECT_STATE.md) and the [Phase B plan](docs/campaigns/2026-12-phase-b/README.md).
The included nine-case reference command still works with no GPU or data.

## Research order

| Stage | What we need to learn |
| --- | --- |
| [Phase 0](docs/campaigns/2026-12-phase0/README.md) | Where do independent solvers agree on normalized price, Delta and strike-scaled Gamma? Freeze the cases and record where numerical error remains unresolved. |
| v1.0.0 · R | Reconstruct the **final paper** with documented assumptions. Check the predicted jump in Delta at the strike. |
| v1.y | Diagnose the errors one change at a time: sampling (v1.1 · B), then loss and optimizer. The fixed base function is proposed here too, pending Q-B04. |
| v2 | Change the architecture. Proposed bar: also beat untrained closed-form prices. |

The [roadmap](docs/ROADMAP.md) gives the proposed steps, pass criteria and open decisions.

The model names above describe research milestones. Package releases follow
the [changelog](CHANGELOG.md). The December 2025 slides supply secondary
stress cases. Their training loss is outside the v1.0.0 acceptance criteria.

## Run a reference check

With Git and [uv](https://docs.astral.sh/uv/getting-started/installation/),
from the repository root run

```bash
uv sync --locked
uv run pre-commit install
uv run python scripts/check.py
uv run python run.py reference
```

The command evaluates nine physical queries, including the deterministic
limit and strike at expiry. It reports normalized call price, Delta,
strike-scaled Gamma and a QuantLib price cross-check. No market data, GPU
or local PDFs are needed. See the [setup](docs/SETUP.md) and [CLI](docs/CLI.md).

## Navigate the project

- [Project state](docs/PROJECT_STATE.md) gives the next action.
  [Roadmap](docs/ROADMAP.md) gives the path to v2.0.0, and
  [related work](docs/findings/related_work_2026-12.md) the literature behind it.
  [Specification](docs/SPEC.md) defines units, records and scoring.
- [Archive audit](docs/findings/record_2026-12-18.md) explains what the
  surviving evidence establishes. [Research plan](docs/deepsvm-research-plan.md)
  details the experiments and stopping rules.
- [Architecture](docs/ARCHITECTURE.md) maps the thin entry point in run.py,
  config/, the importable package in src/deep_svm/, tests/, executable scripts/
  and local data/. The original archive in docs/original-paper/ stays local.
- Contributors start with [AGENTS.md](AGENTS.md) and the
  [build guide](docs/REPO_BUILD_GUIDE.md). Phase B task
  branches are phase-b/&lt;task-id&gt;-&lt;slug&gt;, cut from epic/phase-b; push and stop, the orchestrator
  merges into the epic and Kieran merges the epic into main.
- [GPU runbook](docs/BOUCHET_HPC.md) covers a Colab A100 and Yale Bouchet; the filename is historical.
