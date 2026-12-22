# DeepSVM

Can a physics-informed neural operator price a European call under Heston and get its Delta and Gamma
right near the strike? This repository rebuilds [DeepSVM](https://arxiv.org/abs/2512.07162), whose
figures show close-looking price curves beside visibly wrong sensitivities, from the paper and its
figures. The original code and weights are lost.

**v1.0.0 is that model rebuilt, errors included. Do not use it to price options.**

## What v1.0.0 reproduces

It is **faithful with listed exceptions**, on each of three training seeds and at Figure 3 states we had to infer. It
has the paper's unit jump in Delta at the strike, its price and Delta curves, and its peak price error within 13%.
It does not reproduce the original's Gamma next to the strike, its printed Figure 4 residuals, or some of
its residual maps (Figure 4 was compared on one seed only). Settings the paper leaves out were chosen by us.
The [fidelity record](docs/findings/v1_fidelity_2026-12-21.md) lists every exception.

![Price, error, Delta and Gamma around the strike for the original DeepSVM, our rebuild and the true values](docs/findings/figures/b11_fig3_zoom.png)

*Black: the original network, digitized. Red: ours. Grey dashes: the Heston reference. Green dots: payoff + c_b,
one of many wrong functions that the training loss barely penalizes.*

## What is wrong with it

- At the strike it keeps about 9% of the option's time value (0.010 against 0.120, in units of strike).
- Delta jumps by 1 at the strike. The formula forces this before any training.
- Gamma is barely better than guessing zero, and worse than that at the money.
- The cause: the payoff's kink puts a point source into the Heston equation that automatic
  differentiation never sees, so the loss accepts smooth wrong answers. More optimization did not help.
- A Black–Scholes formula with integrated variance and **no training** has average errors 8 to 11 times
  smaller.

## Where the project goes next

v1.y diagnoses these errors one change at a time. v2 changes the network and has to beat the untrained
formulas. The [roadmap](docs/ROADMAP.md) gives steps and pass criteria; Kieran agreed its
decisions on 2026-12-21. [Three seeds](docs/findings/seeds_2026-12.md) give the same picture. A
first repair, a [Black–Scholes base under the network](docs/findings/v2b_production_2026-12.md), prices at the money
correctly and beats its own base on average (one seed; it still breaks price bounds). Its Gamma is only narrowly better than the base's,
and only at the end of training. [Project state](docs/PROJECT_STATE.md) has the current status, and the
[changelog](CHANGELOG.md) says how model versions and tags relate.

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

Trained weights, validation data and labels are not in git, so a fresh clone cannot reproduce the scores
above. It can run the tests, this check and the [small training run](docs/CLI.md).

## Navigate the project

- [Specification](docs/SPEC.md) defines units, records and scoring.
  [Related work](docs/findings/related_work_2026-12.md) is the literature behind the roadmap.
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

## Licence

The code is released under the [MIT licence](LICENSE).
