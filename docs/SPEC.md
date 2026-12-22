# DeepSVM research specification

**Status · 21 December 2026.** The paper defines the historical v1.0.0
model. The package implements the numerical records, Fourier and QuantLib
reference estimates, bulk labels, frozen validation loading, the model and its
training, and sliced comparisons. [Project state](PROJECT_STATE.md) says what has been run.

## 1. Purpose and audience

Researchers need to tell whether a change improves European call prices and
spot sensitivities under Heston. A comparison needs identical queries, a
reference with measured numerical uncertainty and a record of failures.
An optimizer's final loss answers a different question.

## 2. Physical conventions

Use the final report, Table I and Eqs. 1–10, 15–16. With no dividends, spot S
has risk-neutral drift rS and diffusion √ν S. Variance ν mean reverts at speed
κ to θ with diffusion σ√ν. The Brownian drivers have correlation ρ. Time is
in years, rates are annual fractions and ν and θ are variances.

| Input order | Inclusive paper ranges |
| --- | --- |
| Branch κ, θ, σ, ρ, r | [0.5,3], [0.01,0.20], [0.1,1], [−0.95,−0.05], [0,0.08] |
| Trunk x, ν, τ | [−2,2], [0.01,0.40], [0,1] |

Use x = log(S/K), τ = T−t, K > 0 and u = V/K. Training draws additionally
require 2κθ > σ². Equality fails the strict filter. Keep out-of-box and
Feller flags independent. Never clip an extrapolation point.

For physical coordinates the residual is u_τ − N[u], where

    N[u] = (r−ν/2)u_x + ρσν u_xν + (σ²ν/2)u_νν
           + (ν/2)u_xx + κ(θ−ν)u_ν − ru.

At expiry u = max(exp(x)−1,0). At positive time check
max(exp(x)−exp(−rτ),0) ≤ u ≤ exp(x), 0 ≤ Delta ≤ 1 and convexity in spot.
Finite training boundaries approximate the asymptotes. Never substitute those
approximations for reference prices at x = ±2.

## 3. Sources and identity

The [archive audit](findings/record_2026-12-18.md) records checksums and
conflicts. The [plan](deepsvm-research-plan.md) transcribes the following
samples. Preserve the printed labels even when several cases share parameters.

| Input | Keys and columns as transcribed | Evidence and limitations |
| --- | --- | --- |
| Report Fig. 3, plan A7 | Column, κ, θ, σ, ρ, r, 2κθ−σ² | 3 distinct columns, 1 passes Feller. Rounded. K, ν and τ absent. |
| Report Fig. 4, plan A8 | Panel, Fixed input, Printed MSE | 6 distinct panels, 3 time and 3 parameter slices. Aggregates only. |
| Slide 8, plan §4 | ID, Scenario, κ, θ, σ, ρ, r, 2κθ−σ² | 10 distinct IDs, 2 pass Feller. No state grid or prices. |

The margin is derived in the plan. Neither the plots nor their annotations
supply pointwise labels. New draws and numerical solutions must be versioned
separately. The reference commands run with the committed cases and manifests.

## 4. Canonical schema

[Schema code](../src/deep_svm/schema.py) defines the Polars column types and identity.

One query per (suite_hash, point_id). A suite manifest hashes the ordered
input array, generation recipe and split. One result per (suite_hash,
point_id, engine_hash). The engine manifest identifies the solver, code
revision, precision, settings and dependencies. For a model it also records
the seed, configuration and checkpoint hashes. No joins on rounded floats.

| Columns | Type per column | Origin and rule |
| --- | --- | --- |
| suite_hash, point_id, split, case_id | Utf8 | Generator. Stable ID within suite, split role and grid or source case |
| kappa, theta, sigma, rho, r | Float64 | Generator in branch order |
| x, nu, tau, strike | Float64 | Generator in physical units, strike in price units |
| spot, feller_margin | Float64 | Derived K exp(x), 2κθ−σ² |
| in_box, passes_feller | Boolean | Derived by §2 independently |
| engine_hash, provenance | Utf8 | Engine manifest and source identifier |
| u, delta, k_gamma | Float64 | Engine outputs in §5 units |
| u_status, delta_status, k_gamma_status | Utf8 | Per output, accepted, unresolved, undefined or failed |
| u_floor, delta_floor, k_gamma_floor | Float64 | Empirical absolute uncertainties from refinement and independent comparisons |
| reason | Utf8 | Explanation required when any output is unresolved, undefined or failed |

Keys and physical inputs are required. An accepted output has a finite
value and a documented nonnegative floor. An unresolved output retains its finite raw estimate and carries a null floor. Undefined and failed outputs
carry typed null values and floors. The expiry kink has undefined Delta and
KΓ. Other results in that row remain independently eligible.

Conformance normalizes header case and whitespace, accepts native numerics
and numeric strings, and ignores wholly blank container rows. It validates
supplied physical derivations before regenerating them. Failures preserve
their key and reason. Reordering rows has no effect on keyed comparisons.

#### Observed fixture at dd8923d

[P01](findings/reference_2026-12-18.md) generated
[reference.json](../tests/fixtures/reference.json) from
[nine explicit cases](../config/reference.yaml). Its top-level objects are
`suite` (ordered queries, units, split and recipe), `engine` (method, levels,
script and lock digests) and `rows` (one result per query). Each row has
all 29 columns above plus `refinements` (ordered list of
objects with Float64 u, delta and k_gamma). Seven fourier rows each have
three earlier estimates. Two payoff rows have empty lists. Final values
are in the named columns. No aggregate reduction is applied.

Both key counts are nine. Seven rows are in the paper box, eight pass
strict Feller and six satisfy both. Seven are positive-time and two at
expiry. All nine u values and eight values of each Greek are unresolved.
Both derivatives at the expiry strike are undefined and null. No failures,
no accepted values and 27 null floors. The production adapter assigns Float64
even when all floor values are null. The fixture has no failed-row example,
independent solver, absolute error bounds, raw physical V or Gamma,
model metadata, training data or sealed evaluation outcomes. Under numerical
failure this small probe aborts before publishing a replacement fixture.
The production schema tests failed rows independently of this recorded sample.

Recheck the counts from the repository root with

```bash
uv run --locked python - <<'PY'
from collections import Counter
from pathlib import Path
import json
rows = json.loads(Path("tests/fixtures/reference.json").read_text())["rows"]
assert len(rows) == 9 and all(len(r) == 30 for r in rows)
assert len({(r["suite_hash"], r["point_id"]) for r in rows}) == 9
assert len({(r["suite_hash"], r["point_id"], r["engine_hash"]) for r in rows}) == 9
assert sum(r["in_box"] and r["passes_feller"] for r in rows) == 6
for name in ("u", "delta", "k_gamma"):
    counts = Counter(r[name + "_status"] for r in rows)
    assert counts == ({"unresolved": 9} if name == "u" else {"unresolved": 8, "undefined": 1})
    assert all(r[name + "_floor"] is None for r in rows)
    print(name, dict(counts))
PY
```

## 5. Transforms and metrics

Recover V = Ku, Delta = exp(−x)u_x and KΓ = exp(−2x)(u_xx−u_x).
Physical Gamma is KΓ/K. Differentiate before any reporting scale changes.
Check joint rescaling of S and K. A factor of K can disappear in tests at K=1.

For each output and slice, join one-to-one and compute d = candidate − reference.
Report mean |d|, √mean(d²), nearest-rank p95 of |d| (rank ceil(0.95 n)),
max |d| and its point ID (lexicographically first on ties). Give requested,
eligible, scored, failed, unresolved and undefined counts. Empty slices have
no score. Fail comparisons on duplicate/missing IDs or nonfinite predictions
on eligible rows. Preserve signed errors keyed by suite and point. Each scored
suite, split and case uses one reference engine. Avoid division by near-zero
prices.

Keep independent validation, sealed test, dense strike diagnostics, historical
cases and extrapolation separate. Use equal weight per point within each stated
grid. Report |x| ≤ 0.05 and its complement, τ ≤ 0.05 at positive time,
ν ≤ 0.04, ν ≥ 0.30 and the two domain flags. Slices may overlap. Score expiry
separately. At the exact nonsmooth strike retain price and one-sided tests,
exclude undefined derivatives from smooth comparisons and show counts.
Report minimum Gamma and KΓ, negative frequency and maximum magnitude, Delta
violations, price bounds and decreasing or nonconvex spot-grid segments. Use
adjacent divided differences in S/K at fixed branch, variance, maturity and
strike. Skip differences across missing candidate prices. Keep residual MSE,
tails, boundary and payoff errors separate from reference errors.

## 6. Storage and reproducibility

Research artifacts use immutable manifests and arrays under ignored
`data/`. The P03 validation loader verifies the suite identity, file sizes,
SHA-256 hashes, shapes and dtypes against the tracked freeze. Stable point IDs
encode the grid and array indices. Public historical grids retain their printed
scenario IDs. Commit small reviewable JSON fixtures and findings. The sealed
evaluation is handled in Phase D.

## 7. Layout, config and CLI

```text
run.py
config/            domain, settings, reference, convergence, evaluation,
                   training_smoke, baseline_*, pilot_*
src/deep_svm/
  __init__.py  py.typed  config.py  schema.py  transforms.py  pipeline.py
  reference.py  batch.py  adi.py  audit.py  labels.py  labeling.py
  frozen.py  scorecard.py  model.py  pde.py  sampling.py  plotting.py
  preflight.py  provenance.py
  train/{loop,rar,schedule,seeds,checkpoint,evaluate}.py
scripts/           check.py, probe_*.py and the Mac and Colab drivers
tests/{fixtures/,conftest.py,test_*.py}
docs/{campaigns/,findings/,original-paper/ (local only),*.md}
data/
```

[CLI](CLI.md) owns the command table and examples. [Architecture](ARCHITECTURE.md)
describes the package data flow. The [Phase 0 discovery probe](../scripts/probe_reference.py)
wrote the fixture in §4. Its `--replay` mode checks the lockfile hash, so it
runs only with the lockfile of commit `482c465` and stops with an error on a
later checkout.

## 8. Delivery and non-goals

The order of work is set by model version. Step numbers from v1.y on, their pass
criteria and the v1/v2 boundary are proposals in the [roadmap](ROADMAP.md)
until `Q-B04` is answered. The [research plan](deepsvm-research-plan.md) is the
record of the earlier plan.

1. Done: [Phase 0](campaigns/2026-12-phase0/README.md) (reference checks and frozen
   suites) and Gate A (derivative tests and a restartable smoke run).
2. v1.0.0: the paper model rebuilt with its errors (run R), with run B as the
   corrected-sampling comparison. Pilot seed 17 before 29 and 43. Gate B of the
   research plan closes Phase B.
3. v1.y: diagnose the errors one change at a time.
4. v2: change the learned map. Lock candidates and the price margin before the
   sealed evaluation. Reprice synthetic calibration fits independently. No live
   trading or market accuracy claims.

No exact recovery of missing weights, tuning to printed losses, or requirement
to reproduce the slide model. The [changelog header](../CHANGELOG.md) says how
model versions relate to git tags.

## 9. Tests and open items

Require the [local gate](SETUP.md), CI, exact fixture counts, parser equivalence
across encodings, invalid-input rejection, determinism, idempotency and explained
differences. Numerical checks and stopping conditions live in the
[acceptance contract](campaigns/2026-12-phase0/01_TARGET_STATE.md).

| Probe | Evidence needed before proceeding |
| --- | --- |
| P-01 | Recorded sample and exact key counts verified by the canonical schema tests. |
| P-02 | Provisional ordinary precision adopted in Q-02. Keep unresolved stress outputs visible. |
| P-03 | Validation and diagnostics frozen. The production loader verifies public inputs against the freeze. |

Open decisions and their defaults: [Phase B](campaigns/2026-12-phase-b/QUESTIONS.md), and `Q-A02` in
[Phase A](campaigns/2026-12-phase-a/QUESTIONS.md).
