# DeepSVM research specification

**Status · 18 December 2026.** The paper defines the historical v1.0.0 model.
The demo in §4 is the only production pipeline. A standalone discovery
probe has exercised the proposed numerical schema with nine queries.
The schema awaits review under [the build guide §2](REPO_BUILD_GUIDE.md).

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
separately. The local archive is unnecessary for running the demo.

## 4. Canonical schema

### Implemented demo (schema version 1)

[Schema code](../src/deep_svm/schema.py) governs the existing store. A fresh
one-day build for 2026-09-01 produced two distinct keys, AAA and BBB for
metric level. This checks plumbing only.

| Column | Polars type | Supplied by | Meaning |
| --- | --- | --- | --- |
| session_date | Date | demo | Inclusive calendar day |
| entity | Utf8 | demo | Enabled code |
| metric | Utf8 | demo | level |
| value | Float64 | demo | 100 plus zero-based row index in this fetch |
| provenance | Utf8 | demo | demo |
| value_rank | Int64 | transform | Descending within day and metric, minimum rank on ties, null stays null |

### Proposed numerical records · P-01 sample

One query per (suite_hash, point_id). A suite manifest hashes the ordered
input array, generation recipe and split. One result per (suite_hash,
point_id, engine_hash). The engine manifest identifies the solver, code
revision, precision, settings and dependencies. For a model it also records
the seed, configuration and checkpoint hashes. No joins on rounded floats.

| Columns | Type per column | Origin and rule |
| --- | --- | --- |
| suite_hash, point_id, split, case_id | Utf8 | Generator. Stable ID within suite, split role and source case |
| kappa, theta, sigma, rho, r | Float64 | Generator in branch order |
| x, nu, tau, strike | Float64 | Generator in physical units, strike in price units |
| spot, feller_margin | Float64 | Derived K exp(x), 2κθ−σ² |
| in_box, passes_feller | Boolean | Derived by §2 independently |
| engine_hash, provenance | Utf8 | Engine manifest and source identifier |
| u, delta, k_gamma | Float64 | Engine outputs in §5 units |
| u_status, delta_status, k_gamma_status | Utf8 | Per output, accepted, unresolved, undefined or failed |
| u_floor, delta_floor, k_gamma_floor | Float64 | Empirical absolute uncertainties from refinement and independent comparisons |

Keys and inputs are required. Retain failed rows with typed nulls for unavailable
values and a reason in the run log. An accepted reference requires a finite value
and documented floor. Preserve raw estimates for unresolved points. Verify types,
units, status counts and uniqueness against actual output before adoption.
No change to the demo contract is authorized by this proposal.

#### Observed fixture at dd8923d

[P01](findings/reference_2026-12-18.md) generated
[reference.json](../tests/fixtures/reference.json) from
[nine explicit cases](../config/reference.yaml). Its top-level objects are
`suite` (ordered queries, units, split and recipe), `engine` (method, levels,
script and lock digests) and `rows` (one result per query). Each row has
all 28 columns above plus `reason` (Utf8) and `refinements` (ordered list of
objects with Float64 u, delta and k_gamma). Seven fourier rows each have
three earlier estimates. Two payoff rows have empty lists. Final values
are in the named columns. No aggregate reduction is applied.

Both key counts are nine. Seven rows are in the paper box, eight pass
strict Feller and six satisfy both. Seven are positive-time and two at
expiry. All nine u values and eight values of each Greek are unresolved.
Both derivatives at the expiry strike are undefined and null. No failures,
no accepted values, 27 null floors. JSON null carries no type information,
so the proposed floor types remain unverified. The fixture has no failed-row
example, independent solver, absolute error bounds, raw physical V or Gamma,
model metadata, training data or sealed evaluation outcomes. Under numerical
failure this small probe aborts before publishing a replacement fixture.
The full comparison still needs the failed-row retention policy above.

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
on eligible rows. Preserve signed errors. Avoid division by near-zero prices.

Keep independent validation, sealed test, dense strike diagnostics, historical
cases and extrapolation separate. Use equal weight per point within each stated
grid. Report |x| ≤ 0.05 and its complement, τ ≤ 0.05 at positive time,
ν ≤ 0.04, ν ≥ 0.30 and the two domain flags. Slices may overlap. Score expiry
separately. At the exact nonsmooth strike retain price and one-sided tests,
exclude undefined derivatives from smooth comparisons and show counts.
Report minimum Gamma, negative frequency and magnitude, Delta violations,
price bounds and decreasing or nonconvex spot-grid segments. Use divided
differences on unequal spot intervals. Keep residual MSE, tails, boundary
and payoff errors separate from reference errors.

## 6. Storage and reproducibility

Demo writes sorted local Parquet with last incoming row winning on
(session_date, entity, metric). Identical windows repeat exactly. Overlapping
windows can change values because the demo counter restarts. Research artifacts
instead need immutable, hash-checked manifests and arrays under ignored data/,
with repeat generation checked for identical keys and content. Commit small
reviewable JSON fixtures and findings only. Keep sealed outputs inaccessible
to selection and record the single final evaluation.

## 7. Layout, config and CLI

```text
run.py
config/{domain,settings,reference}.yaml
src/deep_svm/
  __init__.py  py.typed  config.py  schema.py  transforms.py  pipeline.py
  sources/{__init__,base,demo}.py
  storage/{__init__,backend,writer}.py
scripts/{README.md,check.py,probe_reference.py}
tests/{fixtures/,conftest.py,test_*.py}
docs/{campaigns/,findings/,original-paper/ (local only),*.md}
data/
```

[CLI](CLI.md) owns the flag table, window validity matrix and examples.
[Architecture](ARCHITECTURE.md) describes how YAML and flags become one
validated Config. The [discovery probe](../scripts/probe_reference.py)
runs separately with `uv run --locked python scripts/probe_reference.py --replay`.

## 8. Delivery and non-goals

1. [Phase 0](campaigns/2026-12-phase0/README.md) produces runnable discovery
   probes, reference checks, fixed suites, config and findings. No training.
2. Complete plan Gate A with physical derivative tests and a restartable
   training smoke run. Run paired R (paper reconstruction) and B (v1.1)
   through Gate B. Change only the x warp. Pilot seed 17 before 29 and 43.
3. Test smooth positive-time bases with a signed-head control before derivative
   losses. Compare paired errors and cost. Label any supervised track separately.
4. Lock candidates and price margin before sealed evaluation. Reprice synthetic
   calibration fits independently. No live trading or market accuracy claims.

No exact recovery of missing weights, tuning to printed losses, or requirement
to reproduce the slide model. The research version names do not create Git tags.

## 9. Tests and open items

Require the [local gate](SETUP.md), CI, exact fixture counts, parser equivalence
across encodings, invalid-input rejection, determinism, idempotency and explained
differences. Numerical checks and stopping conditions live in the
[acceptance contract](campaigns/2026-12-phase0/01_TARGET_STATE.md).

| Probe | Evidence needed before proceeding |
| --- | --- |
| P-01 | Sample and key checks recorded above. Review the schema before feature code. |
| P-02 | Measure price and Greek convergence separately and resolve independent engine disagreements. |
| P-03 | Demonstrate deterministic split hashes, disjoint draws and feasible generation cost before sealing. |

See [open decisions](campaigns/2026-12-phase0/QUESTIONS.md) for defaults.
