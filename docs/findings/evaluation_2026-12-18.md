# Evaluation freeze, diagnostics and validation replay

- **Date** 18 December 2026
- **Scope** P03 discovery (`config/evaluation.yaml`, `scripts/probe_evaluation.py`), [SPEC §5](../SPEC.md#5-transforms-and-metrics), plan §4 and A1, A4, A7–A8
- **Status** Frozen and verified. Sealed test inputs remain unopened for reference pricing.

## Symptom / Question

Before any neural operator training or model selection begins, Phase 0 must establish
whether the planned validation, sealed-test and historical diagnostic suites can be
generated deterministically at feasible local cost, verified for zero cross-split
overlap on actual physical arrays, and scored/replayed with reconciled IDs and
status counts while keeping sealed outcomes closed.

## Method and departures from A4

`scripts/probe_evaluation.py` validates `config/evaluation.yaml` with Pydantic and
writes immutable little-endian IEEE binary64 / int64 `.npy` arrays plus canonical
SHA-256 manifests under ignored `data/`.

- **Validation and sealed test splits.** Each split draws 256 Feller-accepted
  5D branch vectors `(kappa, theta, sigma, rho, r)` from a scrambled 5D Sobol
  prefix of length $2^{11} = 2048$ (`bits=30`, distinct seeds 4817 and 4931),
  retaining only rows with $2\kappa\theta > \sigma^2$ (strict inequality) and
  recording exact 0-based stream offsets. Each split pairs its 256 branches with
  16 `(nu, tau)` state pairs per branch drawn from a separate 2D scrambled Sobol
  stream of length $2^{12} = 4096$ (distinct seeds 4819 and 4933), mapped to
  $\nu \in [0.01, 0.40]$ and $\tau \in (0, 1]$. Each `(branch, state)` pair is
  expanded over:
  - `headline`: 101 log-moneyness nodes `np.arange(-50, 51) / 25` ($\in [-2, 2]$,
    exact $x = 0$, step $0.04$), giving $256 \times 16 \times 101 = 413{,}696$ points.
  - `dense_strike`: `np.unique` union of `np.arange(-50, 51) / 1000` ($\in [-0.05, 0.05]$)
    with `0.0` and all six A1 shrinking strike offsets $\pm 10^{-2}, \dots, \pm 10^{-7}$
    (109 unique nodes), giving $256 \times 16 \times 109 = 446{,}464$ points.
- **Explicit departures from plan A4.**
  1. *Factorized 5D + 2D Sobol streams instead of joint 8D Sobol.* Plan A4 proposed
     an 8D Sobol stream with row-level Feller rejection. Because the evaluation
     design pairs 256 accepted parameter vectors with 16 states each on a shared
     deterministic $x$ grid, `probe_evaluation.py` uses a 5D scrambled Sobol stream
     for branch parameters (with Feller rejection and recorded offsets) and a
     separate 2D scrambled Sobol stream for `(nu, tau)` states. This preserves exact
     power-of-two balance on the 4,096 `(nu, tau)` state pairs while keeping
     branch and state seeds independent and auditable.
  2. *Factorized Figure 4 storage.* Plan A8 specifies $201 \times 81$ spatial
     grids averaged over 256/512 parameter draws (top row) or 101/201 times (bottom
     row). Rather than materializing tens of millions of repeated coordinates on
     disk before any model exists, `diagnostics/` stores the exact realized factor
     arrays (`figure4_x`, `figure4_x_centers`, `figure4_exact_atm`, `figure4_nu`,
     `figure4_nu_centers`, `figure4_in_box_nu`, `figure4_in_box_nu_centers`,
     `figure4_top_fixed_times`, `figure4_top_filtered`, `figure4_top_filtered_offsets`,
     `figure4_top_unfiltered`, `figure4_bottom_branches`, `figure4_bottom_times`,
     `figure4_bottom_times_doubled`) with hashes and metadata in `P03_manifest.json`.
  3. *Assumed fallback state for historical diagnostics.* Slide 8 (10 cases, only
     IDs 3 and 10 pass Feller) and Figure 3 (3 cases, only column 3 passes Feller)
     are evaluated on the 401-point $x \in [-2, 2]$ grid and on the 12 A1 shrinking
     strike offsets using the A7 fallback $(K, \nu, \tau) = (1.0, 0.04, 0.25)$
     (open question Q-01). Additional diagnostic arrays preserve strike scaling
     (`figure3_scale.npy` at $K = 7.0$) and expiry payoff checks (`expiry.npy` at
     $\tau = 0$).
- **Validation reference measurement.** Three input-only state windows (`ordinary`,
  `short`, `high-variance`) select five `validation` headline IDs without touching
  `sealed_inputs` or inspecting any outputs. `measure-reference` invokes the
  unchanged P02 CLI (`scripts/probe_convergence.py`) inside a temporary scratch
  workspace populated with the locked P02/P01 files and records its output under
  `data/p03_frozen/validation/reference/`.

## Evidence

Measured at commit `11b7b0b` (`config/evaluation.yaml` SHA-256
`f938f73a...`, `scripts/probe_evaluation.py` SHA-256 `a9f14352...`,
`uv.lock` SHA-256 `93943a53...`, Python 3.11.15, NumPy 2.4.3, SciPy 1.17.1,
QuantLib 1.44.1, macOS arm64).

### Generation cost, sizes and split counts

| Stage | Command | Wall time | Disk size | Headline pts / split | Dense-strike pts / split | Shared branches / pts |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Pilot (`8×16`) | `uv run --locked python scripts/probe_evaluation.py pilot --store data/p03_pilot` | 0.035 s | 3.7 MB | 12,928 | 13,952 | 0 / 0 |
| Frozen (`256×16` + diag) | `uv run --locked python scripts/probe_evaluation.py freeze --store data/p03_frozen --write-evidence` | 0.195 s | 119 MB | 413,696 | 446,464 | 0 / 0 |
| Restore verify | `uv run --locked python scripts/probe_evaluation.py freeze --store data/p03_verify` | 0.197 s | 119 MB | 413,696 | 446,464 | 0 / 0 |

Per-directory frozen storage: `validation/` 59 MB, `sealed_inputs/` 59 MB,
`diagnostics/` 496 KB (20 `.npy` files). Tracked JSON manifests:
`P03_manifest.json` (10 KB) and `P03_validation.json` (16 KB).

| Split | Branch seed | Branch offsets considered | Accepted / rejected | Acceptance rate | State seed | Suite SHA-256 prefix |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `validation` | 4817 | `[0, 488)` | 256 / 232 | 0.5246 | 4819 | `ea6d2a4a942d8797` |
| `sealed_inputs` | 4931 | `[0, 507)` | 256 / 251 | 0.5049 | 4933 | `81852ebb1be800f2` |
| `figure4` top filtered | 4993 | `[0, 985)` | 512 / 473 | 0.5198 | — | — |

### Validation reference measurement and replay

`uv run --locked python scripts/probe_evaluation.py measure-reference --store data/p03_frozen`
completed in **21.95 s** across 5 validation IDs (~4.4 s/point for full P02
Fourier + QuantLib + PDE convergence sweeps) and passed all P02 controls (expiry,
deterministic variance limit, strike scaling, injected unit fault).

| Point ID | Window | `u` status (floor) | `delta` status (floor) | `k_gamma` status (floor) |
| --- | --- | --- | --- | --- |
| `validation-headline-v000-s13-x045` | ordinary ($x=-0.20$) | accepted (`7.276e-5`) | accepted (`5.562e-4`) | accepted (`7.668e-3`) |
| `validation-headline-v000-s13-x050` | ordinary ($x=0.00$) | accepted (`1.144e-5`) | accepted (`5.535e-5`) | accepted (`4.597e-3`) |
| `validation-headline-v000-s13-x055` | ordinary ($x=+0.20$) | accepted (`6.803e-6`) | accepted (`8.440e-5`) | accepted (`7.514e-4`) |
| `validation-headline-v001-s00-x049` | high-variance ($x=-0.04$) | accepted (`2.107e-6`) | accepted (`3.340e-5`) | accepted (`2.847e-4`) |
| `validation-headline-v008-s01-x051` | short ($x=+0.04$) | unresolved (`null`) | unresolved (`null`) | unresolved (`null`) |

Replaying from saved arrays (`uv run --locked python scripts/probe_evaluation.py replay --store data/p03_frozen`)
matched `P03_validation.json` byte-identically as canonical JSON. All 413,696
validation headline IDs reconciled (`eligible=4`, `scored=4`, `unrun=413691`,
`unresolved=413692`, `failed=0`, `undefined=0`), and empty slices (`expiry`,
`fails_feller`, `out_of_box`) returned `null` metrics.

| Headline output (4 scored) | MAE | RMSE | p95 | Max (`point_id`) |
| --- | ---: | ---: | ---: | --- |
| `u` (QuantLib vs Fourier) | `6.288e-17` | `9.546e-17` | `1.821e-16` | `1.821e-16` (`v000-s13-x045`) |
| `delta` (PDE vs Fourier) | `6.289e-5` | `9.910e-5` | `1.951e-4` | `1.951e-4` (`v000-s13-x045`) |
| `k_gamma` (PDE vs Fourier) | `9.935e-4` | `1.294e-3` | `2.106e-3` | `2.106e-3` (`v000-s13-x045`) |

`self-test` verified hand-computable MAE/RMSE/nearest-rank p95/max, lexicographic
tie-breaking (`"a"` over `"z"`), status reconciliation across accepted/failed/unresolved/undefined/unrun,
empty slices (`None` metrics), and explicit `ValueError` rejection of duplicate,
missing, unexpected IDs, `None`, `NaN`, and `+inf` predictions on eligible rows.

## What this rules out

| Hypothesis | Evidence against |
| --- | --- |
| Freezing the full A4 evaluation splits is too slow or large for local deterministic regeneration | Full `256×16` validation + sealed test + 20 diagnostic `.npy` files generated in 0.195 s (119 MB) and re-verified byte-identically in 0.197 s. |
| Running the full P02 three-engine convergence suite on all 413,696 validation points is feasible on one CPU | 5 validation points took 21.95 s (~4.4 s/point); full 413,696-point P02 PDE sweeps would take ~21 CPU-days, so dense validation/test labels will need the Fourier engine (with spot/PDE audit subsamples) rather than full-grid PDE solves. |
| Scrambled Sobol splits could collide across validation and sealed test | Direct array uniqueness check over the 512 realized branch rows verified `shared_branches = 0` and `shared_physical_points = 0`. |
| Short-maturity validation queries automatically pass P02 budgets when Feller holds | `validation-headline-v008-s01-x051` passes Feller and lies in-box, yet all three outputs (`u`, `delta`, `k_gamma`) remained `unresolved` under P02's spatial refinement budgets, consistent with P02's short-maturity stress finding. |
| Validation replay requires opening sealed test arrays | `load_validation()` and `replay()` read only `store/validation/` and `P03_manifest.json`; `sealed_inputs/` is never opened after `freeze`. |

## Storage and restore procedure

Arrays live under gitignored `data/<store>/` with `0700` directory permissions and
never enter Git. Only `config/evaluation.yaml`, `scripts/probe_evaluation.py`,
`docs/campaigns/2026-12-phase0/results/P03_manifest.json`, and
`docs/campaigns/2026-12-phase0/results/P03_validation.json` are tracked.

To regenerate and verify the exact frozen arrays on a clean checkout:

```bash
uv sync --locked --no-dev
uv run --locked --no-dev python scripts/probe_evaluation.py self-test
uv run --locked --no-dev python scripts/probe_evaluation.py freeze --store data/p03_frozen
```

Without `--write-evidence`, `freeze` regenerates every `.npy` file and fails
loudly if the resulting canonical manifest differs by a single bit from tracked
`P03_manifest.json`. To re-run the isolated validation reference measurement and
verify replay (without opening `sealed_inputs`):

```bash
uv run --locked --no-dev python scripts/probe_evaluation.py measure-reference --store data/p03_frozen
uv run --locked --no-dev python scripts/probe_evaluation.py replay --store data/p03_frozen
```

Keep `data/p03_frozen/sealed_inputs/` closed to all model selection, tuning and
hyperparameter work until Phase D's single locked evaluation.

## Open

- **Reference label generation strategy at scale.** Full P02 three-engine sweeps
  are ~4.4 s/point; before Phase B training/evaluation, decide the reference
  labeling strategy for the 413,696 validation points (e.g., vectorized Fourier
  with independent QuantLib + PDE audit subsamples and unresolved flags for
  short-maturity / wing regimes).
- **Short-maturity PDE resolution.** As in P02, short-maturity validation point
  `v008-s01-x051` remained unresolved under the P02 PDE spatial schedule.
- **Open questions Q-01 and Q-02** remain unchanged (Figure 3 missing state
  assumptions; final Greek precision budgets).
