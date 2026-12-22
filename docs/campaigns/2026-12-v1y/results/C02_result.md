STATUS: GREEN
PROCEED: YES
BLOCKED-ON: NONE
SUMMARY: integrated_variance base, baseline_b_iv config and tests; old bases bit-identical; CPU only, no CUDA run.

# C02 — Integrated-variance base (roadmap v1.4)

| | |
| --- | --- |
| **Branch** | `v1y/C02-integrated-variance` |
| **Agent / date** | Claude Opus 5.6, 2026-12-22 |
| **Wall clock** | under 1 h (budget: 3 h) |
| **Commits** | 2 |

## 1. What was done

`model.base: integrated_variance` prices Black–Scholes at w = θτ − (ν − θ)·expm1(−κτ)/κ under the signed τ·(b·t)
head. It reuses the existing double-where, so τ = 0 returns the payoff and no NaN reaches a gradient. The
`black_scholes` function was left alone rather than shared: regrouping d₁ would change its last bits.

## 2. Deliverables

- [x] **1. Base.** Exact payoff at τ = 0, values and derivatives finite there. Other bases and fingerprints unchanged.
- [x] **2. `config/baseline_b_iv.yaml`.** Parsed YAML differs from `baseline_b_bs.yaml` only in `model.base`. Seed 17.
- [x] **3. Tests.** `tests/test_integrated_variance.py` (new); the generic checks in `tests/test_model_bases.py` now
  also run on this base. Its pinned set of base names gained the new name; nothing was loosened.
- [x] **4. Cost.** Section 4, PILOT.
- [x] **5. Docs.** `CHANGELOG.md`, `docs/CLI.md`, `docs/ARCHITECTURE.md`. `docs/SPEC.md` does not list bases.

## 3. The gate

```text
PASS  lockfile        0.0s
PASS  ruff lint       0.0s
PASS  ruff format     0.0s
PASS  pyrefly         0.7s
PASS  pytest        100.4s
All gates passed.
```

339 passed, 3 deselected (`live`, `needs_data`). Run on the code commit; only this file was added afterwards.

## 4. Measurements

**All on CPU, float64, M1 Max.** Maximum absolute error against `reference.deterministic`, 4,000 random paper-box
rows per line. "Strip" is |x| ≤ 6√(ντ). The last column uses 20,000 rows: residual minus
(−ρσν·u_xν − (σ²ν/2)·u_νν).

| τ | x | Price | Delta | KΓ | Residual identity |
|---|---|---|---|---|---|
| uniform on [0, 1] | full box | 1.8e-15 | 1.7e-15 | 2.0e-14 | 1.7e-14 |
| 1e-3 | full box | 1.8e-15 | 9.8e-15 | 7.9e-13 | 6.4e-14 |
| 1e-3 | strip | 5.6e-16 | 3.8e-14 | 6.5e-12 | 8.5e-14 |
| 1e-6 | strip | 4.4e-16 | 1.1e-12 | 5.6e-9 | 7.7e-11 |
| 1e-10 | strip | 3.3e-16 | 6.5e-11 | 7.6e-5 | 1.0e-6 |

Greek errors grow as roundoff/√w and roundoff/w, as autodiff must; KΓ itself grows as 1/√w, so at τ = 1e-10
the error relative to 1 + KΓ is 1.2e-8. The committed tests use tolerances that scale the same way.

| Check | Result |
|---|---|
| At σ = 0, against the Fourier pricer (12 rows, τ ≥ 0.05) | below 1e-11 for price, Delta, KΓ |
| Residual at σ = 0 | roundoff, same size as the identity column |
| ν = θ against `black_scholes`, 20,000 rows | 4.4e-16 |
| w ≥ min(ν, θ)·τ | holds on every row and box corner tried |
| u and all derivatives finite | τ = 0 and τ from 1e-200 up. At 1e-300 u_xν and u_νν are not finite, as for `black_scholes` |
| Resume from mid-Adam and mid-L-BFGS | bit-identical |
| `jump-check` on the trained checkpoint | target 0; within its mean-value bound on all rows |

**Other bases, old code (`c232688`) against new, same machine.** For `eq10`, `payoff_signed`, `smooth_payoff`
(0.1, 0.3) and `black_scholes`, SHA-256 hashes are equal for the base, u and all derivatives (20,000 rows including
τ = 0 and x = 0), the loss parts, the parameter gradients, and every tensor in the final checkpoint of a short
Adam + RAR + L-BFGS run. All 14 older training configs hash the same under both; the new test pins them.
`baseline_b_iv` is `92dd521b5b0dcddb…`.

**The tests catch the faults they are for.** Dropping `expm1` fails 2 tests, dropping the double-where fails 4,
and using w = ντ fails 21.

**Cost (PILOT).** One full-width closure (128 × 4) on 20,480 interior + 4,096 ATM + 4,096 boundary rows, chunk
2,048, 4 threads, 16 interleaved pairs on a shared machine: median 1.42 s against 1.43 s for `black_scholes`.
Paired ratio: median 0.988, quartiles 0.971–1.010. No measurable difference.

## 5. What was ruled out

Rewriting `black_scholes` to call the total-variance function: last-bit changes would break bit-identical
resume and re-evaluation of V2-B checkpoints.

## 6. Caveats

- **No CUDA run.** The base uses `sqrt`, `exp`, `expm1`, `ndtr` and `where`, all already used by the `black_scholes`
  model that trained on the A100 in deterministic mode. GPU cost and determinism of this base are unmeasured.
- The base needs κ > 0. The paper box has κ ≥ 0.5; κ = 0 would divide by zero.

## 7. Observations

The Colab drivers' `TAG` still names a tag without this config. The v1.4 run needs a new pin.

## 8. Questions raised

NONE

## 9. Commits

```text
96c2227  Add the integrated-variance base so v1.4 starts from the better formula
(next)   Record C02's evidence
```

## 10. Files changed

```text
CHANGELOG.md, config/baseline_b_iv.yaml, docs/ARCHITECTURE.md, docs/CLI.md, src/deep_svm/config.py,
src/deep_svm/model.py, tests/test_integrated_variance.py, tests/test_model_bases.py, this file
```
