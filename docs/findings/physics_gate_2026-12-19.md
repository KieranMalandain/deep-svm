# Physics gate: Eq. 10 jump, operator identities and x warps

**Date:** 19 December 2026
**Scope:** `src/deep_svm/{model,pde,sampling}.py`, `tests/test_{model,pde,sampling}.py`, `pyproject.toml`, `uv.lock` (task A03, branch `phase-a/A03-model-physics`, cut from `d67a5cf`)
**Status:** characterised. All gates pass on RANDOM weights only. Trained weights do not exist yet.

## Symptom

The plan (Appendix A1) predicts, from the formula alone, that the report's ansatz has an exact unit
Delta jump at the strike at every maturity, and (A4) that Eq. 14 puts the LOWEST x density at the
strike. Neither was measured. Before spending GPU time we need to know that the operator code is
right (so a later bad Greek is the model's, not ours) and that the two warps do what the plan says.

## Root cause

u = max(eˣ−1, 0) + τ·Softplus(b·t). The second term is C∞ in x (GELU, Softplus, in-graph linear
scaling). The payoff's x-derivative is 0 for x<0 and eˣ for x>0, so Δ = e⁻ˣ u_x equals

    Δ(x) = 1{x>0} + S(x),   S(x) = e⁻ˣ ∂ₓ[τ Softplus(b·t)]   (smooth)

and Δ(+ε) − Δ(−ε) = 1 + ∫₋ε^ε S′ dx. By the mean value theorem |J(ε) − 1| ≤ 2ε·max|S′|: the smooth
part contributes O(ε), so the error shrinks linearly with ε. Weights never enter the 1; they only
enter S. Autodiff tie convention: `payoff` uses `torch.where(x>0, …)`, so at exactly x=0 the payoff
contributes derivative 0 (Δ=S(0), Γ pointwise only). The kink is excluded from smooth metrics.

## Evidence

Commands (float64, CPU, macOS arm64, torch 2.16.0). Helpers are in `tests/test_pde.py`; the
measurement scripts used are not committed (scope), so the numbers are reproduced by the tests'
assertions, not by a script:

```bash
uv run pytest tests/test_pde.py tests/test_sampling.py tests/test_model.py -q   # 61 passed, ~4 s on a quiet machine
```

### A1 unit Δ-jump on random weights

DeepONet(width 128, p 128), Xavier init, seeds 0–4, 16 random in-box rows each (τ ∈ [0.05, 1]).
Entries are max over the 16 rows of |J(ε) − 1|, J = Δ(+ε) − Δ(−ε), Δ from `pde.greeks`.

| ε | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1e−2 | 5.90e−04 | 3.92e−04 | 8.46e−04 | 9.02e−04 | 9.06e−04 |
| 1e−3 | 5.90e−05 | 3.92e−05 | 8.46e−05 | 9.02e−05 | 9.06e−05 |
| 1e−4 | 5.90e−06 | 3.92e−06 | 8.46e−06 | 9.02e−06 | 9.06e−06 |
| 1e−5 | 5.90e−07 | 3.92e−07 | 8.46e−07 | 9.02e−07 | 9.06e−07 |
| 1e−6 | 5.90e−08 | 3.92e−08 | 8.46e−08 | 9.02e−08 | 9.06e−08 |
| 1e−7 | 5.90e−09 | 3.92e−09 | 8.46e−09 | 9.02e−09 | 9.06e−09 |

Seed 0 raw J ranges from 0.999802669 to 1.000589672 at ε=1e−2 and from 0.999999998 to 1.000000006
at ε=1e−7. Max |S′| over the 9-point grid is ≈0.03 for seed 0. The error is exactly linear in ε
(a factor of 10 per decade) down to 1e−7, so there is no float64 rounding floor in this range.

Tolerance rule asserted (`test_a1_delta_jump_is_one_at_every_scale`): per row,
|J−1| ≤ 2ε·1.05·max|S′| over 9 points in [−ε, ε] + 1e−12. The first term is the mean-value bound
(5 % slack for sampling S′), the second covers rounding of two autodiff Deltas. A looser fixed
tolerance would pass a jump of 0.99; this one cannot. Also asserted: error at ε=1e−7 is < 1e−5
and below the ε=1e−2 error. Because random Xavier weights give small |S′|, the rule is tested
where the bound is tight but it says nothing about trained weights, where |S′| may be large.

### Analytic operator residuals (4096 random in-box rows, float64)

| Identity | max absolute deviation |
| --- | ---: |
| N[1] + r | 0 |
| N[eˣ] | 2.2e−16 |
| N[xν] − (r−ν/2)ν − ρσν − κ(θ−ν)x + rxν | 1.1e−16 |
| N[x²ν²] − closed form (max closed form 2.33) | 4.4e−16 |
| network: max abs(u_xν − u_νx), seeds 0/1/2 (max abs u_xν 0.115/0.102/0.188) | 8.3e−17 / 1.3e−16 / 1.5e−16 |

x²ν² is an addition to the task list: N[1], N[eˣ], N[xν] leave u_xx and u_νν at 0, so it is the
only test that exercises the σ²ν/2 and ν/2 terms. Also tested and passing: N[payoff] = r for x>0 and
0 for x<0 (plan A1), central finite differences of u_x, u_ν, u_τ, u_xx, u_νν, u_xν on the network at
|x| ≥ 0.2 within 1e−5·(1+|value|), boundary targets, loss = P(interior) + B + P(ATM) against an
independent recomputation, and gradient invariance for chunk sizes 1, 7, 13, 40 and 1000 at
rtol 1e−10, in both `backward=True` (per-chunk back-propagation) and `backward=False` (chunked graph, then one backward) modes.

### R versus B warp (200 000 Feller-passing interior points, seed 1, Sobol stream)

| Quantity | R: 2tanh(2(2u−1)) | B: atanh((2u−1)tanh 2) | uniform |
| --- | ---: | ---: | ---: |
| x range | [−1.9281, 1.9281] | [−1.9999, 1.9999] (support [−2, 2]) | [−2, 2] |
| density at x=0 (sampled, \|x\|<0.1) | 0.1248 | 0.5169 | 0.25 |
| analytic density at 0 | 1/8 = 0.1250 | 1/(2 tanh 2) = 0.5187 | 0.25 |
| edge density (1.7 ≤ \|x\| < 1.9) | 0.7191 | 0.0541 | 0.25 |
| centre / edge | 0.174 | 9.56 | 1 |
| Feller acceptance | 0.5179 (386 207 proposals) | same stream, 0.5179 | |

Probability mass per bin of width 0.4 (sampled / exact integral of the analytic density):

| bin | [−2,−1.6) | [−1.6,−1.2) | [−1.2,−0.8) | [−0.8,−0.4) | [−0.4,0) | [0,0.4) | [0.4,0.8) | [0.8,1.2) | [1.2,1.6) | [1.6,2] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R sampled | 0.22526 | 0.10129 | 0.06750 | 0.05530 | 0.05068 | 0.05066 | 0.05521 | 0.06730 | 0.10147 | 0.22532 |
| R exact | 0.22535 | 0.10137 | 0.06737 | 0.05523 | 0.05068 | 0.05068 | 0.05523 | 0.06737 | 0.10137 | 0.22535 |
| B sampled | 0.02198 | 0.04559 | 0.08791 | 0.14728 | 0.19727 | 0.19694 | 0.14738 | 0.08800 | 0.04564 | 0.02201 |
| B exact | 0.02197 | 0.04565 | 0.08797 | 0.14734 | 0.19706 | 0.19706 | 0.14734 | 0.08797 | 0.04565 | 0.02197 |
| uniform | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |

R puts 45 % of its mass in the two outermost bins and none beyond |x| = 1.928, so the finite
boundary at ±2 is never sampled by the interior set. B puts 39 % within |x| < 0.4. Acceptance is
the same for R and B because rejection depends only on the branch columns.

## What this RULES OUT

| Hypothesis | Evidence against |
| --- | --- |
| Eq. 10's Delta jump depends on weights, training or τ | J(ε)−1 = ∫S′ → 0 linearly in ε on 5 random-weight seeds, 16 rows each, down to ε=1e−7 (table above). Trained weights are untested. |
| The physical operator has a sign or index error | N[1], N[eˣ], N[xν], N[x²ν²] hold to ≤ 4.4e−16 through the training code path; mixed partials agree to ≤ 1.5e−16 on the network; FD agrees at ≤1e−5 relative. |
| Gradients depend on batching | Chunk sizes 1…1000 agree with the full batch at rtol 1e−10 in both `backward=True` and chunked `backward=False` modes (both parametrized in `test_gradients_do_not_depend_on_chunk_size`). |
| Eq. 14 (R) clusters at the strike as the report's prose says | Measured density at x=0 is 0.1248, half of uniform (0.25) and 5.8× below its edge density 0.7191. The formula, not the prose, is what R implements. |
| B has coverage gaps near ±2 | Support is the full [−2, 2]; edge-bin mass 0.022 matches the exact 0.02197. |
| Strict Feller rejection removes about half of draws | Acceptance is 0.5179 here and 0.5179–0.5182 for three Sobol seeds at 2¹⁶ proposals, inside the P03 range 0.5049–0.5246. It is a measured property of the joint (κ,θ,σ) box, not a tunable. |
| The payoff alone satisfies the PDE across the strike | N[payoff] = r for x>0 (not 0), tested; only the zero branch for x<0 satisfies it, so a small residual away from the strike does not certify a correct price (plan A1). |

## The fix

Nothing was broken. Review hardening: input order and bounds are pinned to SPEC §2 literals in a test, the sampler shares the model's `BRANCH_NAMES`, and `derivatives(create_graph=False)` now builds no parameter graph (bit-identical results, tested). The additions: `model.py` (Eq. 10, in-graph scaling, float64 default),
`pde.py` (operator, targets, loss, Greeks, chunked gradient accumulation), `sampling.py` (Sobol
joint-Feller draws and warps R, B, uniform, ATM, boundary) and their tests. `torch` is pinned
exactly (`==2.16.0`) so derivative results and checkpoints replay across laptop and Bouchet.

## Open

- A1 with trained weights (plan A1 says repeat). Cheapest: run the same test on the A04 smoke
  checkpoint; expect J→1 but with larger |S′|, so the O(ε) error term may be larger.
- Chunk invariance is tested on CPU float64 only; GPU summation order differs. Measure on Bouchet.
- `torch==2.16.0` on Linux resolves CUDA 13 wheels (`nvidia-*-cu13`, `cuda-toolkit`); Bouchet's
  driver must support CUDA 13 (≥ 580). Unverified here.
- torch `Softplus` switches to linear above its default threshold of 20 (derivative step ≈2e−9): negligible, unchanged.
- At ν→0.01 the reduced operator is stiff; no test here probes the ν boundary (plan A4 says check
  separately).
