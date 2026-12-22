# DeepSVM research plan

> **2026-12-21.** The [roadmap](ROADMAP.md) sets a revised order and version numbers from Phase C on (`Q-B04`, agreed 2026-12-21). The text below is unchanged, as the record of what was planned.

**From the original Heston experiments to a validated v1.1 baseline and a smoother v2**

**Decision.** Build one shared pricing and evaluation pipeline. Run a limited reconstruction of the paper alongside a corrected baseline, then move to v2 as soon as the baseline is trustworthy. The final paper defines v1.0.0. The presentation is secondary evidence. Its scenarios are useful stress tests and reproducing its training run is optional.

**Status.** This is a prospective research protocol. The source PDFs survive. The original weights, code, random draws and run logs are unavailable. No new training results are claimed.

## 1. What the project needs to establish

The central question is whether a physics-informed DeepONet can approximate Heston call prices **and their spot sensitivities** reliably across market regimes. The original report shows close-looking price curves alongside visibly distorted Greeks. Its payoff formula predicts a Delta discontinuity even before training. We can test that mechanism directly.

| Question | Clean comparison | Evidence to keep |
|---|---|---|
| How good was the reported approach? | Paper reconstruction against an independent Heston pricer | Price and Greek error by regime, training and held-out residuals |
| Does the sampling error matter? | Same network and budget, change only the x transform | Sampling histograms, paired errors and run time |
| Does the payoff kink explain the Greek pathology? | v1.1 versus a smooth positive-time ansatz | One-sided Delta limits, near-strike Gamma and price errors |
| Does derivative training add value? | Best smooth model with and without derivative loss | Held-out Greek improvement, cost and price tradeoff |
| Does the operator help calibration? | Same synthetic quotes and optimizer with each pricing engine | Time to a given repricing error, failure rate and parameter recovery |

A weak baseline is still a useful result if it is measured correctly. Do not spend the v2 budget trying to force agreement with an old training loss.

## 2. Reconcile the two records

The December 4, 2025 presentation and the final report describe materially different recipes. The documents cannot establish which code produced every plot. Treat each column as a source specification and retain differences in configuration files.

| Setting | Presentation, slides 6–9 and 15 | Report, Table I and §III | Proposed v1.1 |
|---|---|---|---|
| Branch | κ, θ, σ, ρ, r, K | Five inputs in text, six in diagram | Five, restore K in physical outputs |
| Trunk | m, ν, τ | x, ν, τ | x = m = log(S/K), ν, τ |
| Price construction | φ + τα(S−φ) as drawn | φ + τ Softplus(b·t) | Report formula to isolate sampling |
| Initial sampling | Sobol biased toward ATM, short maturity and high variance | Sobol with printed tanh warp | Inverse tanh warp, uniform ν and τ, fixed ATM supplement |
| Interior and boundary batches | 2,048 and 512 | Unspecified | 2,048 and 512 during Adam |
| Adam | 10,000 steps, 10⁻⁴ | Same start, halve every 2,000 | Continuous report decay |
| Refinement | Every 500 steps, 50,000 candidates | Same | Same |
| Replacement | Replace 500 lowest losses with 500 highest candidates | Replace 20,000 random points with highest candidates | Report rule |
| L-BFGS | 20,000 iterations, history 50, 50,000 frozen interior points | 5,000 iterations, history 20, 200,000 frozen interior points | Report recipe |
| Reported total loss | About 10⁻¹¹ | Order 10⁻⁵ | Measure independently |
| Reference | Finite differences | Semi-analytic Heston | Fourier primary, grid-refined FD cross-check |

Slide 6 identifies K as the missing sixth parameter in the presentation. It does not prove K was used in the report run. For normalized calls at fixed x, price divided by K is scale invariant. Verify by scaling S and K together. Slide 7 mixes S with normalized φ. A normalized reconstruction would use S/K = exp(x) and a bounded α, with τ in [0,1]. Mark both choices as inferred. The unit Delta jump derived in Appendix A applies to the **report** formula. The slide formula has a different kink coefficient.

## 3. Execute in this order

The protocol below governs the main experiments. Appendix A documents the historical reconstruction, including optional full-batch and figure-recovery work. Where the recipes differ, use this section for v1.1.

### Phase A — Build once, validate before training

- [ ] Archive both PDFs, hash them and transcribe source settings into separate manifests. Tag each field as reported, derived, inferred or proposed.
- [ ] Implement the independent Fourier benchmark first. Check limits, parity, convergence and agreement with a second implementation. Build a finite-difference solver or use a verified library engine to cross-check selected cases. Refine space and time grids separately and expand the truncated domain. Flag unresolved reference points.
- [ ] Freeze validation and sealed test draws, the ten slide scenarios and the report's plot cases. Save actual arrays and hashes. Use validation for model development and evaluate the locked candidates on the sealed test once.
- [ ] Implement the physical-coordinate derivatives, loss, boundary targets and sampler. Run the analytic and gradient tests in Appendix A. Check the Delta jump on random weights.
- [ ] Complete a small end-to-end run including a refinement, optimizer switch, checkpoint restore and figure generation. Estimate full training time from measured throughput.

**Gate A.** Proceed once the reference error is small relative to the model differences of interest, derivatives pass the analytic checks and a resumed smoke run agrees with the uninterrupted run. Proposed reference target on ordinary cases is 10⁻⁸ absolute normalized price agreement, with separate convergence studies for Greeks and extreme states. Record the achieved floor.

### Phase B — Run one controlled baseline comparison

Use two configurations, **R** and **B**. R implements the report’s printed sampling formula. B is v1.1. Both use the same proposed batch strategy because the report omits it. R is an approximation to the historical experiment.

For each paired seed, reuse the initial weights, underlying Sobol draws, batch indices and replacement RNG. R uses x = 2 tanh(2z). B uses x = atanh(z tanh(2)), where z = 2uₓ−1. Verify B covers [−2,2] and has greater density at zero. Apply the chosen transform to both the initial pool and refinement candidates. Subsequent selected points can diverge as losses change.

Use 200,000 active interior points, 4,096 fixed ATM points and 2,048 fixed boundary points. During Adam sample 2,048 interior, 512 ATM and 512 boundary points per update, with independent means per loss component. The ATM batch is a proposal. During L-BFGS use the entire frozen pool, all ATM points and the expanded 4,096 boundary points. Accumulate exact gradients in chunks. Keep optimizer settings identical across R and B.

Run seed 17 first. Confirm the training and evaluation pipeline before repeating with 29 and 43. Save raw loss terms and validation predictions before and after optimizer changes. If results differ materially from the report, check units, derivative scaling, reference accuracy, loss reductions and batching before changing capacity. Limit initial troubleshooting to one targeted rerun per identified issue.

**Gate B — move to v2 when all four conditions hold**

1. A clean run can regenerate the baseline metrics and plots from saved checkpoints.
2. R and B have paired validation results, including ATM, short maturity, low variance and stress slices. Report individual seeds and distinguish pilot results from repeats.
3. The strike test and independent benchmark explain which failures are structural and which remain empirical. Log any unexplained differences explicitly.
4. Freeze B and its evaluation suite. Proceed even if its price accuracy is disappointing. If B underperforms R, retain R as an additional comparator.

Do not block this gate on reproducing the slide model, inferring missing Figure 3 inputs, or extending L-BFGS. These tasks answer historical questions and can run separately.

### Phase C — Change one mechanism at a time

| Run | Change relative to parent | Decision |
|---|---|---|
| V2-A | Replace B's fixed payoff with a smooth positive-time baseline | Does Delta become continuous while price accuracy holds? |
| V2-B | Use a normalized Black–Scholes reference plus a signed correction | Does the reference improve short-maturity prices and Greeks? |
| V2-C | Change refinement only on the selected smooth model | Does targeting hard regimes reduce tail errors per unit time? |
| V2-D | Add derivative loss to the selected model | Does it improve Greeks beyond smoothing alone? |
| V2-E | Add a small number of labeled reference anchors | Quantify the gain from supervision and report it separately |

**Proposed formulations.** Write y = exp(x), F = exp(−rτ), f = b·t and φ = max(y−1,0). Branch explicitly to φ at τ=0 for evaluation.

- V2-A starts from a smoothed discounted payoff, h = ((y−F) + sqrt((y−F)² + ε²τ))/2. Use u = h + τ f. Select ε on validation. This construction is smooth at positive time but does not guarantee the upper bound. Monitor both bounds.
- V2-B uses u = C_BS(S,K,r,√ν,τ)/K + τ f. Use the same signed head and network as A. The signed correction allows Heston prices on either side of Black–Scholes. Verify the reference at expiry and near zero variance. Compare A and B directly to isolate the base function. Add a B-baseline control with φ + τ f to separate changing Softplus from smoothing the payoff.
- V2-C compares residual ranking with stratified quotas over x, ν and τ at fixed candidate count. Keep a uniform component. Use reference errors for evaluation only in physics-only runs.
- V2-D starts with a scaled mean-square x derivative of the PDE residual. It requires third derivatives of u. Add the second x derivative of the residual only after profiling fourth derivatives. Compare with the report's negative-Gamma penalty as a separate experiment.
- V2-E uses disjoint anchor sets and measures error versus label count. Record label-generation cost. Any training involving reference prices or Greeks belongs in this supervised track.

Test economic constraints independently. If violations persist, try penalties for the discounted lower bound, upper bound, Delta range and convexity one at a time. Do not ascribe improvements to smoothing when other components changed simultaneously.

### Phase D — Evaluate and publish

Freeze model choices using validation only. Compare each candidate with its parent and B under matched update budgets, then report wall time, accelerator memory and performance at a common compute budget. Save per-seed paired differences. Treat three seeds as descriptive evidence.

**Proposed selection rule.** Prioritize near-strike Delta and KΓ errors, subject to retaining price accuracy. Before opening the sealed test, set a price non-inferiority margin from the application tolerance and observed reference precision. Require improvements beyond numerical uncertainty. Report a tradeoff if no candidate wins on both Greeks without an unacceptable price loss.

For calibration, generate synthetic prices from the independent solver on fixed strike and expiry grids. Hold spot and rates known, fit κ, θ, σ, ρ and initial ν with identical bounds, starts, weights and stopping rules. Keep all queries inside the tested domain. Reprice fitted parameters with the independent solver on held-out contracts. Report parameter errors, repricing errors, failures, optimizer calls and end-to-end runtime separately from inference latency. Repeat with controlled noise only after the noiseless case. Avoid market claims without market data.

## 4. Fixed evaluation suite

Use the ten finite-difference scenarios from slide 8. The last column is derived. A negative value fails the report's Feller sampling filter. Keep these cases as stress tests, even when all individual inputs lie within Table I.

| ID | Scenario | κ | θ | σ | ρ | r | 2κθ−σ² |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Baseline | 1.5 | 0.04 | 0.5 | −0.70 | 0.03 | −0.13 |
| 2 | High vol-of-vol | 1.5 | 0.04 | 0.9 | −0.70 | 0.03 | −0.69 |
| 3 | Low vol-of-vol | 1.5 | 0.04 | 0.2 | −0.70 | 0.03 | 0.08 |
| 4 | Slow reversion, high variance | 0.5 | 0.16 | 0.5 | −0.70 | 0.03 | −0.09 |
| 5 | Fast reversion, low variance | 3.0 | 0.02 | 0.5 | −0.70 | 0.03 | −0.13 |
| 6 | Extreme negative correlation | 1.5 | 0.04 | 0.5 | −0.95 | 0.03 | −0.13 |
| 7 | Mild negative correlation | 1.5 | 0.04 | 0.5 | −0.20 | 0.03 | −0.13 |
| 8 | Very low rate | 1.5 | 0.04 | 0.5 | −0.70 | 0.005 | −0.13 |
| 9 | Higher rate | 1.5 | 0.04 | 0.5 | −0.70 | 0.08 | −0.13 |
| 10 | Joint stress | 3.0 | 0.18 | 0.9 | −0.90 | 0.05 | 0.27 |

Only scenarios 3 and 10 pass the strict filter. Even the slide's baseline is outside the report's joint training domain. Do not pool slide results with the independent in-domain test. The slide recipe does not establish whether that filter was applied.

**Presentation figure recovery**

- Slide 9 shows a 30,000-step curve. Track actual optimizer iterations and closure calls separately. Only compare loss magnitudes when the underlying definitions are known.
- Slide 10 averages over parameters at τ = 0.10, 0.25, 0.50 and 0.75. Preserve the linear color scale and ν up to 0.8. Compare in-domain and extrapolation regions separately.
- Slide 11 averages over time. Recreate the four displayed parameter tuples in branch order, rounded as labeled, (1.66, 0.02, 0.17, −0.83, 0.06), (2.79, 0.17, 0.99, −0.05, 0.08), (2.46, 0.08, 0.97, −0.67, 0.06) and (2.25, 0.19, 0.64, −0.43, 0.08). Test the reported peak near x = 0.5 using time slices as well as averages.
- Slide 12 shows nine panels. Evaluate all ten tabulated scenarios and flag the tenth as an additional panel. The exact fractional-error convention is uncertain. Report absolute normalized errors first. For fractional MSE, publish the denominator floor and sensitivity to it. Compare network versus Fourier, FD versus Fourier and network versus FD separately.

**Scorecard for every run**

| Area | Required outputs |
|---|---|
| Pricing | Normalized MAE, RMSE, 95th percentile and maximum absolute error |
| Greeks | Delta and KΓ errors, left and right strike limits, negative Gamma magnitude and frequency |
| Economics | Bound violations, monotonicity and convexity on a spot grid, including discrete checks across the kink |
| Physics | Independent mean and tail residuals, boundary errors and terminal consistency |
| Regimes | ATM within ±0.05, wings, short maturity, low and high variance, Feller status, extrapolation |
| Cost | Training time, memory, reference generation, warmed latency, throughput and calibration results |

Proposed slices include τ≤0.05, ν≤0.04 and ν≥0.30 within the training box. Score expiry separately. Report sample counts. Distinguish physical Gamma from KΓ, which removes strike scaling. Keep independent test metrics separate from the deliberately oversampled strike grid.

## 5. Resources, outputs and stopping rules

Allow roughly 1–2 weeks for the baseline and 3–6 weeks for initial v2 experiments as planning estimates. Reforecast after the smoke run. Reserve approximately 20% of effort for reconstruction, 50% for v2, 20% for comparisons and 10% for writing and reproducibility. If compute is constrained, prioritize the paired baseline, smooth models and a clean test over historical curve fitting or extra variants.

| Milestone | Deliverable | Stop or proceed |
|---|---|---|
| Reference | Verified pricer, split manifests and derivative tests | Stop for reference disagreement before using labels |
| Baseline | R/B checkpoints, reconstructed plots and discrepancy ledger | Proceed at Gate B |
| v2 | Parent-controlled runs and cost/error comparison | Stop adding variants when gains are within uncertainty |
| Release | Locked test report, calibration study and reproducible archive | Verify clean rebuild and restore |

Use one repository with separate configs for report, presentation, v1.1 and each v2 variant. Keep code for pricing, sampling, losses, training and evaluation shared. Store immutable inputs, environment lock, automated tests, run manifests, checkpoints, raw arrays and generated figures. Every result row should identify config hash, seed, source revision, checkpoint, test split and reference version.

**Source register**

- Chakhoyan, Kalici and Malandain, *DeepSVM: Learning Stochastic Volatility Models with Physics-Informed Deep Operator Networks*, final report, S_DS_6890___Final_Report-3.pdf, eight pages. SHA-256 `1ac84029cce82fe76c84bd999692be9bc291cd2508baffd35beaf4d5dd2e62c2`.
- Kalici, Malandain and Chakhoyan, presentation of the same title, S&DS Final Presentation-3.pdf, 15 slides. SHA-256 `20b1fb33e566c8fc483927b9797f4437e205135dd17556177c0dee526e8c9032`.

---

## Appendix A — Detailed report reconstruction protocol

The following steps document the report-specific experiment. Priorities here apply to a complete historical reproduction only. Use the main plan's gates for the research schedule.

### A1. First milestone — establish what the network can represent

Start with a mathematical test before spending GPU time. Eq. 10 gives u = max(exp(x)−1,0) + τ softplus(b·t). With GELU and smooth residual layers, the correction has continuous x derivative. The payoff's derivative jumps by 1 at zero. Consequently Delta has an **exact unit jump at the strike at every maturity**. Evaluate Delta at ±10⁻², ±10⁻³, …, ±10⁻⁷ with random weights in double precision. The difference should approach 1. Repeat with trained weights. Ordinary pointwise autodiff misses the singular part of Gamma. Record the implementation's tie convention and exclude the exact kink from smooth derivative metrics.

This predicts a feature visible in Figure 3 even before training. A small pointwise PDE loss can coexist with poor Greeks. Also, for x>0 the payoff alone gives N[exp(x)−1] = r. A correction 1−exp(−rτ) satisfies the PDE on that side. On x<0 the zero solution satisfies it too. These separate checks expose why a residual evaluated away from the strike cannot by itself certify a globally correct price. Test prices independently near zero. Preserve Eq. 10 for the main run.

### A2. Set up the recovered project

Proposed stack • Python, PyTorch double precision for reference and derivative checks, NumPy/SciPy for numerical integration, Matplotlib for plots, pytest for tests. Start on CPU for unit tests. Benchmark a GPU before committing to a long run. Lock installed versions and record device, dtype, deterministic settings and source revision. No quotes, labeled training prices or external training dataset are required.

Create modules for domain and sampling, network, residual and losses, training, independent reference pricing, evaluation and figures. Keep configurations, tests, raw run records and generated reports separate. Use one run directory per configuration and seed. Record every undocumented choice in a versioned manifest. Proposed initial seeds 17, 29, 43. Run 17 first and repeat the locked recipe with the others. Do not choose the closest seed.

If available, ask the coauthors for standalone plots, slides, notebook exports, experiment logs or checkpoints. Prioritize Figure 3 state variables, network width, batching, reference solver and Figure 4 averaging code. Continue independently if nothing survives.

### A3. Recreate Table I and Figure 1 — pp. 1–4

Use the risk-neutral dynamics dS = rS dt + √ν S dW₁ and dν = κ(θ−ν)dt + σ√ν dW₂ with instantaneous correlation ρ and zero dividend yield. Set x = log(S/K), τ = T−t, u = V/K. Variance ν is a coordinate. Never square it again.

| Group | Input order | Inclusive limits |
|---|---|---|
| Branch | κ, θ, σ, ρ, r | [0.5,3], [0.01,0.20], [0.1,1], [−0.95,−0.05], [0,0.08] |
| Trunk | x, ν, τ | [−2,2], [0.01,0.40], [0,1] |

Use five branch inputs per Table I, §II-C and Eq. 9. Figure 1 shows six and the introduction mentions six. No sixth branch variable is defined. Redraw the diagram with this discrepancy footnoted. Show input scaling, separate residual MLPs, dot product, Softplus, payoff addition, losses, Adam/RAR feedback and L-BFGS.

Scale every component by 2(z−low)/(high−low)−1 **inside** the differentiation graph. Use four hidden GELU layers in each net with residual connections and equal output dimension p. Use the unscaled dot product, no extra bias. Proposed starting point • width 128, p=128, first layer GELU(Wz+b), next three h ← h+GELU(Wh+b), linear output, Xavier uniform weights, zero biases. Log initial dot products and saturation. Width, embedding size, initialization and skip layout are unknown. If unstable, pilot widths 64 and 256 with p equal to width, then isolate p separately.

Assert exact terminal payoff including x=0, and u≥payoff. The ansatz alone does not impose the two spatial boundaries. Test the stronger call bounds max(exp(x)−exp(−rτ),0) ≤ u ≤ exp(x), Delta in [0,1] and nonnegative Gamma as diagnostics. Do not add these to the baseline loss.

### A4. Generate the training data — p. 3

1. Proposed implementation • draw scrambled 8D Sobol points, map all but x linearly, reject entire rows unless 2κθ>σ² and continue until counts are exact. Save Sobol offsets, seeds, acceptance rate and accepted arrays. Use separate streams for each set. Joint rejection differs from resampling σ alone.
2. Build 200,000 interior points with Eq. 14 exactly, x=2 tanh(2(2uₓ−1)). This spans about ±1.928 and puts **more density near the outer ends** because dx/duₓ=8 sech²(2(2uₓ−1)) is largest at zero log-moneyness. Verify by histogram. Keep this formula even though the prose says center clustering. Test uniform x and x=atanh(z tanh(2)) with z=2uₓ−1 as separate alternatives.
3. Keep 4,096 ATM points fixed with x in [−0.05,0.05] and 2,048 fixed spatial boundary points. Proposed • sample ATM x uniformly and split boundary points evenly between ±2. Sample remaining dimensions as above. No additional ν boundary penalty is reported. At ν=0 check the reduced first-order operator separately.
4. Save independent validation and final test streams. Proposed • 256 accepted parameter vectors each, 16 state pairs per vector and a common 101-point x grid plus a dense near-strike grid. Report grid-weighted and ATM metrics separately. Keep stress cases outside the training domain distinct.

### A5. Implement Eqs. 5–13 and unit tests

Compute scalar outputs per row and take derivatives with respect to physical coordinates. Retain the graph for parameter gradients through second derivatives. With no cross-row operations, differentiating the sum of outputs yields per-row gradients.

    N[u] = (r−ν/2)u_x + ρσν u_xν + (σ²ν/2)u_νν
           + (ν/2)u_xx + κ(θ−ν)u_ν − r u
    e = u_τ − N[u]
    P(A) = mean_A(e²) + 0.1 mean_A(e⁴)
    B = mean_boundary((u−target)²)
    L = P(interior) + B + P(ATM)

Boundary targets are 0 at −2 and exp(2)−exp(−rτ) at +2. The pooled boundary mean is proposed. Test the sum of two side means if needed. Eq. 13 defines an already averaged square, making Eq. 12 ambiguous. Use the pointwise fourth moment first because it upweights outliers. Compare mean(e²)+0.1 mean(e²)² separately. Never average over all three sets together.

Test N[1]=−r, N[exp(x)]=0, N[xν]=(r−ν/2)ν+ρσν+κ(θ−ν)x−rxν. Check mixed derivatives in both orders, finite differences away from zero and invariance of gradients to chunk size. Compare one tiny optimizer step to a single full-batch calculation.

### A6. Train and regenerate Figure 2 — pp. 3–4

| Stage | Reported procedure | Implementation decisions |
|---|---|---|
| Smoke test | Proposed only | Use 2,000 interior, 128 ATM, 64 boundary, 50 Adam steps, one 500→200 refinement and 5 L-BFGS iterations. Verify finite gradients, replacement counts, deterministic closure and checkpoint restart. |
| Adam | 10,000 updates, initial 10⁻⁴, half every 2,000 | Start with continuous 10⁻⁴ × 2^(−step/2000) from step 0. Compare staircase decay as sensitivity. Proposed β=(0.9,0.999), ε=10⁻⁸. |
| RAR | Every 500 updates, score 50,000 fresh candidates, replace 20,000 random active points with worst 20,000 | Rank by absolute residual, equivalent to pointwise penalty. Sample replacement indices without replacement. Keep active size 200,000. Include step 10,000 and save both sides of that update. Expect 20 events and one million candidates. |
| L-BFGS | Reuse final sets, add 2,048 boundary points, memory 20, 5,000 iterations | Freeze all sets. Proposed strong Wolfe line search with initial step 1. Preserve optimizer history. Count accepted iterations separately from closure evaluations. Record early stops. |
| Plateau check | Report says little improvement beyond 5,000 | Proposed extra 500 iterations from a copy. Compare loss and held-out error at 4,500, 5,000 and 5,500. |

Batching is unknown. Start with full-set gradients accumulated in chunks of 2,048, weighting each chunk by its share of its own set. Reset gradients once per closure. RAR scoring still requires coordinate autodiff. Release graphs between chunks. If full Adam is prohibitive, label a minibatch pilot separately (proposed 4,096 interior per step plus fixed auxiliary sets). Keep L-BFGS deterministic. Benchmark 20 full Adam steps, one refinement and 10 L-BFGS steps. Estimate wall time as 10,000 times mean Adam time + 20 refinements + 5,000 times measured L-BFGS time including line searches. Log peak memory.

Save model, optimizer, scheduler, point arrays, RNG states and counters at every refinement and every 250 L-BFGS steps. Log each loss component, total, learning rate, validation residual, closure count and elapsed time. Plot log total loss over 15,000 iterations with a shaded phase change at 10,000. Retain raw Adam values and overlay a proposed trailing 100-step mean. Compare plateau, refinement spikes and final **order 10⁻⁵**. This is a training objective, not a price error. Recompute it from the saved checkpoint.

### A7. Build the independent benchmark and Figure 3 — p. 5

Choose a semi-analytic Fourier Heston pricer with q=0. The original implementation is unspecified. Proposed • implement characteristic-function integration using a numerically stable complex logarithm convention, then cross-check selected points with an independent analytic Heston engine. Use S=K exp(x), initial variance ν and payoff in units of K. Check τ=0, put-call parity, price bounds, and the deterministic variance limit with integrated variance θτ+(ν−θ)(1−exp(−κτ))/κ. Double integration cutoff and quadrature resolution until stable. Record discrepancies, especially deep out of the money. Do not claim precision beyond solver agreement.

Compute network Delta = exp(−x)u_x and Gamma = exp(−2x)(u_xx−u_x)/K. Use differentiable fixed-node quadrature for reference autodiff where feasible. Cross-check with centered spot differences of V at h/S = 10⁻³, 5×10⁻⁴, 2.5×10⁻⁴. Require convergence before interpreting Gamma. Avoid differencing across the network kink when testing pointwise autodiff.

| Column | κ | θ | σ | ρ | r | 2κθ−σ² |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.72 | 0.10 | 0.50 | −0.60 | 0.06 | −0.1060 |
| 2 | 1.16 | 0.20 | 0.73 | −0.68 | 0.06 | −0.0689 |
| 3 | 1.27 | 0.17 | 0.59 | −0.20 | 0.01 | +0.0837 |

These are rounded plot labels. Preserve the first two as Feller-violating tests. **K, ν and τ are missing.** Proposed fallback K=1, ν=0.04, τ=0.25, 401 x points over [−2,2]. For a closer reconstruction, digitize only the dashed reference curves, calibrate axes per panel and search ν and τ over Table I ranges against reference Delta and prices. Use Gamma scale to constrain K. Check a shared state first, then per-column states. Retain multiple plausible fits if indistinguishable. Never fit the neural network to these curves. Label inferred values and keep the fixed fallback comparison.

Recreate four rows by three columns with solid blue network and dashed orange reference, black absolute normalized price error on log scale, Delta and Gamma. Save unrounded arrays. Mark numerical floors and show a zoom around |x|≤0.05. Record MAE, RMSE, 95th percentile and maximum absolute price error, Delta and Gamma errors, minimum Gamma, fraction negative and Delta outside [0,1]. Separate ATM, wings, low variance, short maturity and Feller status. Compare the visible strike jump and negative Gamma lobes. Avoid percentage errors where prices vanish.

### A8. Rebuild Figure 4 — p. 6

Read directly from panel annotations. The printed labels are rounded. Targets are residual MSE, excluding fourth moments and penalties.

| Panel | Fixed input | Printed MSE |
|---|---|---:|
| Top left | τ=0.10 | 7.565e−11 |
| Top middle | τ=0.35 | 1.805e−10 |
| Top right | τ=0.50 | 3.003e−10 |
| Bottom left | (1.38, 0.18, 0.83, −0.27, 0.10) | 1.4e−8 |
| Bottom middle | (0.14, 0.17, 0.38, −0.71, 0.07) | 4.4e−9 |
| Bottom right | (1.04, 0.10, 0.41, −0.86, 0.04) | 1.1e−11 |

Use the printed x∈[−2,2], ν∈[0,0.8] axes without clipping scaled inputs. Proposed 201×81 grid. Save the exact ATM column separately and repeat with cell centers. Top row • average squared residuals over 256 common uniform accepted parameter draws per pixel. Repeat without Feller filtering because the text says uniform. Bottom row • average over 101 uniform times in [0,1] for each fixed vector. Repeat with doubled sampling to measure sensitivity. Compute in chunks, average squares before logging, report spatial arithmetic means and compare their ratios to the annotations. The original averaging counts, grid and annotation reduction are unspecified.

Plot six maps with one logarithmic color scale and common limits. Mask exact zeros for display. Compare ATM ridge location and concentration at low variance. Also generate an in-domain version on [0.01,0.40]. The bottom left has r above range and bottom middle has κ below range. Both fail Feller. Separate their results from the third case. Compare raw physical-coordinate derivatives with finite differences before attributing any MSE mismatch to training.

### A9. Experiments and evidence required for sign-off

| Priority | Run | Decision |
|---|---|---|
| A | Locked main run and repeats | Report individual seeds and spread, Figure 2 endpoint, all 12 Figure 3 panels and six Figure 4 panels. |
| A | Gamma penalty mentioned on p. 6 | Proposed addition λ mean_ATM(max(−KΓ,0)²), λ in {0, 0.001, 0.01, 0.1, 1}. Use paired initializations and sampling streams. Compare negative Gamma magnitude, Greek errors and price MAE. Original penalty and weights unknown. Report whether the stated tradeoff recurs. |
| A | Extended L-BFGS | Quantify relative change and time cost. “Marginal” has no published threshold. |
| B | RAR versus random replacement versus frozen points | Match optimizer steps, starting sets and seeds. Compare held-out residual tails, ATM errors and runtime. This tests the claimed benefit. |
| B | Ablate quartic term, ATM set and warp separately | Change one setting per run. Diagnose discrepancies before combining changes. |
| B | Independent accuracy and speed audit | Time warmed, synchronized inference and reference pricing at batch sizes 1, 100, 10,000. Report hardware, setup, latency and throughput. Fixed network cost per query does not establish calibration speed. |

The report gives no numerical FD comparison, market noise dataset, real calibration benchmark or latency target. The presentation provides a separate FD comparison. Mark these claims unverified. If testing FD comparability, first validate a grid-refined Heston solver against Fourier prices and compare all three on identical points. The report identifies Sobolev training, rough volatility and local stochastic volatility as future work. A separate research extension could replace the payoff term with a smooth positive-time reference converging to the payoff at expiry, then test whether the Delta jump disappears before adding derivative losses.

### A10. Final handoff

For each table, equation test, figure panel and prose claim, save source page, reported value, run ID, reconstructed value, uncertainty, difference and verdict. Use “matches printed precision”, “qualitative agreement”, “disagrees” or “unresolved”. Missing original states prevent exact Figure 3 certification. Keep failed runs. Never tune to a printed MSE.

Archive PDF, machine-readable configs, environment lock, tests, point generation scripts, checkpoint resume instructions, seeds, logs, weights, evaluation arrays, plotting scripts and a discrepancy report. Verify a fresh environment can recreate the figures from checkpoints, then reproduce a short run from scratch. Keep a second independent backup and test restore.
