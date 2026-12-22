# Related work and what it means for DeepSVM · 21 December 2026

Every paper cited here was re-opened by B13: the arXiv or DOI record for title, authors and status,
and the text for the claim. Exceptions are marked "abstract". "Preprint" means the arXiv record names
no venue. **Claim** is what the paper reports. **For us** is our inference. Papers from the
first survey that no recommendation needs were dropped, not checked. The [roadmap](../ROADMAP.md) uses
this file. Untrained-base numbers come from `scripts/probe_untrained_base.py`
([evidence](../campaigns/2026-12-phase-b/results/B13_evidence.json)).

## The paper itself

Malandain, Kalici and Chakhoyan, *DeepSVM*, [arXiv:2512.07162](https://arxiv.org/abs/2512.07162), v1,
8 December 2025, preprint. The arXiv listing gives that author order; the PDF title page gives
Chakhoyan, Kalici, Malandain, and citing papers use both. The survey compared the arXiv source with our
local report and found the same content, so it settles none of the unspecified choices (B13 did not
repeat that comparison).

## The two papers that motivated this work

### BeTINN: Lara Rangel and Vazquez Mendoza, [arXiv:2610.19254](https://arxiv.org/abs/2610.19254), October 2026, preprint

**Claim.** One network conditioned on time and Heston parameters, trained on physics alone. Price MAE
over six seeds: BeTINN 0.0075, a plain PINN 0.0086, TINN 0.0091, a plain physics-informed DeepONet
0.0097, all near 3,600 parameters. Their own rebuild of DeepSVM (33,920 parameters) gets 0.1258, with the
error concentrated at the money. They blame the payoff kink in part. They do not identify the missing
strike source.

**Where it weakens us**

- A plain physics-informed DeepONet about a tenth the size beats DeepSVM 13 times on price. The hard
  payoff, which our paper presents as a strength, is the leading suspect.
- The plain PINN beats the plain DeepONet there, so nothing in that table favours an operator network.

**What it cannot tell us.** Their two DeepONets differ in at least seven ways: hard or soft
terminal condition; Softplus or plain output with a bias; residual GELU or one tanh layer; Adam with
L-BFGS or Levenberg–Marquardt; 200,000 refined points or 15,000 uniform ones; a quartic loss and
at-the-money set or neither; and the condition at the right boundary. The 13× is suggestive only.
B05M already isolates the kink in our own setup; the roadmap's test D1 is aimed at the rest.

**A caution for them and for us.** On two 10,000-point panels we drew from their stated domain, a
Black–Scholes formula with integrated variance and **no training** has price MAE 0.0062–0.0063, Delta
0.011 and KΓ 0.049–0.050. Their best trained model reports 0.0075, 0.018 and 0.143. Their panel is unpublished, so
this compares draws from one distribution, not the same points. Our two panels agree within 5%.

### Loh and Joshi, *When the Simulator Is Wrong, Do Better Derivatives Improve Decisions?*, NeurIPS 2026 workshop Sim2Science ([listing](https://neurips.cc/virtual/2026/166508))

**Claim.** Adding Delta, Gamma and variance-sensitivity labels to a Heston surrogate cut held-out Gamma
and variance-sensitivity RMSE by 82–93%. The pre-registered hedging test still failed: 0.02% improvement
against a required 10%. With no trading cost, a value-only model kept at least 96% of each gain. At 1%
cost the fully supervised model was worse than the baseline in all ten settings.

**For us**

- It cites DeepSVM for inaccurate derivatives despite a small residual. That is fair, and our evidence is
  stronger: the price is wrong too.
- Better Greeks are not evidence of better hedging. We may claim Greek accuracy, not hedging value,
  unless we test it.
- Its two baselines without derivative labels both use **value labels**. It is not evidence about a
  physics-only model.
- An untuned curvature penalty without labels made Gamma much worse there (relative RMSE 0.98 against 0.41). The
  original report's Gamma penalty also failed.

## Work that bears on the base function

| Work | Claim | For us |
|---|---|---|
| Bansal, Iyer, Jain, PIRanNN, [arXiv:2611.19792](https://arxiv.org/abs/2611.19792), Nov 2026, preprint | Subtracts the Heston price at zero vol-of-vol, which is Black–Scholes with integrated variance, and solves for the rest by least squares. Derives the same residual we checked. Error over strikes falls about 3 to 160 times in four cases; the at-the-money mean error does not always fall | **The integrated-variance base is published prior art.** They credit it as the leading term of the expansions of Lewis (*Option Valuation under Stochastic Volatility*, 2000; cited via PIRanNN, not opened) and Benhamou et al.; theirs is a use of it in a solver. We may test it inside a DeepONet, not claim it. They also cite DeepSVM |
| Benhamou, Gobet, Miri, *Time Dependent Heston Model*, SIAM J. Financial Math. 1 (2010), [DOI](https://doi.org/10.1137/090753814), peer-reviewed (abstract) | Closed-form small vol-of-vol expansion for Heston with time-dependent parameters. That it shares our leading term is cited via PIRanNN | Closed forms go well past the base. Our own first-order check cuts the headline price error another 3.4 times |
| Feng et al., FI-DeepONet, [arXiv:2609.33213](https://arxiv.org/abs/2609.33213), v2 Oct 2026, preprint | Local volatility, trained on prices. An integrated-variance reference plus a learned correction: relative price error 6.89e-3 for the reference alone, 0.965e-3 with the network. But at the money with τ ≤ 0.05 the network made the error about 40% **worse** | A network **can** improve on a good base, about 7 times overall, with labels. It can also spoil what the base gets right, which is the risk in v1.4. On market data it did not beat the analytic formula |
| Kumar, Barman, Ray, payoff-lifted PI-DeepONet, [arXiv:2612.23744](https://arxiv.org/abs/2612.23744), Dec 2026, preprint | Errors near 1e-9 on manufactured kinked solutions. On real jump-model prices a Black–Scholes lift reaches maximum errors of 4e-4 to 1.1e-3, 8–31 times below their PINN. One network trained across volatility, rate and jump intensity has maximum errors of 2.5e-4 to 1.7e-3 | Their Remark 1 says the manufactured cases carry an extra point source at the strike, so 1e-9 does not carry over to real prices. It independently shows the source we found. The parametric network, over three parameters, is the case closest to ours and the best evidence that physics-only training on a smooth base works |
| Sakuma, [arXiv:2603.07600](https://arxiv.org/abs/2603.07600), v5 Jul 2026, preprint | The network predicts a variance correction inside Black–Scholes, switched off as expiry nears. Trained on prices and Greeks | Precedent for a variance head. Its time gate does not suit us (below), and its floor on variance is a hard clip |
| Zhang, Guo, Lu, ETCNN, [arXiv:2510.27132](https://arxiv.org/abs/2510.27132), Oct 2025, preprint | The terminal function must match the option's singularity; one poor choice did worse than a plain PINN | The base is a real modelling choice, not a detail |
| Reyna, Tartakovsky, [arXiv:2606.12735](https://arxiv.org/abs/2606.12735), Jun 2026, preprint | Integrating out Dirac sources makes deep PINNs fail to converge; radial basis functions work | Adding the strike source to the loss is not an easy repair. Eq. 10 could not fit it anyway: payoff plus a smooth network keeps a unit Delta jump |

## Derivatives, constraints, optimizers, architectures

| Work | Claim | For us |
|---|---|---|
| Noguer i Alonso, [arXiv:2606.05900](https://arxiv.org/abs/2606.05900), Jun 2026, preprint | First-derivative labels cut vega error about 40% and Delta 15%, but did not reliably improve Gamma, and did not remove arbitrage | Check Gamma and bounds separately |
| Huge, Savine, [arXiv:2005.02347](https://arxiv.org/abs/2005.02347), 2020, preprint (abstract) | Training on values and derivatives together | The supervised track, reported apart |
| Yu et al., gPINN, CMAME 393 (2022), [DOI](https://doi.org/10.1016/j.cma.2022.114823), peer-reviewed (abstract) | Adds residual gradients to the loss | Basis of plan item V2-D. Only after the base is smooth |
| Hoshisashi, Phelan, Barucca, DC-PINNs, Phys. Rev. E 113 (2026), [DOI](https://doi.org/10.1103/5bbf-p6zk), peer-reviewed (abstract) | Penalties for bounds and convexity reduce violations | Soft: no guarantee |
| Wang et al., SOAP, NeurIPS 2025, [arXiv:2502.00604](https://arxiv.org/abs/2502.00604), peer-reviewed (abstract) | 2–10 times better accuracy on ten PDE benchmarks | First optimizer to try at our size. None is Heston |
| Kiyani et al., CMAME 446 (2025), [arXiv:2501.16371](https://arxiv.org/abs/2501.16371), peer-reviewed | Self-scaled quasi-Newton beats L-BFGS, by orders of magnitude on some PDEs. The DeepONet test uses data, not physics | A dense version needs about 142 GB for our 133,376 parameters, so small networks only |
| Rathore et al., ICML 2024, [arXiv:2402.01868](https://arxiv.org/abs/2402.01868), peer-reviewed (abstract) | Adam then L-BFGS beats either alone; ill-conditioning is the obstacle | Our recipe is a reasonable default |
| Dai et al., TINN, ICML 2026, [arXiv:2601.20361](https://arxiv.org/abs/2601.20361), peer-reviewed (abstract) | Weights that vary with time; up to 4 times lower error | In BeTINN's Heston test TINN did not beat the plain PINN |

## Baselines a usefulness claim must face

- **Fourier pricing.** Fang and Oosterlee, SIAM J. Sci. Comput. 31 (2008),
  [DOI](https://doi.org/10.1137/080718061), peer-reviewed (record only). European Heston already has a
  fast, near-exact pricer.
- **Supervised surrogates.** Horvath, Muguruza and Tomas, Quantitative Finance 21 (2021),
  [arXiv:1901.09647](https://arxiv.org/abs/1901.09647), peer-reviewed (abstract): millisecond calibration
  from a network trained on prices, rough volatility included.
- **Calibration.** PIRanNN shows that a solver can fit quotes and still return wrong parameters when its
  price error is comparable with the parameters' effect. A calibration claim needs parameter recovery.
- Hainaut and Casas, Annals of Finance 20 (2024), [DOI](https://doi.org/10.1007/s10436-024-00452-7),
  peer-reviewed (record only): the closest earlier physics-informed Heston model.

## Corrections to the first survey

| Survey said | What we found |
|---|---|
| The integrated-variance residual was "derived here"; no work found using it with a physics-only operator | PIRanNN section 4.5 publishes the same base and residual for Heston. It is not an operator network, but the idea is not ours |
| PIRanNN Heston: "about 1%" | That is mostly the plain solve. The subtraction helps, by varying amounts |
| The √ν base "lacks this cancellation" | It lacks only the mean-reversion part, which fades like √τ. The strike source is cancelled by both bases |
| Gate a variance head by maturity; it gives "near-exact wings" | At fixed x the exact correction does **not** fade at expiry, and an unbounded exponent gives price errors above 0.05 on 1,911 right-wing rows (roadmap, section 4) |
| Loh and Joshi: the "residual-only baseline" leaves derivative error | True, but that baseline is trained on value labels |

**Dropped, not re-checked:** hp-VPINNs, weak adversarial networks, distributional Sobolev training, Deep Ritz
splitting, SEPINN, cusp-capturing PINN, distance-function constraints, Sobolev-PINNs, energy natural
gradient, SS-ESOAP, batched quasi-Newton, ssbroyden, Urban et al., operator smoothing, rough-Heston LSV,
American Heston PINN.

**Gaps.** The list of citing papers may be incomplete (three found: BeTINN, Loh and Joshi, PIRanNN).
Journal-only and SSRN work is under-covered. We found no physics-only DeepONet for Heston on an
integrated-variance base, which does not prove there is none.
