# Domain priors & sanity checks

| Expectation | Basis | If it fails |
| --- | --- | --- |
| Scaling $S$ and $K$ jointly leaves $u$, $\Delta$, $K\Gamma$ invariant | Paper Eqs. 3, 15–16 | Check strike normalization and $K\Gamma$ vs $\Gamma$. |
| $\mathcal{N}[1] = -r$, $\mathcal{N}[e^x] = 0$, $\mathcal{N}[x\nu] = (r-\nu/2)\nu + \rho\sigma\nu + \kappa(\theta-\nu)x - rx\nu$ | Direct substitution into Spec §2 PDE | Check signs, $\nu/2$ drift term, or $\sigma^2\nu/2$ coefficient. |
| Eq. 10 gives $\lim_{x\to 0^+}\Delta - \lim_{x\to 0^-}\Delta = 1$ for any smooth $b\cdot t$ and $\tau > 0$ | Analytic kink of $\max(e^x-1, 0)$ (Plan A1) | Check Softplus smoothness, in-graph scaling, or autodiff path. |
| Eq. 14 ($x = 2\tanh(2(2u_x-1))$) has **lowest** density at $x=0$ and spans $\approx \pm 1.928$; inverse-tanh (`atanh(z tanh(2))`) spans $[-2, 2]$ with **highest** density at $x=0$ | Plan §3 & A4 | Check warp formula and histogram before training. |
| Strict Feller ($2\kappa\theta > \sigma^2$) accepts $\approx 50\%$–$53\%$ of uniform Table I branch draws | P03 measured 0.5049–0.5246 | Check parameter order $(\kappa,\theta,\sigma,\rho,r)$ or bounds. |
| Ordinary Fourier vs QuantLib price agrees to $\sim 10^{-16}$; short-maturity / non-Feller PDE Greeks may remain `unresolved` | P02 & P03 findings | Never silently drop unresolved rows or relax tolerances. |
