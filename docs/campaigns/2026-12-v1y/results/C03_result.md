STATUS: AMBER
PROCEED: YES-WITH-CAVEATS
BLOCKED-ON: NONE
SUMMARY: Stop physics-only pricing at the diagnosis; storage across forward curves is the only runner-up worth a gate.

# C03 — Scope the problem after Heston

| | |
| --- | --- |
| **Branch** | `v1y/C03-next-problem` |
| **Agent / date** | Claude Opus 5.6, 2026-12-22 |
| **Wall clock** | Not timed; one session (budget: 4 hours of reading) |

## 1. What was done

Reading and one findings document: [next_problem_2026-12.md](../../../findings/next_problem_2026-12.md). No training,
no model code, no `src/` change, nothing opened in `sealed_inputs`. Three small scratch calculations were run and not
committed (section 4). AMBER because some sources were read only in part (section 3).

## 2. Deliverables

- [x] Six options ranked: the first candidate, storage and swing, three alternatives of our own, and stopping
- [x] For each: who and how often, standard method, prior work, baselines, physics against labels, data and cost,
  what carries over, and a cheapest experiment with a numeric threshold. **Weakest part:** how often. We found volumes for
  exchange options only; for storage and swing the frequency is our assumption
- [x] Findings at most 1,500 words plus tables
- [x] Source list with how far each was read
- [x] `scripts/check.py` table pasted

## 3. Sources

"Text" means we extracted the document's text and read the passages and tables we use, not every page. "Page reader" means a tool
summarized the web version and we did not see the raw text. **No source was read in full, cover to cover.**

| Source | Used for | Read |
|---|---|---|
| Arismendi et al., [seasonal stochastic volatility](https://mural.maynoothuniversity.ie/10206/1/JAZ-Seasonal-2016.pdf) | Premium 0.28% and 0.26% (section III.A); Fourier formula; seasonal gains | Text |
| Schneider, Tavin, [arXiv:1506.05911](https://arxiv.org/abs/1506.05911) | Fourier methods for European calendar spreads | Text, searched |
| Rohan, Shetty, Kumar, [arXiv:2605.06688](https://arxiv.org/abs/2605.06688) | American Heston physics network, one parameter set | Page reader |
| Ahmad, Khan, *Mathematics* 14(20) 3788, [page](https://www.mdpi.com/2227-7390/14/20/3788) | Parameterized American physics network, constant volatility | Preprint text, Tables 4, 5, 10; page reader for the rest |
| Lind, Gatheral, *Quantitative Finance* 25(1), 2025, [record](https://ideas.repec.org/a/taf/quantf/v25y2025i1p1-16.html) | Surface-aware conversion of American prices | **Abstract only** |
| Ding, Lu, Cheung, [arXiv:2505.22957](https://arxiv.org/abs/2505.22957) | American puts from surface parameters | Text, Tables III and IV |
| Bayraktar et al., [arXiv:2511.07235](https://arxiv.org/abs/2511.07235) v3 | Operator from payoff to American price, trained on grid prices | Text, sections 1 and 7 |
| Burkovska et al., [arXiv:1611.06452](https://arxiv.org/abs/1611.06452) | Reduced-basis American Heston, about 100 times faster calibration | Text, sections 6 and 7 |
| Wang et al., [arXiv:2608.01217](https://arxiv.org/abs/2608.01217) | Local-stochastic volatility operator | Text, section 5 |
| Numerix, [hyper-network paper](https://www.numerix.com/sites/default/files/file/2026-04/Numerix_Quantitative_Research_HyperNetwork_Based_Neural_Approximators_for_Lifecycle_Derivative_Pricing.pdf), 2026 (vendor) | Autocallables from volatility surfaces | Text, sections 2 to 4 |
| Lemaire, Pagès, Yeo, [arXiv:2306.03822](https://arxiv.org/abs/2306.03822) | Swing timings; loss from reusing a policy (Tables 1 to 9) | Text, section 3 |
| Daluiso et al., [arXiv:2001.08906](https://arxiv.org/abs/2001.08906) | Swing by regression and reinforcement learning | Page reader |
| Curin et al., [arXiv:2102.01980](https://arxiv.org/abs/2102.01980) | Storage by policy networks | Page reader |
| Warin, [arXiv:2106.08097](https://arxiv.org/abs/2106.08097) | One network per date against one shared (Table 1) | Page reader |
| Boogert, [2010 slides](https://www.lef.wiwi.uni-due.de/fileadmin/fileupload/BWL-LEF/Konferenz/Slides_CT/Boogert_EF2010.pdf) | Effect of three price factors on storage value | Text, all slides; charts not seen |
| Boogert, de Jong, *J. Derivatives* 2008, [record](https://repub.eur.nl/pub/13895) | Standard storage method | **Abstract only** |
| Glau, Wunderlich, [arXiv:2012.06211](https://arxiv.org/abs/2012.06211) | Parametric physics network, European baskets (Table 1) | Page reader |
| Borsa, Ludkovski, CARLOS, [arXiv:2606.17545](https://arxiv.org/abs/2606.17545) | Stopping-network times (Table 3) | Page reader, first two thirds |
| Starr, [Waterloo research paper](https://uwaterloo.ca/computational-mathematics/sites/default/files/uploads/documents/research-paper_alex-starr.pdf), 2025 | American BSDE to 100 assets (Tables 4.1, 4.2) | Text, chapter 4 |
| Yan, Zhu, Li, [arXiv:2610.36921](https://arxiv.org/abs/2610.36921) | Five-dimensional American splitting scheme | **Abstract only** |
| [Deep-EEP-PINN](https://github.com/KartikeyaGangwar/Deep-EEP-PINN) | Unreviewed 50-asset claim | **Search excerpt only** |
| Gómez Casanova et al., [arXiv:2404.11257](https://arxiv.org/abs/2404.11257) | Bermudan swaptions from noisy labels, curve as four parameters | Page reader |
| Bayer, Pelizzari, Zhu, [arXiv:2501.06758](https://arxiv.org/abs/2501.06758) | American options under rough volatility | Page reader |
| Huge, Savine, [arXiv:2005.02347](https://arxiv.org/abs/2005.02347) | One-path labels | Text, sections 1 and 2 |
| Berner, Dablander, Grohs, NeurIPS 2020, [arXiv:2011.04602](https://arxiv.org/abs/2011.04602) | Parametric families from simulated labels | Text, searched |
| Chen et al., [arXiv:2606.06164](https://arxiv.org/abs/2606.06164) | Physics-only against data (section 4.6) | Page reader |
| Kim et al., [arXiv:2602.12706](https://arxiv.org/abs/2602.12706) | Physics helps when data are few | **Abstract only** |
| [Supervised and unsupervised networks for options](https://www.preprints.org/manuscript/202507.1820), preprint 2025 | The one finance comparison (Table 2) | Text, section 4 |
| Grossmann et al., [arXiv:2302.04107](https://arxiv.org/abs/2302.04107) | Physics networks did not beat finite elements | Page reader |
| McGreivy, Hakim, [arXiv:2407.07218](https://arxiv.org/abs/2407.07218) | 60 of 76 used weak baselines | **Abstract only** |
| Andersen, Lake, Offengenden, [record](https://ideas.repec.org/a/rsk/journ0/2464632.html) | Near 100,000 constant-volatility American prices a second | **Search excerpt only** |
| [ICE product 908](https://ice.com/products/908/WTI-American-Style-Option) | Exercise style and underlying | Page reader |
| [CME April 2026 release](https://www.cmegroup.com/media-room/press-releases/2026/4/02/cme_group_reachesall-timerecordmonthlyandquarterlyaveragedailyvo.html) | WTI option volume | **Search excerpt only**; page timed out |
| [EIA futures table](https://www.eia.gov/dnav/ng/NG_PRI_FUT_S1_D.htm) | Four contracts, ends 5 April 2024 | Page reader |

## 4. Scratch checks

Not committed, because the task allows no model code. Settings are given so they can be repeated.

**Storage timing.** Apple M1 Max, two threads, NumPy, 64-bit. Volume 0 to 100, one unit a day in or out, 365 days, no costs, empty at
start, nothing left is worth anything. Spot = curve × mean-reverting factor (rate 5, volatility 1), and for two factors
× a slow factor (volatility 0.2, independent). Errors are against our own finer grid, not an outside reference.

| Factors | Grid (price × slow) | Curves | Time per curve | Largest relative error |
|---|---|---|---|---|
| 1 | 201 | 4 | 31 ms | 0.39% |
| 1 | 401 | 4 | **85 ms** | **0.09%** |
| 1 | 801 | 4 | 214 ms | 0.02% |
| 2 | 401 × 41 | 1 | **3.0 s** | 0.002% |
| 2 | 801 × 41 | 1 | 7.1 s | 0.05% |

The two-factor errors do not fall steadily, so read them as below about 0.1%, not as 0.002%. References: 1,601 points for one
factor, 801 × 81 for two. A real contract has costs, volume-dependent rates and a finer volume grid, so it is slower.

**Early-exercise premium.** 600-step binomial tree, constant volatility, calls on futures, forward/strike 0.9, 1.0 and 1.1, maturity
0.25 and 1 year, volatility 30% and 60%. As a share of the European price: 0.05% to 0.48% at a 2% rate, 0.12% to 1.26% at 4.5%.

## 5. The gate

```text
307 passed, 3 deselected, 1 warning in 123.19s (0:02:03)
===============================
PASS  lockfile        0.0s
PASS  ruff lint       0.6s
PASS  ruff format     0.0s
PASS  pyrefly         1.4s
PASS  pytest        124.8s
===============================
All gates passed.
```

Run once with `OMP_NUM_THREADS=2`, after the findings file and before this file was finished. Only Markdown changed.

## 6. What was ruled out, and by what evidence

- **Futures options with seasonal stochastic volatility.** Average premium under 0.3% in the main empirical paper.
- **One- and two-factor storage.** Direct solution takes 85 ms and about 3 s per curve on a laptop.
- **Equity American options and local-stochastic volatility** as new ground: published with labels in 2025 and 2026.
- **Bermudan swaptions.** Already learned from one-path labels, to 0.7–2.6 basis points on average (2404.11257).
- **American options under rough volatility.** The price depends on the whole past path, so there is no small pricing equation
  to train on. Signature methods already give bounds.

## 7. Caveats

- **How often storage is revalued** is unsourced. It affects rank 2. Resolve with an industry source or a user.
- **"We found none"** is not proof. It covers: a policy trained across forward curves, a reviewed physics network for many-asset
  American options across parameters, and American spreads with seasonal stochastic volatility. SSRN and paid journals are under-covered.
- **Not confirmed:** CME's rule on the exercise style of its main WTI option (the rulebook timed out; we cite ICE), full
  text of Lind and Gatheral, the later Boogert and de Jong paper, and Frau et al. (2025) on calendar spreads.
- **Cost estimates** beyond the roadmap's 6 units per full run are guesses.

## 8. Proposed text for the roadmap (not applied)

Replace the "Next problem" bullet in section 5 with:

> **Next problem.** None is adopted. [C03](findings/next_problem_2026-12.md) found no candidate where physics-only training has a
> shown advantage over solver labels or stopping networks. American options on futures are dropped: early exercise is worth too
> little. After v1.4, one run compares physics-only with price labels on Heston at equal total time, label generation included.
> If physics-only is no worse on headline price and KΓ, reopen the question with many-asset American options. Storage across forward
> curves is a separate, policy-based idea, and starts only if a batched three-factor solver needs more than 1 second per curve.

## 9. Questions raised

NONE added to `QUESTIONS.md`. The decision for Kieran is whether to accept the stop and the one comparison run.
