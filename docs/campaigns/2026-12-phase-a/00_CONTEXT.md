# Context

Phase 0 (`docs/campaigns/2026-12-phase0/`, merged to `main` at `213e98c`)
completed discovery:
- **Record audit** (`docs/findings/record_2026-12-18.md`): Final report defines
  v1.0.0; Dec 2025 slides are secondary stress tests. Eq. 10 forces a unit Delta
  jump at $x=0$; Eq. 14 anti-clusters near $x=0$.
- **Reference convergence** (`docs/findings/convergence_2026-12-18.md`): Pinned
  `numpy==2.4.3`, `quantlib==1.44.1`, `scipy==1.17.1`. All 4 ordinary
  confirmation cases passed Fourier vs QuantLib analytic price
  ($\le 1.457\times 10^{-16}$), spot-bump Greeks, and ADI PDE refinements.
  5 stress outputs (`confirm-short` $\Delta, K\Gamma$; `confirm-feller`
  $u, \Delta, K\Gamma$) remained honestly `unresolved`.
- **Frozen evaluation suites** (`docs/findings/evaluation_2026-12-18.md`):
  Validation and sealed test arrays (`256×16×101` = 413,696 headline,
  `256×16×109` = 446,464 dense-strike per split, 0 overlap) plus 20 diagnostic
  arrays are frozen and deterministically restorable from `P03_manifest.json`.

## Locked decisions carried from Phase 0

- **Q-01 (Figure 3 state):** Lock the A7 fallback $(K, \nu, \tau) = (1, 0.04, 0.25)$
  plus $K=7$ scaling now; keep curve digitization as optional non-blocking `A05`.
- **Q-02 (Greek precision):** Hybrid policy — accept P02 provisional ordinary
  floors now and decouple fast bulk Fourier + QuantLib validation labeling from
  stratified PDE spot-checks; revisit floors before Phase D sealed evaluation;
  keep stretched-grid PDE stress refinement as optional non-blocking `A05`.
- **Template `demo` retirement:** Retire the template `demo` pipeline (`src/`,
  `run.py`, `config/{domain,settings}.yaml`, `tests/`) cleanly in `A01` by
  replacing it atomically with the approved Heston numerical schema, reference/
  evaluation modules, thin CLI, and full `pytest` suite.
- **Compute split:** Laptop (macOS arm64) is used for development, unit tests,
  and smoke runs. **Yale Bouchet HPC (Lu Group, Linux GPU)** will be used for
  Phase B+ training and full results via terminal/SSH + `uv sync --locked`.
