# First Heston Fourier sample

**18 December 2026 · P01 · characterised at dd8923d.** This is a discovery
sample. Every price and Greek awaits independent checks.

## Question and method

The final paper gives plots but no numerical arrays and omits the solver
settings. We need an actual numerical record to test identity, units,
missing values and replay. The [probe](../../scripts/probe_reference.py)
uses the single-integral [Heston–Lewis formula, Eq. 22](https://arxiv.org/pdf/1912.06533#page=9)
with the opposite Fourier sign and K as numeraire for reporting. The risk-neutral
drift is r and dividend yield is zero. The solver and all quadrature choices
are new. Neither the plotted prices nor the legacy implementation were recovered.

Write y = S/K = exp(x), F = exp(−rτ), z = 1/2 + it and Q = t² + 1/4.
The risk-neutral moment M = E[(S_T/K)^z] uses the following form of the
affine Heston solution.

    b = κ − ρσz                 d = sqrt(b² + σ²Q)
    a = 1 − exp(−dτ)            h = −Q/(b+d)
    w = ha/(2d)                 v = σ²w
    C = κθ [hτ − 2 log(1+v)/σ²]
    D = −Qa / [2d(1+v)]
    M = exp(z(x+rτ) + C + νD)

The principal square root gives the decaying exponential on this contour.
Rationalizing (b−d)/σ² avoids subtracting close numbers. The principal log
uses atan2 for the argument and log1p for the squared modulus increment.
At σ=0 the log quotient tends to w. Positive-time normalized call and
spot derivatives follow by differentiating M with respect to x. Each
integral runs from zero to infinity before truncation.

    u  = y − F/π  ∫ Re(M)/Q dt
    Δ  = 1 − F/(πy) ∫ Re(zM)/Q dt
    KΓ = F/(πy²) ∫ Re(M) dt

The Gamma identity uses z(z−1) = −Q. At expiry return the exact payoff,
Delta 0 or 1 and Gamma 0 away from the strike. At the strike both classical
derivatives are undefined. No smoothing or artificial tie value is used.

## Reproduction

Measured on macOS arm64, CPU, CPython 3.11.15, uv 0.12.3, binary64,
the project lock and [explicit configuration](../../config/reference.yaml).
The setup guide's external uv environment also works. From the repo root run

```bash
uv sync --locked
uv run --locked python scripts/probe_reference.py --replay
shasum -a 256 tests/fixtures/reference.json
```

The sample replayed byte-for-byte locally and in a clean runtime-only clone.
The SHA-256 digest was
`5436fa1d07f7622888dd45a709f2ee0b282c20bdfb95d2bd9ed33c4d5de6f2f0`.
The default command checks the saved observations without integration.
Use `--write` only to deliberately regenerate the reviewed fixture.
Replay checks identities and each numerical level. It permits absolute
output differences up to 1e−12 for platform math libraries and reports
whether bytes matched. This allowance is a replay tolerance only.
The script and uv.lock digests identify this specific engine. Reproduce
at dd8923d if these or the P01 input settings change.

## Evidence

The seven positive-time queries each use four predetermined midpoint grids
with math.fsum. The stopping rule is the fourth grid regardless of agreement.
Two expiry queries bypass inversion. The final report's Figure 3 column 1
supplies the rounded branch values for the Feller failure. Its x=0, K=1,
ν=0.04 and τ=0.25 are a chosen diagnostic state per plan A7. All other
cases are proposed controls. See [spec §4](../SPEC.md#4-canonical-schema)
for field types, counts and keys.

| Cutoff / nodes | Largest absolute change in u | Delta | KΓ |
| --- | ---: | ---: | ---: |
| 64/512 → 128/1024 | 1.539e−6 | 9.760e−5 | 8.310e−3 |
| 128/1024 → 256/2048 | 2.016e−11 | 2.067e−7 | 1.602e−6 |
| 256/2048 → 256/4096 | 2.769e−11 | 1.216e−11 | 2.776e−17 |

The first two changes extend the cutoff at fixed spacing 1/8. The paper
stress case is the worst on all six comparisons. The last change halves
spacing at fixed cutoff. The largest changes there are the ITM pair for u,
the deterministic case for Delta and OTM for KΓ. Recompute via

```bash
uv run --locked python - <<'PY'
import json
from pathlib import Path
rows = json.loads(Path("tests/fixtures/reference.json").read_text())["rows"]
for i in range(3):
    for name in ("u", "delta", "k_gamma"):
        errors = {}
        for row in rows:
            if row["tau"] > 0:
                levels = row["refinements"] + [row]
                errors[row["point_id"]] = abs(levels[i+1][name] - levels[i][name])
        print(i+1, name, max(errors.values()), max(errors, key=errors.get))
PY
```

All nine prices satisfy the normalized call bounds to 1e−12. Scaling S and K
jointly by 100 leaves u, Delta and KΓ exactly equal on the ITM pair. The
engine works directly in x, so this is a units and identity check only.
For σ=0, integrate ν deterministically to obtain
θτ+(ν−θ)(1−exp(−κτ))/κ. At this nonconstant variance control the independent
Black–Scholes expression agrees with all three outputs within 1e−14.
Moving σ to 1e−5 changes u, Delta and KΓ from the zero case by about
+3.004e−9, +1.441e−6 and −2.273e−6 respectively.

## What this rules out

| Hypothesis | Evidence against |
| --- | --- |
| Matching prices at two cutoffs establishes derivative precision | The stress case moved by 2.016e−11 in u and 1.602e−6 in KΓ. |
| Failing the paper's training filter makes inversion impossible | The rounded example has margin −0.106 and produced finite estimates at all levels. |
| Every query should have numerical derivatives | The ATM expiry payoff has distinct one-sided slopes. Nulls preserve this distinction. |

## Decision and open checks

Keep all floors null. A single inversion with common truncation can hide a
shared bias even after refinement. P02 needs separate convergence and
cross-engine comparisons, independent parity checks and centered spot
differences. Preserve the original P01 config and lock identity for replay.
There was no numerical failure in these nine cases. The probe stops with
the point ID and settings on an arithmetic error before replacing a fixture.
The full evaluation pipeline still needs failed-row retention.
