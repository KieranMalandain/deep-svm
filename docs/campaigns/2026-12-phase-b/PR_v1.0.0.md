# Release v1.0.0: the DeepSVM paper model, rebuilt with its errors

*Draft for the `epic/phase-b` → `main` PR. Places marked **Pending** must be filled or removed before it opens.*

## What

Merges Phase B and releases `v1.0.0`: run R (`config/baseline_r.yaml`), a rebuild of the model in
[arXiv:2512.07162](https://arxiv.org/abs/2512.07162). **It is not an accurate pricer and should not be used to
price options.** The full entry is in [`CHANGELOG.md`](../../../CHANGELOG.md).

## Why

The original code and weights are lost. A measured rebuild, errors included, is the baseline that the
v1.y diagnosis and any v2 are judged against.

## Evidence

**Claim: faithful with listed exceptions.** A reconstruction that, at inferred Figure 3 states and on each
of three training seeds, reproduces the report's price and Delta curves, including the spurious unit Delta
jump and a peak price error within 13%, and sits close to the same wrong solution; it does not reproduce the
original's Gamma next to the strike, its printed Figure 4 residuals, or its residual maps outside the stated
training box (Figure 4 was compared on seed 17 only), and settings the report omits were chosen by us.

| Question | Result (seed 17 unless said) | Record |
| --- | --- | --- |
| Five fidelity criteria, fixed before comparing | Seeds 17, 29, 43: 1, 2, 4 and 5 pass; 3 (Gamma lobe depths) does not | [fidelity](../../findings/v1_fidelity_2026-12-21.md) |
| Is seed 17 typical? | Yes: seeds 29 and 43 are within 0.5% on headline and at-the-money errors | [seeds](../../findings/seeds_2026-12.md) |
| Accuracy | At the strike 0.0104 of time value against 0.1198; headline price MAE 0.0107 | [evaluation](../../findings/seed17_production_2026-12-21.md) |
| Does the sampling correction (run B) help? | No. At the money B is within 0.2% of R on all three seeds (10% needed) | [seeds](../../findings/seeds_2026-12.md) |
| Is the explanation seen elsewhere? | Another group's rebuild has average errors consistent with it; not proof | [external check](../../findings/external_trap_check_2026-12-21.md) |
| Can a smooth base restore the time value? | Yes in short pilots, with costs; exploratory, not part of v1.0.0 | [pilots](../../findings/v2_bases_pilot_2026-12-21.md) |

The cause given for the error: the payoff's kink puts a point source into the Heston equation that the
pointwise loss never sees. The model sits close to payoff + c_b, which is one of many near-zero-loss wrong
solutions.

By the rules fixed in [B14](tasks/B14.md) before scoring, no seed adds a failure to the claim. Two cautions:
R passes criterion 5 at seed 29 with little room (final loss 2.92 times the original's, limit 3), and run B,
which is not released, fails it at seeds 29 and 43.

**Pending V2-B:** the full-length Black–Scholes-base run is complete and not yet scored. It is not part of
v1.0.0.

## Exceptions and limits

- Gamma lobe depths: column 1 fails at every plausible state; columns 2 and 3 depend on the state.
- Just left of the strike the original's Gamma is negative and ours positive.
- Figure 4: the bottom-left map (outside the training box) differs 55-fold in the median; low-variance
  concentration is weaker; the six printed MSEs are not reproduced by any tested reduction.
- The far-left wing of the price error is many times the original's, both tiny.
- The loss match needs our reading of a separate at-the-money term; without it criterion 5 fails.
- Figure 3 states are inferred, and two of them lie outside the Feller condition used in training. The
  figure cannot tell run R from run B.
- Delta and Gamma at τ ≤ 0.05 are unscored.
- No trained weights, data or labels are in the repository, so a reader cannot rerun the comparison.

## Interface changes since v0.2.0

No CLI command, flag, `schema.py` column or exit code changed. Added: optional config keys `model.base` and
`model.epsilon` (defaults keep every old fingerprint), new drivers and probes in `scripts/`, new configs.
`preflight.json` keeps GPU properties under a `gpu` key. `jump-check` expects no jump for the non-default
smooth bases.

## How to check

```bash
uv sync --locked
uv run python scripts/check.py
uv run python run.py reference
uv run python run.py train --config config/training_smoke.yaml --out data/smoke
uv run python run.py jump-check --checkpoint data/smoke/ckpt_final.pt
git diff v0.2.0 -- src run.py
```

Re-running the fidelity comparison needs the production checkpoints, the validation arrays, the labels and
the original report's figures, all local to the maintainer. The commands are in the
[fidelity record](../../findings/v1_fidelity_2026-12-21.md#reproduce). CI does not run on epic pushes: start
it on the final SHA (`gh workflow run ci.yml --ref epic/phase-b`).

## What the reviewer must decide

1. Is "faithful with listed exceptions" good enough to tag? Proposed: yes; B14 is in and does not change it.
2. Gate B asks for paired results and a frozen run B. The paired results now cover three seeds. Proposed:
   freeze B and release.
3. The number: `v1.0.0` on `main`, with no `v0.3.0`; and the model-version rule in the changelog header.

Already decided by Kieran (2026-12-21): MIT licence; release without weights, and publish them later on
Hugging Face.

Before merge: set the version to `1.0.0` in `pyproject.toml` and `uv.lock`, and move the changelog draft under
its version heading. Tag after merge. `Q-B04` is answered.
