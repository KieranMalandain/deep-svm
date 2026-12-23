# Changelog

Every version gets an entry, newest first. A version is the tag `v<version>` on
`main`, where `<version>` is `version` in `pyproject.toml`. Tags mark known-good
states that results, findings and models can cite.

**Model versions and tags.** The `v0.x` tags versioned the repository while the model was being rebuilt.
`v1.0.0` is both the package release and the model version: the rebuilt paper model. Later model names in
the [roadmap](docs/ROADMAP.md) (v1.1, v1.2, … v2.0.0) label research steps. A step becomes a tag only when
Kieran releases it. For example, run **B** is model step v1.1 and was not released as `v1.1.0`. Where older
text says the research names are separate from git tags, this paragraph replaces it for `v1.0.0` onward.
Kieran agreed the step numbers and the v1/v2 boundary on 2026-12-21 (`Q-B04`).

Versioning is semantic: MAJOR for a breaking change to anything another repo or
a downstream reader relies on (a public API, the published schema, a CLI command
or flag, an exit code); MINOR for additions; PATCH for fixes. Say who is
affected by a MAJOR change and what they must do.

## Unreleased

- **Tooling.** C06: the Colab training driver also runs on a G4 (RTX PRO 6000) when no A100 is free (`ALLOWED_GPUS` in
  CELL 2); it prints the float64 rate and a projected run time, and records the GPU in `DONE`, with `mixed_hardware`
  for a run resumed on another model. L4 and T4 are still refused. Paste it from the branch: the tag is unchanged.

## 1.4.0rc1 · pre-release on `epic/v1y` (2026-12-22)

The pin for the next Colab session: model step v1.4 (seed 17) and V2-B at seeds 29 and 43. **Why this number:**
`v1.0.0` made the tag also the model version, and this session trains model step v1.4. `v1.1.0` to `v1.3.0` were
never released. None of these runs is trained yet. No CLI command, flag, `schema.py` column or exit code changed, and
existing config fingerprints are unchanged.

- **Tooling.** C04: `config/baseline_b_bs_s29.yaml` and `_s43.yaml` (`baseline_b_bs.yaml` with only the seed
  changed). Both Colab drivers default `TAG` to `v1.4.0rc1`, and the training driver's `RUNS` to this session's three
  configs.
- **Fix.** The preflight built its network without `model.base`, so a config with another base was checked and timed
  as Eq. 10. It now builds the configured one. Eq. 10 results are unchanged.
- **V2-B scored** (C01, [findings](docs/findings/v2b_production_2026-12.md)). The full-length Black–Scholes-base run (seed 17)
  has lower headline price and Delta error than its own untrained base and than the untrained integrated-variance
  base. Its Gamma is 2.5% better than its own base, only at the last checkpoint, and worse than the integrated-variance base. This updates the
  1.0.0 entry below, which says the run is unscored and that the untrained formula beats every model on all three.
- **Model option.** C02: `model.base: integrated_variance` (roadmap v1.4) is Black–Scholes at the total variance
  θτ + (ν − θ)(1 − e^{−κτ})/κ, the exact Heston price at zero vol-of-vol, under the same signed τ·(b·t) head as
  `black_scholes`. Its residual holds only the correlation and vol-of-vol terms. The base is published prior art
  ([PIRanNN](https://arxiv.org/abs/2611.19792)), not ours. `config/baseline_b_iv.yaml` is
  `baseline_b_bs.yaml` with that base and nothing else changed (seed 17; not trained yet). Every other base is
  unchanged bit for bit and every existing config keeps its fingerprint.

## 1.0.0 · the DeepSVM paper model, rebuilt with its errors (Phase B, 2026-12-22)

**Do not use this model to price options or to hedge them.** It is released as a measured baseline.

**What it is.** Run R (`config/baseline_r.yaml`, seed 17), trained on the Heston equation with no price
data. It was trained at `v0.3.0rc3` with
`run.py train --config config/baseline_r.yaml --chunk-size 65536`; the training code and this config have not
changed since. The chunk size is part of the checkpoint's fingerprint, so that differs from the file's own. No trained
weights, validation data or labels are in the repository. The weights are to follow later on Hugging Face.
The code is now under the MIT licence.

**Fidelity: faithful with listed exceptions.** It is a reconstruction that, at inferred Figure 3 states and
on each of three training seeds, reproduces the report's price and Delta curves, including the spurious unit
Delta jump and a peak price error within 13%, and sits close to the same wrong solution; it does not
reproduce the original's Gamma next to the strike, its printed Figure 4 residuals, or its residual maps
outside the stated training box (Figure 4 was compared on seed 17 only), and settings the report omits were
chosen by us. The exceptions in full
([record](docs/findings/v1_fidelity_2026-12-21.md)):

- Gamma lobe depths miss the 30% criterion: column 1 fails at every plausible state, columns 2 and 3 pass at
  some states only.
- Just left of the strike the original's Gamma is already negative and ours is positive.
- Figure 4: one map outside the training box differs by a median factor of 55, the concentration at low
  variance is weaker, and no tested reduction of either set of maps gives the printed MSEs.
- The price error far left of the strike is many times the original's (both are tiny).
- The match of the training loss depends on our reading that the loss has a separate at-the-money term.
  Without it, the loss criterion would fail.

**Seeds.** Seeds 29 and 43 pass the same criteria as seed 17 (and fail the same one), and their headline
and at-the-money errors are within 0.5% of seed 17's ([record](docs/findings/seeds_2026-12.md)). At seed 29
the training-loss criterion passes with little room: 2.92 times the original's final loss, limit 3.

**Known errors** (figures from seed 17, the released run, [evaluation](docs/findings/seed17_production_2026-12-21.md);
the other two seeds agree):

- At the strike the model keeps about 9% of the true time value (0.0104 against 0.1198 of strike).
  At-the-money price error averages 0.093 of strike.
- Delta jumps by exactly 1 at the strike, for any weights. Beside the strike its typical error is about 0.5.
- Gamma (as K·Γ) is at most about 3% better than predicting zero, and about 5% worse than that at the money.
- Price falls below the bound `eˣ − e^(−rτ)` on about a third of validation rows.
- Delta and Gamma at τ ≤ 0.05 are unscored (no accepted reference values). Training covered ν ≤ 0.4 and
  Feller-passing parameters only.
- Cause: the loss never sees the point source that the payoff's kink puts into the equation. The model sits
  close to one of many smooth, wrong, near-zero-loss solutions. Ten times more L-BFGS did not help (tested on seed 17 only).

**Who is affected.** Anyone who reads a price or a sensitivity from this model. Coming from `v0.2.0`, nothing
has to change: no CLI command, flag, `schema.py` column or exit code was added, removed or redefined, and
existing config fingerprints are unchanged. One report file changed shape: `preflight.json` now keeps the GPU properties
under a `gpu` key (the old row crashed on every GPU host). There is no `v0.3.0`: the `0.3.0rc` pre-releases below lead to
this release.

**Added in Phase B** (details in the `rc` entries and [findings](docs/findings/)):

- Full-length R and B runs on a Colab A100, with the tooling to train unattended and fetch results.
  R and B (the corrected sampling formula) differ by no amount that matters in accuracy on three seeds: B's at-the-money
  price error is within 0.2% of R's on each.
- An optional `model.base` config key that changes the price formula. The default, `eq10`, is the paper's
  and is the only one that is v1.0.0. Smoother bases, tried in short pilots, restore the at-the-money time
  value, but do worse on Gamma and far from the strike.
- A full-length run with the Black–Scholes base (V2-B) is trained but not yet scored. It is not part of v1.0.0.
- The fidelity comparison with the original figures; a check on another group's DeepSVM rebuild, whose
  errors are consistent with the same explanation without proving it; and an untrained-formula baseline
  that beats every model scored so far on headline price, Delta and Gamma (published prior art).
- A [roadmap](docs/ROADMAP.md) to v2.0.0 and a [related-work review](docs/findings/related_work_2026-12.md).

## 0.3.0rc4 · pre-release on `epic/phase-b` (2026-12-21)

The pin for the full-length V2-B run (Q-B03) on Colab, plus the V2 pilot evaluation (B05M). Training numerics are unchanged from 0.3.0rc1; `baseline_r` and `baseline_b` fingerprints are unchanged.

- **Config and tooling.** B10: `config/baseline_b_bs.yaml`, the V2-B production run (Q-B03): `baseline_b.yaml` with
  `model.base: black_scholes` and nothing else changed; a test pins that and the unchanged `baseline_b` fingerprint. The
  Colab train driver now finds uv on `PATH` (Colab installs it in `/usr/local/bin`) instead of reinstalling it on every
  re-run, and both Colab drivers default `TAG` to `v0.3.0rc4`. No `src/` change.

## 0.3.0rc3 · pre-release on `epic/phase-b` (2026-12-21)

The pin for the first Phase B production runs on Colab: the unattended training driver (B09), seed 29 and 43 configs, and the docs sync (B08). Training numerics are unchanged from 0.3.0rc1.

- **Tooling.** B09: `scripts/colab_train_notebook.py`, an unattended Colab training driver (Drive mount alone in cell 1, the whole
  run directory incrementally copied to Drive, sha256 verify before `google.colab.runtime.unassign()`, resume and skip from
  Drive), `scripts/fetch_colab_runs.sh` (Mac-side fetch verified against `MANIFEST.json`), seed-29/43 replicate configs
  `config/baseline_{r,b}_s{29,43}.yaml` (differ from the baselines in `seed` only), and `colab_preflight_notebook.py` now
  resolves its tag's commit with `git ls-remote`. `docs/BOUCHET_HPC.md` section 10 has the workflow. No `src/` change.
- **Docs.** B08: documentation synced to git before the Colab production runs. Phase B production
  is on a Colab A100 from a pinned tag (Bouchet stays an option); `docs/BOUCHET_HPC.md` is now the
  GPU runbook for both; the Phase B task table, `PROJECT_STATE.md`, Q-B02's answer, `CLI.md`
  (`model.base`/`model.epsilon`, `pilot_mac.sh` `RUNS`/`OUT_ROOT`, preflight off Slurm) and
  `AGENTS.md` (Phase B branches, pre-release tags) are current. No code change.

## 0.3.0rc2 · pre-release on `epic/phase-b` (2026-12-21)

Fixes for the two bugs the first CUDA session (Colab A100, B06C) found. Training numerics are
unchanged from 0.3.0rc1. Added: the Colab browser-notebook driver `scripts/colab_preflight_notebook.py`.

- **Fixed.** Preflight P0 "GPU" row raised `TypeError: Board.add() got multiple values for
  argument 'name'` on every CUDA host (the GPU properties were spread into `Board.add`). They
  are now stored under one `gpu` key in `preflight.json`. Found on the first Colab A100 run.
- **Fixed.** `run.py` failed at import under `MPLBACKEND=module://matplotlib_inline.backend_inline`
  (inherited on Colab/Jupyter, `matplotlib_inline` not installed). `plotting.py` now imports
  matplotlib lazily and drops an unusable `module://` backend first.

## 0.3.0rc1 · pre-release on `epic/phase-b` (2026-12-21)

A deployment pin for the first CUDA session (Colab A100) and the V2 pilots, cut before
Gate B. Pre-release tags sit on the epic, not on `main`. The final `v0.3.0` is tagged on
`main` when the Phase B epic PR merges.

- **Added.** `model.base` option, with `eq10` the default and bit-identical to v0.2.0:
  `payoff_signed` (control), `smooth_payoff` with `model.epsilon` (V2-A), and
  `black_scholes` (V2-B). Configs default to `eq10`, so every existing config fingerprint
  and checkpoint is unchanged.
- **Added.** `scripts/pilot_mac.sh`: a detached Mac CPU pilot launcher with `RUNS` and
  `OUT_ROOT`. Pilot configs `config/pilot_cpu_{r,b}.yaml` and `config/pilot_v2_*.yaml`.
- **Added.** Probes `scripts/probe_stress_pde.py`, `probe_fig3_fit.py` and
  `probe_pilot_eval.py`. Findings: stress PDE and Fig. 3 (B02), and the Mac pilot (B03). The
  pilot found that Eq. 10 with a pointwise residual converges to the wrong at-the-money price,
  and that the cause is structural (Q-B02).
- **Fixed.** The package version now follows the tags. `v0.2.0` was tagged on a tree whose
  `pyproject.toml` still said `0.1.0`. Tags are never moved, so that one stays as it is.

## 0.2.0 · Phase A, Gate A (2026-12-20, PR #6)

Validation labels (A02), the verified Eq. 10 model and Heston operator (A03), restartable
Adam + RAR + frozen-pool L-BFGS training with eval, jump-check and checkpoint-diff (A04), the
Q-A03 scoring convention, CUDA hardening and `run.py preflight` (A06). Tagged with
`pyproject.toml` still at `0.1.0` (see 0.3.0rc1).

## 0.1.0 · Phase 0 (2026-12-19, PR #4)

- Created from `kml-repo-template`. Phase 0 probes, the frozen public campaign inputs, and
  the Heston reference core.
