# Changelog

Every version gets an entry, newest first. A version is the tag `v<version>` on
`main`, where `<version>` is `version` in `pyproject.toml`. Tags mark known-good
states that results, findings and models can cite.

Versioning is semantic: MAJOR for a breaking change to anything another repo or
a downstream reader relies on (a public API, the published schema, a CLI command
or flag, an exit code); MINOR for additions; PATCH for fixes. Say who is
affected by a MAJOR change and what they must do.

## Unreleased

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
