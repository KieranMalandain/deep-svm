# Command-line interface

Run the commands from a checkout with `uv sync --locked` completed. Validation arrays (`data/p03_frozen`),
labels (`data/a02_labels`) and checkpoints are not in git. On a fresh clone `reference`, `train`,
`checkpoint-diff`, `jump-check` and `preflight --device cpu` work; `verify-validation`, the label commands
and `eval` stop because their data is missing.

| Command | Inputs | Output |
| --- | --- | --- |
| `reference` | Nine explicit points from the configured discovery YAML | JSON with Fourier records, method identity and independent QuantLib prices |
| `verify-validation` | `--target local` by default. The name resolves through `config/settings.yaml`. | JSON with the frozen validation suite hash and both grid counts |
| `score REFERENCE PREDICTIONS` | Two JSON arrays of canonical result and prediction rows. Each may also be wrapped in a `rows` field. | JSON with per-slice metrics, signed errors and option-shape diagnostics |
| `label-pilot --vectors N` | Evenly spread vectors of both validation grids | JSON throughput and a forecast of the full labeling wall time |
| `audit-pde [--limit N]` | Seeded stratified sample from the public grids | 900 PDE audit points in resumable chunks under `data/a02_labels/audit/` |
| `label-bulk` | Frozen validation and diagnostic arrays, plus the audit outputs | Label chunks under `data/a02_labels/labels/`. A chunk is reused only if its engine hash is current |
| `label-manifest [--summary PATH]` | The label store | SHA-256 manifest of every output, key reconciliation and the compact `A02_summary.json` |
| `label-verify [--chunk GRID:INDEX]` | The label store and manifest | Re-hash result, and optionally a byte comparison with a replayed chunk |
| `train --config YAML --out DIR [--resume CKPT \| --resume-latest] [--chunk-size N] [--allow-dirty]` | A training YAML (`config/training_smoke.yaml`, `baseline_r.yaml`, `baseline_b.yaml`) | Adam on plan-section-3 minibatches (or full pools with `adam.batching: full`) + RAR + whole-pool frozen L-BFGS. Checkpoints `DIR/ckpt_*.pt`, `summary.json` (losses per phase, counters, timings, peak memory) and `history.json`. Needs no data files. Exit codes: 0 done, 2 refused or failed, 3 device out of memory (`DIR/oom.json`, no checkpoint written), 75 stopped on SIGUSR1 at a safe point (requeue). A `baseline_*` config refuses a dirty tree unless `--allow-dirty`. `model.base` (B04M, default `eq10`) in the YAML selects the price ansatz: `payoff_signed`, `smooth_payoff` (needs `model.epsilon > 0`, the smoothing width), `black_scholes` (variance held at ν) or `integrated_variance` (C02: Black–Scholes at the mean-reverting total variance, used by `baseline_b_iv.yaml`); `eval`, `jump-check` and resume read it from the checkpoint, and a default `base`/`epsilon` leaves the config fingerprint unchanged. The Mac pilots are launched with `scripts/pilot_mac.sh` (see below) |
| `eval --checkpoint CKPT --grid headline\|dense_strike --out DIR [--vectors N] [--figure]` | A checkpoint, the A02 labels and the frozen public validation arrays | `DIR/scorecard_<grid>.json`: sliced scorecard on `accepted` reference outputs only, with requested/eligible counts. Model Delta at x = 0 is the midpoint of its one-sided limits (Q-A03) and every Delta slice appears twice, `<slice>` and `<slice>_excl_x0`; `kink_rows` splits the x = 0 rows. One grid per call. `--figure` also writes the smoke figure |
| `jump-check --checkpoint CKPT` | A checkpoint | The A1 unit-Delta-jump table (A03 method) on that model's weights. For the smooth B04M bases the expected jump is 0, not 1 |
| `checkpoint-diff LEFT RIGHT [--mode exact\|resume\|cross-device] [--rel-tol 1e-9]` | Two checkpoints | Differences per section, a `bit_identical` flag and a `passed` verdict under the mode: `exact` bit-identical; `resume` exact counters/RNG/pools/RAR hashes, relative 1e-9 on model/Adam/history, L-BFGS internals reported only; `cross-device` also ignores device, config hash and CUDA RNG |
| `preflight --out DIR --run-dir-parent DIR [--device cuda\|cpu] [--labels] [--partition-max T] [--lead-seconds 600] [--p7-budget-s 1200] [--write-reference PATH]` | A GPU node (or `--device cpu`, the Mac dry run), `A06_preflight_reference.json` | One row per check P0-P10 (PASS/WARN/FAIL/SKIP), `DIR/preflight.json`, and a last line `PREFLIGHT GO chunk_size=… gpu=… forecast_R=… forecast_B=… recommended_time=…`, `PREFLIGHT NO-GO: …` or `PREFLIGHT MAC-DRY-RUN …`. Exit 1 on NO-GO. `--device cuda` is the default; off Slurm (Colab) leave `--partition-max` out and the Slurm-only rows (requeue, partition) are not exercised, while P9 still sends its own SIGUSR1. `--device cpu` is the Mac dry run |

```bash
uv run python run.py --help
uv run python run.py reference
uv run python run.py verify-validation --target local
# score takes two files of your own; these names are placeholders
uv run python run.py score data/qualified-reference.json data/predictions.json

# Gate A smoke run (A04), then resume from its mid-run checkpoint and compare
uv run python run.py train --config config/training_smoke.yaml --out data/a04_smoke/uninterrupted
uv run python run.py train --config config/training_smoke.yaml --out data/a04_smoke/resumed \
  --resume data/a04_smoke/uninterrupted/ckpt_adam_000025.pt
uv run python run.py checkpoint-diff data/a04_smoke/uninterrupted/ckpt_final.pt \
  data/a04_smoke/resumed/ckpt_final.pt
# eval needs the labels and validation arrays
uv run python run.py eval --checkpoint data/a04_smoke/uninterrupted/ckpt_final.pt \
  --grid headline --out data/a04_smoke/eval --figure
uv run python run.py jump-check --checkpoint data/a04_smoke/uninterrupted/ckpt_final.pt
```

`train` refuses to start a fresh run in a directory that already holds checkpoints, refuses to
resume under a different config, and refuses `device: cuda` when torch sees no GPU (all exit 2).
For GPU runs, on a Colab A100 (the Phase B production host) or on Bouchet, see [BOUCHET_HPC.md](BOUCHET_HPC.md), the runbook for both.

```bash
# Mac pilots (B01, B04M): detached, resumable, refuse a dirty tree. Pilot numbers are never the Phase B baseline.
scripts/pilot_mac.sh --dry-run                  # print the commands, change nothing
OUT_ROOT=~/deep-svm-runs/b04m_pilot \
  RUNS="ctl:config/pilot_v2_ctl.yaml a010:config/pilot_v2_a010.yaml:2 bs:config/pilot_v2_bs.yaml" \
  scripts/pilot_mac.sh                          # RUNS="NAME:CONFIG[:THREADS] …"; default is the B01 R/B pair
OUT_ROOT=~/deep-svm-runs/b04m_pilot RUNS="…" scripts/pilot_mac.sh --stop   # same OUT_ROOT for --stop and resumes
```

`OUT_ROOT` puts the runs outside the repo (the repo sits under the iCloud-synced `~/Documents`); without it they go to `PILOT_ROOT` (`data/b01_pilot`, or `data/b04m_pilot` with `RUNS`). Run directories are `$OUT_ROOT/<name>/`.

Each command supports `--help`. An unknown target, unreadable input or
inconsistent comparison exits with code 2. The reference command keeps numerical
failures in its results and leaves reference convergence to a separate qualification run. The validation
verifier reads the frozen validation data
already present at the configured target. The score command requires identical
physical queries for every key. See the [numerical contract](SPEC.md#4-canonical-schema).
