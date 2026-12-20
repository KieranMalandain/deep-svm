# Heston reference and evaluation CLI

Run the commands from a checkout with `uv sync --locked` completed.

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
| `train --config YAML --out DIR [--resume CKPT \| --resume-latest]` | A training YAML (`config/training_smoke.yaml`, `baseline_r.yaml`, `baseline_b.yaml`) | Adam on plan-section-3 minibatches (or full pools with `adam.batching: full`) + RAR + whole-pool frozen L-BFGS. Checkpoints `DIR/ckpt_*.pt`, `summary.json` (losses per phase, counters, timings, peak memory) and `history.json`. Needs no data files |
| `eval --checkpoint CKPT --grid headline\|dense_strike --out DIR [--vectors N] [--figure]` | A checkpoint, the A02 labels and the frozen public validation arrays | `DIR/scorecard_<grid>.json`: sliced scorecard on `accepted` reference outputs only, with requested/eligible counts, and the x = 0 kink split. One grid per call. `--figure` also writes the smoke figure |
| `jump-check --checkpoint CKPT` | A checkpoint | The A1 unit-Delta-jump table (A03 method) on that model's weights |
| `checkpoint-diff LEFT RIGHT` | Two checkpoints | Max absolute difference per section, mismatching counters/RNG state and a `bit_identical` verdict |

```bash
uv run python run.py --help
uv run python run.py reference
uv run python run.py verify-validation --target local
uv run python run.py score data/qualified-reference.json data/predictions.json

# Gate A smoke run (A04), then resume from its mid-run checkpoint and compare
uv run python run.py train --config config/training_smoke.yaml --out data/a04_smoke/uninterrupted
uv run python run.py train --config config/training_smoke.yaml --out data/a04_smoke/resumed \
  --resume data/a04_smoke/uninterrupted/ckpt_adam_000025.pt
uv run python run.py checkpoint-diff data/a04_smoke/uninterrupted/ckpt_final.pt \
  data/a04_smoke/resumed/ckpt_final.pt
uv run python run.py eval --checkpoint data/a04_smoke/uninterrupted/ckpt_final.pt \
  --grid headline --out data/a04_smoke/eval --figure
uv run python run.py jump-check --checkpoint data/a04_smoke/uninterrupted/ckpt_final.pt
```

`train` refuses to start a fresh run in a directory that already holds checkpoints, refuses to
resume under a different config, and refuses `device: cuda` when torch sees no GPU (all exit 2).
On Bouchet see [BOUCHET_HPC.md](BOUCHET_HPC.md).

Each command supports `--help`. An unknown target, unreadable input or
inconsistent comparison exits with code 2. The reference command keeps numerical
failures in its results and leaves reference convergence to a separate qualification run. The validation
verifier reads the frozen validation data
already present at the configured target. The score command requires identical
physical queries for every key. See the [numerical contract](SPEC.md#4-canonical-schema).
