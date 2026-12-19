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

```bash
uv run python run.py --help
uv run python run.py reference
uv run python run.py verify-validation --target local
uv run python run.py score data/qualified-reference.json data/predictions.json
```

Each command supports `--help`. An unknown target, unreadable input or
inconsistent comparison exits with code 2. The reference command keeps numerical
failures in its results and leaves reference convergence to a separate qualification run. The validation
verifier reads the frozen validation data
already present at the configured target. The score command requires identical
physical queries for every key. See the [numerical contract](SPEC.md#4-canonical-schema).
