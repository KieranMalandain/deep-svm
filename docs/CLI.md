# Heston reference and evaluation CLI

Run the commands from a checkout with `uv sync --locked` completed.

| Command | Inputs | Output |
| --- | --- | --- |
| `reference` | Nine explicit points from the configured discovery YAML | JSON with Fourier records, method identity and independent QuantLib prices |
| `verify-validation` | `--target local` by default. The name resolves through `config/settings.yaml`. | JSON with the frozen validation suite hash and both grid counts |
| `score REFERENCE PREDICTIONS` | Two JSON arrays of canonical result and prediction rows. Each may also be wrapped in a `rows` field. | JSON with per-slice metrics, signed errors and option-shape diagnostics |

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
