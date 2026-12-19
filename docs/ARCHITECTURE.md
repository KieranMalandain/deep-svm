# Architecture

```text
run.py → validated configuration → package orchestration
  reference          case YAML → schema and transforms → Fourier and QuantLib
  verify-validation  tracked manifest → file checks → read-only frozen arrays
  score              result + prediction JSON → keyed comparison → slice metrics
```

The CLI parses flags and prints the package's response. Configuration resolves
repository paths and named targets. The schema casts and validates typed Polars
frames. Transforms derive spot and the independent paper-box and Feller flags.
The reference engines calculate prices in declared physical coordinates and
report normalized values. A failed engine call keeps the requested key and
records its reason with null outputs.

Frozen validation IDs encode the grid and array indices. The loader verifies
the tracked manifest, raw hashes, shape and dtype before returning read-only
arrays. A comparison then joins by suite and point ID and verifies physical
coordinates. Each output has its own eligibility and empirical floor.

The training path has its own collocation draws. Validation selects the model.
The final evaluation uses sealed data in Phase D. Strike-dense, historical and
extrapolation diagnostics carry their own scores. The
[specification](SPEC.md#4-canonical-schema) defines the records and metrics.
