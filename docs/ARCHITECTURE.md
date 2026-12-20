# Architecture

```text
run.py → validated configuration → package orchestration
  reference          case YAML → schema and transforms → Fourier and QuantLib
  verify-validation  tracked manifest → file checks → read-only frozen arrays
  score              result + prediction JSON → keyed comparison → slice metrics
  audit-pde          frozen grids → seeded strata → ADI PDE + cheap checks → audit chunks
  label-bulk         frozen grids → batch Fourier + QuantLib checks → status rule → label chunks
  label-manifest     label chunks → SHA-256 manifest + keyed reconciliation → summary JSON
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

Bulk labels (A02). `batch` vectorizes the Fourier engine and builds the QuantLib evidence.
`labels` applies one status rule to every row: the P02 comparison set without the PDE, value
shape, the P02 unresolved-regime gates and the Q-02 floors. `adi` is the P02 PDE solver, used only
by `audit`, whose verdicts are published in separate `audit_*` columns and never change a status or
a floor. `labeling` chunks the work, reuses a chunk only when its stored engine hash is current,
and writes the manifest and reconciliation. `pde` and `sampling` belong to the model path (A03).
