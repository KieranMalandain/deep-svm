# Architecture

```text
run.py → validated configuration → package orchestration
  reference          case YAML → schema and transforms → Fourier and QuantLib
  verify-validation  tracked manifest → file checks → read-only frozen arrays
  score              result + prediction JSON → keyed comparison → slice metrics
  audit-pde          frozen grids → seeded strata → ADI PDE + cheap checks → audit chunks
  label-bulk         frozen grids → batch Fourier + QuantLib checks → status rule → label chunks
  label-manifest     label chunks → SHA-256 manifest + keyed reconciliation → summary JSON
  train              training YAML → samplers → Adam + RAR + frozen-pool L-BFGS → checkpoints, summary
  eval / jump-check  checkpoint → Greeks by autodiff → scorecard vs A02 labels / A1 jump table
  checkpoint-diff    two checkpoints → per-section max abs difference, bit-identical verdict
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

Training (A04). `config.TrainConfig` validates the YAML once. `train/loop.py` is a small state
machine (Adam updates with RAR after every `rar.every`, then L-BFGS in segments on frozen pools)
whose whole state is written by `checkpoint_payload`: weights, both optimizers, the three active
pools, the RAR slot generator, torch RNG, the interior Sobol offset and every counter. A run
resumed from any checkpoint it wrote reaches the same final state as the uninterrupted run
(tested from each snapshot kind). `train/seeds.py` derives every stream (Sobol sets, Adam batch indices, RAR slots, held-out set) from the run seed so R and B share them. Adam draws plan-section-3 minibatches; L-BFGS uses the whole frozen pools. `train/rar.py` scores fresh candidates by |residual| and swaps
them into the interior pool. `train/schedule.py` is the Adam learning rate as a pure function of
the update counter. `train/evaluate.py` predicts u, Delta and KΓ with `pde.greeks`, scores them with
`scorecard` against the A02 labels (one validation grid per call) and measures the A1 jump.
`plotting.py` is the only matplotlib import. `pde.evaluate_loss` still does the chunked gradient
accumulation. Slurm usage is in [BOUCHET_HPC.md](BOUCHET_HPC.md).
