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
  checkpoint-diff    two checkpoints → per-section differences, judged under --mode exact|resume|cross-device
  preflight          GPU node (or the Mac dry run) → checks P0-P10 → preflight.json → GO / NO-GO / MAC-DRY-RUN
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
`plotting.py` is the only matplotlib import.

Base functions (B04M). `model.base` replaces Eq. 10's payoff by a base that is exact at tau = 0 and
smooth for tau > 0 (`payoff_signed`, `smooth_payoff`, `black_scholes` and, since C02,
`integrated_variance`) under a signed head; the default `eq10` and its config fingerprint are unchanged (`ModelSettings` leaves default `base` and
`epsilon` out of the canonical dump). For the smooth bases the two one-sided Delta limits coincide.

Scoring Delta at x = 0 (Q-A03, A06). Eq. 10's Delta jumps by exactly 1 across x = 0 while the
reference Delta is smooth, and pointwise autodiff at x = 0 returns the model's LEFT limit S(0)
(`payoff` breaks the tie with `x > 0`), about half a jump below the label whatever the weights.
`train/evaluate.predict` therefore scores model Delta at x = 0 (tau > 0) as the midpoint of its
one-sided limits, (Delta(0-) + Delta(0+)) / 2 = S(0) + 1/2, with both limits derived from the
model's own pieces by `delta_one_sided_limits` (not from the pointwise value, not a hard-coded
1/2). KGamma and price are unchanged: KGamma is continuous at x = 0, and a test says so. The
scorecard reports every Delta slice twice: `<slice>` keeps the x = 0 rows (so under the
convention they carry the midpoint Delta) and `<slice>_excl_x0` (suffix
`scorecard.EXCLUDE_X0_SUFFIX`) removes them. Only Delta has the second copy. Slice names that
existed before A06 keep their meaning and the scorecard JSON gains only rows and a
`conventions` entry, so older scorecards stay readable; their x = 0 Delta rows were scored
pointwise (left limit), which is why every pre-A06 headline Delta number is charged about 0.5 at
those rows. `eval` reports the pre-A06 pointwise error for the x = 0 rows as
`kink_rows.delta_x0_pointwise_pre_a06`.

Running unattended (A06). `train/loop.py` handles SIGUSR1 by setting a flag that is acted on only
at safe points (after an Adam update, after RAR, between L-BFGS segments), checkpointing and
exiting 75 so the Slurm script can requeue. `provenance.py` builds one `session` record per
process start (commit, dirty flag, `git describe` or the `SOURCE_COMMIT` export-subst file, lock
and config hashes, CUDA stack, GPU, Slurm ids, determinism flags) and the checkpoint keeps the
list. `train/checkpoint.diff_checkpoints` judges a pair of checkpoints by section (see
BOUCHET_HPC.md section 6). `preflight.py` is the GPU go/no-go for Bouchet or a Colab A100 (`--device cuda`, run off Slurm on Colab; `--device cpu` is the Mac dry run). Out of memory exits 3 with
`oom.json`; a baseline config refuses a dirty tree. `pde.evaluate_loss` still does the chunked gradient
accumulation. Slurm usage and the Colab A100 procedure are in [BOUCHET_HPC.md](BOUCHET_HPC.md), the GPU runbook for both.
